//! Execution limits for untrusted or long-running work.
//!
//! In-process Rust code cannot be forcibly killed safely, so `run_with_timeout` runs
//! the job on a separate thread and returns a `ResourceLimit` error to the caller
//! when the deadline passes (the worker is detached).
//!
//! `run_isolated_process` executes a command in a separate OS process with a hard timeout, a
//! cleared environment, no inherited stdin and capped output. **It is not a security boundary**:
//! the program can still read files, use the network and allocate memory with your rights. For
//! untrusted code use the `dsml-sandbox` integration, which has the operating system enforce those
//! limits (Landlock, seccomp and rlimits on Linux, Job Objects on Windows).

use dsml_core::{DsmlError, Result};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// Run `f` with a wall-clock deadline.
pub fn run_with_timeout<T, F>(timeout: Duration, f: F) -> Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name("dsml-sandboxed-job".into())
        .spawn(move || {
            let _ = tx.send(f());
        })
        .map_err(|e| DsmlError::resource(format!("could not spawn sandbox thread: {e}")))?;
    rx.recv_timeout(timeout)
        .map_err(|_| DsmlError::resource(format!("job exceeded its {timeout:?} time limit")))
}

/// Output of an isolated process.
#[derive(Debug, Clone)]
pub struct ProcessOutput {
    pub status: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    /// The program wrote more than [`MAX_OUTPUT`] bytes to one stream; the rest was dropped.
    pub truncated: bool,
}

/// Bytes kept of each output stream.
pub const MAX_OUTPUT: usize = 16 << 20;

/// Read a stream to its end (so that the child never blocks on a full pipe), keeping `cap` bytes.
fn drain<R: std::io::Read + Send + 'static>(
    stream: Option<R>,
    cap: usize,
) -> std::thread::JoinHandle<(Vec<u8>, bool)> {
    std::thread::spawn(move || {
        let (mut kept, mut truncated) = (Vec::new(), false);
        let mut buf = [0u8; 8192];
        if let Some(mut s) = stream {
            while let Ok(n) = s.read(&mut buf) {
                if n == 0 {
                    break;
                }
                let take = n.min(cap - kept.len());
                kept.extend_from_slice(&buf[..take]);
                truncated |= take < n;
            }
        }
        (kept, truncated)
    })
}

/// Run a program in a separate process with a cleared environment and hard timeout.
/// `allowed_programs` is an allow-list; anything else is refused.
pub fn run_isolated_process(
    program: &str,
    args: &[&str],
    allowed_programs: &[&str],
    timeout: Duration,
) -> Result<ProcessOutput> {
    if !allowed_programs.contains(&program) {
        return Err(DsmlError::security(format!(
            "program `{program}` is not on the sandbox allow-list"
        )));
    }
    let mut child = Command::new(program)
        .args(args)
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| DsmlError::Io(e.to_string()))?;
    let out = drain(child.stdout.take(), MAX_OUTPUT);
    let err = drain(child.stderr.take(), MAX_OUTPUT);
    let start = Instant::now();
    let status = loop {
        match child.try_wait().map_err(|e| DsmlError::Io(e.to_string()))? {
            Some(s) => break s,
            None if start.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(DsmlError::resource(format!(
                    "process `{program}` killed after exceeding {timeout:?}"
                )));
            }
            None => std::thread::sleep(Duration::from_millis(5)),
        }
    };
    let join = |t: std::thread::JoinHandle<(Vec<u8>, bool)>| {
        t.join()
            .map_err(|_| DsmlError::resource("reading the program's output failed"))
    };
    let ((out, t1), (err, t2)) = (join(out)?, join(err)?);
    Ok(ProcessOutput {
        status: status.code(),
        stdout: String::from_utf8_lossy(&out).into_owned(),
        stderr: String::from_utf8_lossy(&err).into_owned(),
        truncated: t1 || t2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn timeouts() {
        assert_eq!(
            run_with_timeout(Duration::from_secs(5), || 21 * 2).unwrap(),
            42
        );
        let r = run_with_timeout(Duration::from_millis(20), || {
            std::thread::sleep(Duration::from_millis(500));
            1
        });
        assert!(matches!(r, Err(DsmlError::ResourceLimit(_))));
        assert!(
            run_isolated_process("rm", &["-rf", "/"], &["echo"], Duration::from_secs(1)).is_err()
        );
        let big = vec![b'x'; 300_000];
        let (kept, truncated) = drain(Some(std::io::Cursor::new(big)), 100_000)
            .join()
            .unwrap();
        assert!(kept.len() == 100_000 && truncated);
    }
    /// More output than a pipe holds used to stall the program until its timeout.
    #[test]
    fn large_output_does_not_block() {
        let (sh, args): (&str, [&str; 2]) = if cfg!(windows) {
            let loop_ = "for /L %i in (1,1,3000) do @echo 0123456789012345678901234567890123456789";
            ("cmd", ["/c", loop_])
        } else {
            ("/bin/sh", ["-c", "i=0; while [ $i -lt 3000 ]; do echo 0123456789012345678901234567890123456789; i=$((i+1)); done"])
        };
        let o = run_isolated_process(sh, &args, &[sh], Duration::from_secs(30)).unwrap();
        assert!(
            o.stdout.len() > 120_000 && !o.truncated,
            "{}",
            o.stdout.len()
        );
    }
}
