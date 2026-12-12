//! Execution limits for untrusted or long-running work.
//!
//! In-process Rust code cannot be forcibly killed safely, so `run_with_timeout` runs
//! the job on a separate thread and returns a `ResourceLimit` error to the caller
//! when the deadline passes (the worker is detached). For genuinely untrusted code,
//! use `run_isolated_process`, which executes a command in a separate OS process
//! with a hard timeout, a cleared environment and no inherited stdin.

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
    let start = Instant::now();
    loop {
        match child.try_wait().map_err(|e| DsmlError::Io(e.to_string()))? {
            Some(_) => break,
            None if start.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(DsmlError::resource(format!(
                    "process `{program}` killed after exceeding {timeout:?}"
                )));
            }
            None => std::thread::sleep(Duration::from_millis(5)),
        }
    }
    let out = child
        .wait_with_output()
        .map_err(|e| DsmlError::Io(e.to_string()))?;
    Ok(ProcessOutput {
        status: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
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
    }
}
