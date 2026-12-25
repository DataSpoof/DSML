//! Run a program you do not trust, with limits enforced by the operating system.
//!
//! | Limit | Linux | Windows |
//! |---|---|---|
//! | memory, processor time, run time, output size | yes | yes |
//! | no child processes | seccomp | Job Object |
//! | size of written files | yes | no |
//! | which files can be read and written | Landlock (kernel 5.13+) | **no** |
//! | no network | seccomp | **no** |
//! | no administration system calls (mount, ptrace, bpf, ...) | seccomp | no |
//! | everything ends with the sandbox | yes | yes |
//!
//! A limit that this system cannot enforce is an **error**, never silently skipped: [`run`] with the
//! default [`Sandbox`] works on Linux and refuses on Windows. Use [`Sandbox::resources_only`] where
//! limiting resources is enough. Other systems, macOS included, are not supported at all.
//!
//! ```no_run
//! use dsml_sandbox::{run, Sandbox};
//! # fn main() -> dsml_core::Result<()> {
//! let mut sandbox = Sandbox::default();
//! sandbox.read = vec!["/data/input".into()];
//! let r = run("/usr/bin/python3", &["/data/input/job.py"], b"", &sandbox)?;
//! println!("{:?}: {}", r.end, String::from_utf8_lossy(&r.stdout));
//! # Ok(()) }
//! ```
//!
//! What remains: the program shares the kernel, so a kernel bug can break out; use a virtual machine for
//! code that is likely to be an attack. File names, sizes and dates outside the allowed folders stay
//! visible, and so do timing side channels.

use dsml_core::{DsmlError, Result};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
#[path = "linux.rs"]
mod os;
#[cfg(windows)]
#[path = "windows.rs"]
mod os;
#[cfg(not(any(target_os = "linux", windows)))]
mod os {
    use super::*;
    pub fn check(_: &Sandbox) -> Result<()> {
        Err(DsmlError::security("no sandbox for this operating system"))
    }
    pub struct Guard;
    impl Guard {
        pub fn kill(&self) {}
    }
    pub fn spawn(_: Command, _: &Sandbox) -> Result<(std::process::Child, Guard)> {
        Err(DsmlError::security("no sandbox for this operating system"))
    }
}

/// Limits for one run. The default allows no network, no child processes, and reading system
/// libraries only.
#[derive(Clone, Debug)]
pub struct Sandbox {
    /// Address space (Linux) or committed memory (Windows), in bytes.
    pub memory: u64,
    /// Seconds of processor time.
    pub cpu_seconds: u64,
    /// Time after which the program is killed.
    pub time: Duration,
    /// Largest file the program may write, in bytes.
    pub file_size: u64,
    /// Bytes of standard output, and of standard error, that are kept.
    pub output: usize,
    /// May start other programs. They live under the same rules, but the memory limit then
    /// applies to each process on Linux.
    pub subprocesses: bool,
    /// May use the network.
    pub network: bool,
    /// May use every file that the current user can. When `false`, only `read`, `write` and the system
    /// folders (`/usr`, `/lib`, `/bin`, ...) are accessible.
    pub all_files: bool,
    /// Files and folders to read and execute from.
    pub read: Vec<PathBuf>,
    /// Files and folders to read, write, create in and delete from.
    pub write: Vec<PathBuf>,
    /// Working directory.
    pub dir: Option<PathBuf>,
    /// The complete environment, apart from the `PATH`: nothing is inherited, because environment
    /// variables often hold secrets.
    pub env: Vec<(String, String)>,
}

impl Default for Sandbox {
    fn default() -> Self {
        Sandbox {
            memory: 1 << 30,
            cpu_seconds: 30,
            time: Duration::from_secs(60),
            file_size: 64 << 20,
            output: 1 << 20,
            subprocesses: false,
            network: false,
            all_files: false,
            read: vec![],
            write: vec![],
            dir: None,
            env: vec![],
        }
    }
}

impl Sandbox {
    /// Limits on memory, time, output and processes only. The program can still read and change
    /// the user's files and use the network, so this is for mistakes, not for attacks.
    pub fn resources_only() -> Self {
        Sandbox {
            network: true,
            all_files: true,
            ..Self::default()
        }
    }
}

/// How the program ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// By itself, with this exit code.
    Exit(i32),
    /// Killed when its time was up.
    TimeOut,
    /// Killed by the system, for example for using too much processor time or for a forbidden system
    /// call. Holds the signal number on Linux.
    Killed(i32),
}

#[derive(Clone, Debug)]
pub struct Output {
    pub end: End,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    /// Output beyond the limit was dropped.
    pub truncated: bool,
}

/// Whether `sandbox` can be enforced on this system.
pub fn check(sandbox: &Sandbox) -> Result<()> {
    os::check(sandbox)
}

/// Run `program` with `input` on its standard input and wait for it to end. Give the full path of the
/// program: it is not looked up in the `PATH`.
pub fn run(program: &str, args: &[&str], input: &[u8], sandbox: &Sandbox) -> Result<Output> {
    check(sandbox)?;
    if !std::path::Path::new(program).is_absolute() {
        return Err(DsmlError::invalid("give the program's full path"));
    }
    let mut cmd = Command::new(program);
    cmd.args(args)
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    // programs on Windows do not start without this one
    if let Some(v) = std::env::var_os("SystemRoot").filter(|_| cfg!(windows)) {
        cmd.env("SystemRoot", v);
    }
    if cfg!(unix) {
        cmd.env("PATH", "/usr/bin:/bin");
    }
    cmd.envs(sandbox.env.iter().map(|(k, v)| (k, v)));
    if let Some(d) = &sandbox.dir {
        cmd.current_dir(d);
    }
    let (mut child, guard) = os::spawn(cmd, sandbox)?;
    let deadline = Instant::now() + sandbox.time;
    let stdin = child.stdin.take();
    let keep = |pipe: Option<Box<dyn Read + Send>>| {
        let limit = sandbox.output;
        std::thread::spawn(move || collect(pipe, limit))
    };
    let out = keep(child.stdout.take().map(|p| Box::new(p) as _));
    let err = keep(child.stderr.take().map(|p| Box::new(p) as _));
    let input = input.to_vec();
    // on its own thread: the program may never read it
    std::thread::spawn(move || {
        if let Some(mut s) = stdin {
            let _ = s.write_all(&input);
        }
    });
    let mut late = false;
    let status = loop {
        if let Some(s) = child.try_wait()? {
            break s;
        }
        if Instant::now() >= deadline {
            late = true;
            guard.kill();
            break child.wait()?;
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    // whatever it left running would keep the pipes open
    guard.kill();
    let (stdout, a) = out.join().unwrap_or_default();
    let (stderr, b) = err.join().unwrap_or_default();
    #[cfg(unix)]
    let signal = std::os::unix::process::ExitStatusExt::signal(&status);
    #[cfg(not(unix))]
    let signal = None;
    Ok(Output {
        end: match (late, status.code(), signal) {
            (true, ..) => End::TimeOut,
            (_, Some(c), _) => End::Exit(c),
            (_, None, s) => End::Killed(s.unwrap_or(0)),
        },
        stdout,
        stderr,
        truncated: a || b,
    })
}

/// Read to the end, keep the first `limit` bytes, and say whether there was more.
fn collect(pipe: Option<Box<dyn Read + Send>>, limit: usize) -> (Vec<u8>, bool) {
    let (mut kept, mut more) = (vec![], false);
    let mut buf = [0u8; 8192];
    if let Some(mut p) = pipe {
        while let Ok(n @ 1..) = p.read(&mut buf) {
            let take = n.min(limit - kept.len());
            kept.extend_from_slice(&buf[..take]);
            more |= take < n;
        }
    }
    (kept, more)
}
