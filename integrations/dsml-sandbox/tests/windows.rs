#![cfg(windows)]

use dsml_sandbox::{check, run, End, Sandbox};
use std::time::{Duration, Instant};

const CMD: &str = r"C:\Windows\System32\cmd.exe";
const PS: &str = r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe";

#[test]
fn refuses_what_it_cannot_enforce() {
    assert!(check(&Sandbox::default()).is_err());
    assert!(run(CMD, &["/c", "echo x"], b"", &Sandbox::default()).is_err());
}

#[test]
fn processes_time_memory_and_output() {
    let mut s = Sandbox::resources_only();
    let out = |s: &Sandbox, line: &str| {
        let o = run(CMD, &["/c", line], b"", s).unwrap();
        (
            o.end,
            String::from_utf8_lossy(&o.stdout).trim().to_string(),
            o.truncated,
        )
    };
    assert_eq!(out(&s, "echo hi"), (End::Exit(0), "hi".into(), false));
    assert_eq!(
        out(&s, "echo %USERNAME%").1,
        "%USERNAME%",
        "nothing is inherited"
    );
    let r = out(&s, "%SystemRoot%\\System32\\whoami.exe");
    assert!(
        r.0 != End::Exit(0) && r.1.is_empty(),
        "no child processes: {r:?}"
    );
    s.output = 10;
    let r = out(&s, "for /L %i in (1,1,2000) do @echo 0123456789");
    assert!(r.2 && r.1.len() <= 10);
    s = Sandbox::resources_only();
    s.subprocesses = true;
    s.time = Duration::from_millis(1500);
    let t = Instant::now();
    // the grandchild is killed too, otherwise it would keep the pipe open
    let r = out(&s, "%SystemRoot%\\System32\\ping.exe -n 30 127.0.0.1");
    assert_eq!(r.0, End::TimeOut);
    assert!(t.elapsed() < Duration::from_secs(8), "{:?}", t.elapsed());
    // memory
    s = Sandbox::resources_only();
    s.memory = 200 << 20;
    let grab = "try { $x = New-Object byte[] 500MB; 'got it' } catch { 'refused' }";
    let o = run(PS, &["-NoProfile", "-Command", grab], b"", &s).unwrap();
    assert!(!String::from_utf8_lossy(&o.stdout).contains("got it"));
}
