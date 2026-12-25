//! Attempts to break out, using programs that every Linux system has (and Python where noted).
#![cfg(target_os = "linux")]

use dsml_sandbox::{check, run, End, Output, Sandbox};
use std::time::Duration;

fn sh(script: &str, s: &Sandbox) -> Output {
    run("/bin/sh", &["-c", script], b"", s).unwrap()
}
fn text(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr)
}

#[test]
fn files_outside_the_allowed_folders_are_closed() {
    let d = std::env::temp_dir().join(format!("dsml-sandbox-{}", std::process::id()));
    for sub in ["in", "out", "secret"] {
        std::fs::create_dir_all(d.join(sub)).unwrap();
    }
    std::fs::write(d.join("in/a.txt"), "input").unwrap();
    std::fs::write(d.join("secret/key"), "hunter2").unwrap();
    std::os::unix::fs::symlink(d.join("secret/key"), d.join("in/link")).unwrap();
    let s = Sandbox {
        read: vec![d.join("in")],
        write: vec![d.join("out")],
        dir: Some(d.clone()),
        env: vec![("GREETING".into(), "hi".into())],
        ..Sandbox::default()
    };
    let o = sh(
        "read x < in/a.txt; echo \"$x $GREETING $HOME\" > out/b.txt; echo done",
        &s,
    );
    assert_eq!(
        (o.end, text(&o).trim()),
        (End::Exit(0), "done"),
        "{}",
        text(&o)
    );
    assert_eq!(
        std::fs::read_to_string(d.join("out/b.txt")).unwrap().trim(),
        "input hi"
    );
    for attack in [
        "read x < secret/key && echo $x",
        "read x < in/link && echo $x",
        "read x < in/../secret/key && echo $x",
        "read x < /etc/passwd && echo $x",
        "read x < /proc/1/cmdline && echo $x",
        "echo x > in/a.txt",
        "echo x > secret/new",
        "echo x > /usr/x",
    ] {
        let o = sh(attack, &s);
        assert_ne!(o.end, End::Exit(0), "{attack}: {}", text(&o));
        assert!(!text(&o).contains("hunter2"));
    }
    assert!(!d.join("secret/new").exists());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn processes_time_memory_and_output() {
    let mut s = Sandbox::default();
    let o = sh("/bin/true; echo still here; /bin/ls /usr", &s);
    assert!(text(&o).contains("still here") || o.end != End::Exit(0));
    assert!(
        !text(&o).contains("lib"),
        "no child processes: {}",
        text(&o)
    );
    s.subprocesses = true;
    assert!(text(&sh("/bin/ls /usr", &s)).contains("lib"));
    // nothing survives the sandbox, and the pipes do not hang
    let t = std::time::Instant::now();
    s.time = Duration::from_secs(1);
    assert_eq!(sh("sleep 30 & echo x", &s).end, End::Exit(0));
    assert_eq!(sh("sleep 30", &s).end, End::TimeOut);
    s.time = Duration::from_secs(20);
    s.cpu_seconds = 1;
    let o = sh("while :; do :; done", &s);
    assert!(matches!(o.end, End::Killed(_)), "{:?}", o.end);
    s.output = 1000;
    let o = sh(
        "i=0; while [ $i -lt 5000 ]; do echo 0123456789; i=$((i+1)); done",
        &s,
    );
    assert!(o.truncated && o.stdout.len() == 1000);
    assert!(t.elapsed() < Duration::from_secs(10), "{:?}", t.elapsed());
    s.file_size = 1000;
    let d = std::env::temp_dir().join(format!("dsml-sandbox-size-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    s.write = vec![d.clone()];
    s.dir = Some(d.clone());
    sh("head -c 100000 /dev/zero > big", &s);
    assert!(std::fs::metadata(d.join("big")).unwrap().len() <= 1000);
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn python_cannot_reach_network_processes_or_memory() {
    let python = "/usr/bin/python3";
    if !std::path::Path::new(python).exists() {
        eprintln!("skipped: no {python}");
        return;
    }
    let s = Sandbox::default();
    let py = |code: &str, s: &Sandbox| run(python, &["-I", "-c", code], b"", s).unwrap();
    let o = py("import threading as t, math; x=[]; a=t.Thread(target=lambda: x.append(1)); a.start(); a.join(); print(math.sqrt(16), x)", &s);
    assert_eq!(text(&o).trim(), "4.0 [1]", "threads and libraries work");
    for attack in [
        "import socket; socket.socket()",
        "import socket; socket.socket(socket.AF_UNIX)",
        "import os; os.fork()",
        "import os; os.setsid()",
        "import os; os.unshare(os.CLONE_NEWUSER)",
        "import os; os.kill(1, 0) or os.kill(os.getppid(), 9)",
        "import ctypes; c = ctypes.CDLL(None, use_errno=True); r = c.ptrace(16, 1, 0, 0); assert r == 0",
        "x = bytearray(4 << 30)",
        "open('/etc/passwd')",
    ] {
        let o = py(attack, &s);
        assert_ne!(o.end, End::Exit(0), "{attack}");
    }
    let mut open = Sandbox::resources_only();
    assert_eq!(
        py("import socket; socket.socket()", &open).end,
        End::Exit(0)
    );
    open.env = vec![];
    std::env::set_var("SECRET_FOR_TEST", "x");
    let o = py("import os; print('SECRET_FOR_TEST' in os.environ)", &open);
    assert_eq!(text(&o).trim(), "False");
}

#[test]
fn input_and_errors() {
    check(&Sandbox::default()).unwrap();
    let o = run("/bin/cat", &[], b"hello", &Sandbox::default()).unwrap();
    assert_eq!((o.end, &o.stdout[..]), (End::Exit(0), &b"hello"[..]));
    assert!(
        run("cat", &[], b"", &Sandbox::default()).is_err(),
        "relative path"
    );
    assert!(run("/nonexistent", &[], b"", &Sandbox::default()).is_err());
    let s = Sandbox {
        read: vec!["/nonexistent".into()],
        ..Sandbox::default()
    };
    assert!(run("/bin/cat", &[], b"", &s).is_err());
}
