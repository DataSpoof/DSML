//! Ring all-reduce across separate OS processes over authenticated TCP.

use std::net::TcpListener;
use std::process::{Child, Command, Stdio};

/// Find free ports by binding to port 0, then release them for the workers.
fn free_addrs(n: usize) -> String {
    let ls: Vec<TcpListener> = (0..n)
        .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
        .collect();
    ls.iter()
        .map(|l| l.local_addr().unwrap().to_string())
        .collect::<Vec<_>>()
        .join(",")
}

/// Start every rank concurrently; the key goes through the environment, not argv.
fn spawn(addrs: &str, keys: &[&str], n: usize) -> Vec<Child> {
    keys.iter()
        .enumerate()
        .map(|(r, key)| {
            Command::new(env!("CARGO_BIN_EXE_dsml-ring-worker"))
                .args([
                    "--rank",
                    &r.to_string(),
                    "--addrs",
                    addrs,
                    "--n",
                    &n.to_string(),
                ])
                .env("DSML_RING_KEY", key)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect()
}

#[test]
fn three_processes_all_reduce() {
    let (world, n) = (3, 5000);
    let key = "multiprocess-test-key-0123456789";
    let children = spawn(&free_addrs(world), &[key; 3], n);
    let want_sum: f64 = (0..world)
        .flat_map(|r| (0..n).map(move |i| (r * 1000 + i) as f64))
        .sum();
    for (r, c) in children.into_iter().enumerate() {
        let o = c.wait_with_output().unwrap();
        let out = String::from_utf8_lossy(&o.stdout).to_string();
        assert!(
            o.status.success(),
            "rank {r}: {}",
            String::from_utf8_lossy(&o.stderr)
        );
        assert!(
            out.contains(&format!("sum {want_sum} first 3000")),
            "rank {r}: {out}"
        );
    }
}

#[test]
fn a_process_with_the_wrong_key_cannot_join() {
    let keys = ["correct-key-0123456789", "attacker-key-0123456789"];
    for c in spawn(&free_addrs(2), &keys, 10) {
        let o = c.wait_with_output().unwrap();
        assert!(!o.status.success());
        assert!(
            String::from_utf8_lossy(&o.stderr).contains("authentication")
                || String::from_utf8_lossy(&o.stderr).contains("ring")
        );
    }
}
