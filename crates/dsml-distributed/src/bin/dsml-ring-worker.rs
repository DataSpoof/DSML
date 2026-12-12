//! One rank of a TCP ring all-reduce, for multi-process and multi-machine runs.
//!
//! ```text
//! DSML_RING_KEY=<secret, ≥16 bytes> dsml-ring-worker --rank R --addrs host:port,host:port,... [--n N]
//! ```
//!
//! Each rank contributes the vector `[R·1000 + i for i in 0..N]` and prints the reduced
//! vector's sum and first value, so a launcher can check the result. The key is read from
//! the environment so that it never appears in the process list.

use dsml_distributed::net::{RingConfig, TcpRing};
use std::net::ToSocketAddrs;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let usage = "usage: DSML_RING_KEY=... dsml-ring-worker --rank R --addrs a:p,b:p,... [--n N]";
    let rank: usize = arg(&args, "--rank")
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| {
            eprintln!("{usage}");
            std::process::exit(2)
        });
    let addrs: Vec<std::net::SocketAddr> = arg(&args, "--addrs")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|a| {
            a.to_socket_addrs()
                .ok()
                .and_then(|mut it| it.next())
                .unwrap_or_else(|| {
                    eprintln!("bad address {a}");
                    std::process::exit(2)
                })
        })
        .collect();
    let n: usize = arg(&args, "--n")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1000);
    let key = std::env::var("DSML_RING_KEY")
        .unwrap_or_default()
        .into_bytes();
    let cfg = RingConfig::new(addrs, rank, key);
    let result = TcpRing::connect(&cfg).and_then(|mut ring| {
        let mut v: Vec<f64> = (0..n).map(|i| (rank * 1000 + i) as f64).collect();
        ring.all_reduce_sum(&mut v)?;
        ring.barrier()?;
        Ok(v)
    });
    match result {
        Ok(v) => println!("rank {rank} sum {} first {}", v.iter().sum::<f64>(), v[0]),
        Err(e) => {
            eprintln!("rank {rank}: {e}");
            std::process::exit(1)
        }
    }
}
