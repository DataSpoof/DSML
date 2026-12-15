//! Mutation fuzzing of every untrusted-input parser on stable Rust.
//!
//! Each target in `dsml::fuzz::TARGETS` gets its valid seed files plus random mutations
//! (bit flips, byte overwrites, truncation, duplication, splices and random junk). A panic
//! or an input that takes longer than `SLOW` is a failure. Set `DSML_FUZZ_ITERS` to run
//! more mutations per target (CI's scheduled job uses a larger value); the default keeps
//! the normal test run fast, and `DSML_FUZZ_TARGET` to fuzz a single target. Coverage-guided
//! fuzzing lives in `fuzz/` (`cargo fuzz`).

use dsml::core::Rng;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::{Duration, Instant};

const SLOW: Duration = Duration::from_secs(2);

fn mutate(seed: &[u8], rng: &mut Rng, other: &[u8]) -> Vec<u8> {
    let mut d = seed.to_vec();
    let edits = 1 + rng.gen_range(4);
    for _ in 0..edits {
        let len = d.len();
        match rng.gen_range(8) {
            0 if len > 0 => {
                let i = rng.gen_range(len);
                d[i] ^= 1 << rng.gen_range(8);
            }
            1 if len > 0 => {
                let i = rng.gen_range(len);
                d[i] = [0, 1, 0x7f, 0x80, 0xff, rng.gen_range(256) as u8][rng.gen_range(6)];
            }
            2 if len > 0 => d.truncate(rng.gen_range(len)),
            3 if len > 0 => {
                let a = rng.gen_range(len);
                let b = (a + 1 + rng.gen_range(16)).min(len);
                let chunk = d[a..b].to_vec();
                let at = rng.gen_range(len);
                d.splice(at..at, chunk);
            }
            4 if !other.is_empty() => {
                let a = rng.gen_range(other.len());
                let b = (a + 1 + rng.gen_range(64)).min(other.len());
                let at = rng.gen_range(len + 1);
                d.splice(at..at, other[a..b].iter().copied());
            }
            5 if len >= 4 => {
                // overwrite a 32-bit little-endian field with an extreme value
                let i = rng.gen_range(len - 3);
                let v: u32 = [0, 1, 0x7fff_ffff, 0xffff_ffff, 0x8000_0000][rng.gen_range(5)];
                d[i..i + 4].copy_from_slice(&v.to_le_bytes());
            }
            6 => {
                let n = rng.gen_range(32);
                let at = rng.gen_range(len + 1);
                d.splice(at..at, (0..n).map(|_| rng.gen_range(256) as u8));
            }
            _ if len > 1 => {
                let a = rng.gen_range(len);
                let b = rng.gen_range(len);
                d.swap(a, b);
            }
            _ => d.push(rng.gen_range(256) as u8),
        }
    }
    d
}

#[test]
fn parsers_never_panic_on_mutated_input() {
    let iters: usize = std::env::var("DSML_FUZZ_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(150);
    // keep the expected Err results quiet but report real panics
    let last_panic = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let lp = last_panic.clone();
    std::panic::set_hook(Box::new(move |info| {
        if let Ok(mut g) = lp.lock() {
            *g = info.to_string();
        }
    }));
    let mut failures = vec![];
    let mut total = 0usize;
    let only = std::env::var("DSML_FUZZ_TARGET").ok();
    for (ti, &target) in dsml::fuzz::TARGETS.iter().enumerate() {
        if only.as_deref().is_some_and(|o| o != target) {
            continue;
        }
        let seeds = dsml::fuzz::seeds(target);
        assert!(!seeds.is_empty(), "{target}: no seeds");
        let mut rng = Rng::new(1_000 + ti as u64);
        let mut inputs: Vec<Vec<u8>> = seeds.clone();
        inputs.push(vec![]);
        inputs.push(vec![0; 64]);
        inputs.push(vec![0xff; 64]);
        for i in 0..iters {
            let seed = &seeds[i % seeds.len()];
            let other = &seeds[(i + 1) % seeds.len()];
            inputs.push(mutate(seed, &mut rng, other));
        }
        for input in &inputs {
            total += 1;
            let start = Instant::now();
            let outcome = catch_unwind(AssertUnwindSafe(|| dsml::fuzz::run(target, input)));
            let took = start.elapsed();
            match outcome {
                Err(_) => failures.push(format!(
                    "{target}: panic ({}) on {} bytes: {:02x?}",
                    last_panic.lock().map(|g| g.clone()).unwrap_or_default(),
                    input.len(),
                    &input[..input.len().min(48)]
                )),
                Ok(known) => assert!(known, "unknown target {target}"),
            }
            if took > SLOW {
                failures.push(format!("{target}: {took:?} on {} bytes", input.len()));
            }
        }
    }
    let _ = std::panic::take_hook();
    assert!(
        failures.is_empty(),
        "{} of {total} fuzz inputs failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn every_target_accepts_its_own_seeds_without_panicking() {
    for &target in dsml::fuzz::TARGETS {
        for seed in dsml::fuzz::seeds(target) {
            assert!(dsml::fuzz::run(target, &seed), "{target}");
        }
    }
    assert!(!dsml::fuzz::run("no-such-target", b""));
}
