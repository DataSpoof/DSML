//! Cryptographically secure randomness for keys, nonces, tokens and privacy noise.
//!
//! [`dsml_core::Rng`] is reproducible by design: whoever knows its 64-bit seed knows every value.
//! That is right for experiments and wrong for secrets. [`SecureRng`] is a ChaCha20 generator
//! seeded with [`entropy`] from the operating system. After every refill it overwrites its own
//! key ("fast key erasure"), so a later memory disclosure does not reveal earlier output.

use crate::aead::chacha20_block;
use crate::ed25519::Sha512;

/// 32 bytes of seed material from the operating system.
///
/// `std` has no direct call for this, but the keys of `RandomState` come from the operating
/// system's secure generator (`getrandom`, `ProcessPrng`, `CCRandomGenerateBytes`). They are drawn once
/// per thread, so this function starts four threads and takes 128 fresh bits from each. Where
/// `/dev/urandom` exists it adds 64 more bytes. Everything is hashed with SHA-512.
///
/// # Panics
/// Panics when no thread can be started and `/dev/urandom` is missing: continuing with a
/// guessable seed would be worse.
pub fn entropy() -> [u8; 32] {
    use std::hash::{BuildHasher, Hasher};
    // two keyed hashes of fixed inputs carry the 128-bit key of one thread's `RandomState`
    let draw = || {
        let state = std::collections::hash_map::RandomState::new();
        let mut out = [0u8; 16];
        for (i, half) in out.chunks_mut(8).enumerate() {
            let mut h = state.build_hasher();
            h.write_u64(i as u64);
            half.copy_from_slice(&h.finish().to_le_bytes());
        }
        out
    };
    let mut hash = Sha512::new();
    let mut sources = 0;
    let threads: Vec<_> = (0..4)
        .filter_map(|_| std::thread::Builder::new().spawn(draw).ok())
        .collect();
    for t in threads {
        if let Ok(bytes) = t.join() {
            hash.update(&bytes);
            sources += 1;
        }
    }
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        let mut b = [0u8; 64];
        if f.read_exact(&mut b).is_ok() {
            hash.update(&b);
            sources += 4;
        }
    }
    assert!(sources >= 2, "no operating-system randomness available");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    hash.update(&now.to_le_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&hash.finalize()[..32]);
    out
}

/// A cryptographically secure generator. It is neither `Clone` nor serialisable, so its state
/// cannot be duplicated by accident.
pub struct SecureRng {
    key: [u8; 32],
    buf: [u8; 512],
    used: usize,
}

impl std::fmt::Debug for SecureRng {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SecureRng([REDACTED])")
    }
}

impl Default for SecureRng {
    fn default() -> Self {
        Self::new()
    }
}

impl SecureRng {
    /// A generator seeded from the operating system.
    pub fn new() -> Self {
        Self::from_key(entropy())
    }
    /// A deterministic stream from a 256-bit **secret** key, for example one that two parties agreed on.
    /// The output is exactly as secret as the key.
    pub fn from_key(key: [u8; 32]) -> Self {
        SecureRng {
            key,
            buf: [0; 512],
            used: 512,
        }
    }
    fn refill(&mut self) {
        for (i, block) in self.buf.chunks_mut(64).enumerate() {
            block.copy_from_slice(&chacha20_block(&self.key, i as u32, &[0; 12]));
        }
        self.key.copy_from_slice(&self.buf[..32]);
        self.buf[..32].fill(0);
        self.used = 32;
    }
    pub fn fill(&mut self, out: &mut [u8]) {
        for o in out {
            if self.used == self.buf.len() {
                self.refill();
            }
            *o = std::mem::take(&mut self.buf[self.used]);
            self.used += 1;
        }
    }
    pub fn bytes<const N: usize>(&mut self) -> [u8; N] {
        let mut b = [0u8; N];
        self.fill(&mut b);
        b
    }
    pub fn next_u64(&mut self) -> u64 {
        u64::from_le_bytes(self.bytes())
    }
    /// Uniform in `0..n` without modulo bias.
    ///
    /// # Panics
    /// Panics if `n` is 0.
    pub fn below(&mut self, n: u128) -> u128 {
        assert!(n > 0, "below(0)");
        if n.is_power_of_two() {
            return u128::from_le_bytes(self.bytes()) & (n - 1);
        }
        let limit = u128::MAX - u128::MAX % n;
        loop {
            let v = u128::from_le_bytes(self.bytes());
            if v < limit {
                return v % n;
            }
        }
    }
}

/// A random token of `n_bytes` bytes, hex encoded.
pub fn token(n_bytes: usize) -> String {
    let mut b = vec![0u8; n_bytes];
    SecureRng::new().fill(&mut b);
    crate::crypto::to_hex(&b)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn streams_are_fresh_uniform_and_keyed() {
        assert_ne!(entropy(), entropy());
        assert_ne!(token(16), token(16));
        let (mut a, mut b) = (SecureRng::from_key([7; 32]), SecureRng::from_key([7; 32]));
        let mut whole = vec![0u8; 2000];
        a.fill(&mut whole);
        let mut parts = vec![0u8; 2000];
        for c in parts.chunks_mut(77) {
            b.fill(c);
        }
        assert_eq!(whole, parts, "the split of reads does not matter");
        let mut r = SecureRng::new();
        let mut counts = [0usize; 6];
        for _ in 0..60_000 {
            counts[r.below(6) as usize] += 1;
        }
        // five standard deviations (sd is 91)
        assert!(
            counts.iter().all(|c| (9_540..10_460).contains(c)),
            "{counts:?}"
        );
        let ones: u32 = (0..10_000).map(|_| r.next_u64().count_ones()).sum();
        assert!((318_000..322_000).contains(&ones), "{ones}");
        assert_eq!(format!("{r:?}"), "SecureRng([REDACTED])");
    }
}
