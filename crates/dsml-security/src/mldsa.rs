//! ML-DSA post-quantum signatures (FIPS 204), parameter sets 65 and 87.
//!
//! Ed25519 falls to a large quantum computer; ML-DSA is NIST's replacement. Models that must stay
//! trustworthy for many years can be signed with both: see [`crate::Signer::hybrid`].
//!
//! The secret key is the 32-byte seed ξ of the standard, expanded for every signature. Signing is
//! hedged: fresh randomness is mixed in, which protects against fault attacks. Coefficient
//! arithmetic has no secret-dependent branches or table lookups in optimised builds.
//!
//! Tested against OpenSSL 3.5 in both directions (`scripts/check_mldsa.py`), but **not externally
//! audited**.

use crate::crypto::constant_time_eq;
use crate::keccak::Shake;
use dsml_core::{DsmlError, Result};

const Q: u32 = 8_380_417;
const N: usize = 256;
const D: u32 = 13;
const GAMMA1: u32 = 1 << 19;
const GAMMA2: u32 = (Q - 1) / 32;

/// A parameter set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// Security category 3 (comparable to AES-192). Public key 1952 bytes, signature 3309 bytes.
    MlDsa65,
    /// Security category 5 (comparable to AES-256). Public key 2592 bytes, signature 4627 bytes.
    MlDsa87,
}

struct Params {
    k: usize,
    l: usize,
    eta: u32,
    tau: usize,
    omega: usize,
    c_len: usize,
}

impl Params {
    fn beta(&self) -> u32 {
        self.tau as u32 * self.eta
    }
}

impl Level {
    fn params(self) -> Params {
        match self {
            Level::MlDsa65 => Params {
                k: 6,
                l: 5,
                eta: 4,
                tau: 49,
                omega: 55,
                c_len: 48,
            },
            Level::MlDsa87 => Params {
                k: 8,
                l: 7,
                eta: 2,
                tau: 60,
                omega: 75,
                c_len: 64,
            },
        }
    }
    pub fn public_key_len(self) -> usize {
        32 + 320 * self.params().k
    }
    pub fn signature_len(self) -> usize {
        let p = self.params();
        p.c_len + 640 * p.l + p.omega + p.k
    }
}

/// Coefficients are always kept in `0..Q`.
type Poly = [u32; N];
const ZERO: Poly = [0; N];

fn sub_q(a: u32) -> u32 {
    let t = a.wrapping_sub(Q);
    t.wrapping_add(Q & (t >> 31).wrapping_neg())
}
fn add(a: u32, b: u32) -> u32 {
    sub_q(a + b)
}
fn sub(a: u32, b: u32) -> u32 {
    sub_q(a + Q - b)
}
fn mul(a: u32, b: u32) -> u32 {
    // the divisor is a constant, so optimised builds use multiplications, not a variable-time division
    (u64::from(a) * u64::from(b) % u64::from(Q)) as u32
}
/// Distance from zero modulo Q.
fn norm(a: u32) -> u32 {
    a.min(Q - a)
}

const ZETAS: [u32; N] = {
    let mut z = [0u32; N];
    let mut i = 0;
    while i < N {
        // 1753 to the power of i with its 8 bits reversed
        let mut e = (i as u8).reverse_bits();
        let (mut base, mut acc) = (1753u64, 1u64);
        while e > 0 {
            if e & 1 == 1 {
                acc = acc * base % Q as u64;
            }
            base = base * base % Q as u64;
            e >>= 1;
        }
        z[i] = acc as u32;
        i += 1;
    }
    z
};

fn ntt(w: &mut Poly) {
    let (mut m, mut len) = (0, 128);
    while len >= 1 {
        for start in (0..N).step_by(2 * len) {
            m += 1;
            for j in start..start + len {
                let t = mul(ZETAS[m], w[j + len]);
                w[j + len] = sub(w[j], t);
                w[j] = add(w[j], t);
            }
        }
        len /= 2;
    }
}
fn inv_ntt(w: &mut Poly) {
    let (mut m, mut len) = (N, 1);
    while len < N {
        for start in (0..N).step_by(2 * len) {
            m -= 1;
            for j in start..start + len {
                let t = w[j];
                w[j] = add(t, w[j + len]);
                w[j + len] = mul(Q - ZETAS[m], sub(t, w[j + len]));
            }
        }
        len *= 2;
    }
    for x in w.iter_mut() {
        *x = mul(*x, 8_347_681); // 256^-1 mod Q
    }
}
fn ntt_all(v: &[Poly]) -> Vec<Poly> {
    let mut v = v.to_vec();
    v.iter_mut().for_each(ntt);
    v
}
fn zip(a: &Poly, b: &Poly, f: impl Fn(u32, u32) -> u32) -> Poly {
    std::array::from_fn(|i| f(a[i], b[i]))
}
/// NTT⁻¹(c ∘ v̂) for every polynomial of the vector.
fn scale(c: &Poly, v: &[Poly]) -> Vec<Poly> {
    v.iter()
        .map(|p| {
            let mut r = zip(c, p, mul);
            inv_ntt(&mut r);
            r
        })
        .collect()
}
/// Â ∘ v̂, still in the NTT domain.
fn mat_vec(a: &[Vec<Poly>], v: &[Poly]) -> Vec<Poly> {
    a.iter()
        .map(|row| {
            row.iter().zip(v).fold(ZERO, |acc, (x, y)| {
                std::array::from_fn(|i| add(acc[i], mul(x[i], y[i])))
            })
        })
        .collect()
}
fn too_long(v: &[Poly], bound: u32) -> bool {
    v.iter().flatten().any(|&c| norm(c) >= bound)
}

// ---------------------------------------------------------------- sampling

fn expand_a(rho: &[u8], p: &Params) -> Vec<Vec<Poly>> {
    (0..p.k)
        .map(|r| {
            (0..p.l)
                .map(|s| {
                    let mut x = Shake::shake128(&[rho, &[s as u8, r as u8]]);
                    let mut a = ZERO;
                    let mut n = 0;
                    while n < N {
                        let [b0, b1, b2] = x.bytes::<3>();
                        let v = u32::from_le_bytes([b0, b1, b2 & 0x7f, 0]);
                        if v < Q {
                            a[n] = v;
                            n += 1;
                        }
                    }
                    a
                })
                .collect()
        })
        .collect()
}

fn expand_s(rho: &[u8], p: &Params) -> Vec<Poly> {
    (0..p.k + p.l)
        .map(|r| {
            let mut x = Shake::shake256(&[rho, &(r as u16).to_le_bytes()]);
            let mut a = ZERO;
            let mut n = 0;
            while n < N {
                let [b] = x.bytes::<1>();
                for h in [u32::from(b & 15), u32::from(b >> 4)] {
                    let v = match p.eta {
                        2 if h < 15 => h % 5,
                        4 if h < 9 => h,
                        _ => continue,
                    };
                    if n < N {
                        a[n] = sub(p.eta, v);
                        n += 1;
                    }
                }
            }
            a
        })
        .collect()
}

fn sample_in_ball(seed: &[u8], tau: usize) -> Poly {
    let mut x = Shake::shake256(&[seed]);
    let mut signs = u64::from_le_bytes(x.bytes());
    let mut c = ZERO;
    for i in N - tau..N {
        let j = loop {
            let [j] = x.bytes::<1>();
            if usize::from(j) <= i {
                break usize::from(j);
            }
        };
        c[i] = c[j];
        c[j] = if signs & 1 == 1 { Q - 1 } else { 1 };
        signs >>= 1;
    }
    c
}

// ---------------------------------------------------------------- rounding

/// r = r1·2^13 + r0; returns (r1, r0 mod Q).
fn power2round(r: u32) -> (u32, u32) {
    let r1 = (r + (1 << (D - 1)) - 1) >> D;
    (r1, sub(r, r1 << D))
}
/// r = r1·2γ2 + r0 with the wrap-around rule of the standard; returns (r1, r0 mod Q).
fn decompose(r: u32) -> (u32, u32) {
    // The quotient is 16 only for the top values, where r - 16·2γ2 = r - (Q - 1). The standard maps those
    // to r1 = 0 and r0 one lower, which modulo Q is r itself: exactly what masking r1 gives.
    let r1 = ((r + GAMMA2 - 1) / (2 * GAMMA2)) & 15;
    (r1, sub(r, r1 * 2 * GAMMA2))
}
fn high(r: u32) -> u32 {
    decompose(r).0
}
fn use_hint(hint: bool, r: u32) -> u32 {
    let (r1, r0) = decompose(r);
    match (hint, r0 != 0 && r0 <= Q / 2) {
        (false, _) => r1,
        (true, true) => (r1 + 1) & 15,
        (true, false) => (r1 + 15) & 15,
    }
}

// ---------------------------------------------------------------- encoding

/// Append 256 values of `bits` bits each, least significant bit first.
fn pack(out: &mut Vec<u8>, p: &Poly, bits: u32, f: impl Fn(u32) -> u32) {
    let (mut acc, mut n) = (0u64, 0);
    for &c in p {
        acc |= u64::from(f(c)) << n;
        n += bits;
        while n >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            n -= 8;
        }
    }
}
fn unpack(b: &[u8], bits: u32, f: impl Fn(u32) -> u32) -> Poly {
    let (mut acc, mut n, mut at) = (0u64, 0, 0);
    std::array::from_fn(|_| {
        while n < bits {
            acc |= u64::from(b[at]) << n;
            at += 1;
            n += 8;
        }
        let v = (acc & ((1 << bits) - 1)) as u32;
        acc >>= bits;
        n -= bits;
        f(v)
    })
}

struct Keys {
    rho: [u8; 32],
    k_seed: [u8; 32],
    tr: [u8; 64],
    a: Vec<Vec<Poly>>,
    s1: Vec<Poly>,
    s2: Vec<Poly>,
    t0: Vec<Poly>,
    public: Vec<u8>,
}

fn expand(level: Level, seed: &[u8; 32]) -> Keys {
    let p = level.params();
    let mut h = Shake::shake256(&[seed, &[p.k as u8, p.l as u8]]);
    let rho: [u8; 32] = h.bytes();
    let rho2: [u8; 64] = h.bytes();
    let k_seed: [u8; 32] = h.bytes();
    let a = expand_a(&rho, &p);
    let mut s1 = expand_s(&rho2, &p);
    let s2 = s1.split_off(p.l);
    let mut t = mat_vec(&a, &ntt_all(&s1));
    let mut public = rho.to_vec();
    let mut t0 = vec![];
    for (t, s) in t.iter_mut().zip(&s2) {
        inv_ntt(t);
        let t = zip(t, s, add);
        pack(&mut public, &t, 10, |c| power2round(c).0);
        t0.push(t.map(|c| power2round(c).1));
    }
    let tr = Shake::shake256(&[&public]).bytes();
    Keys {
        rho,
        k_seed,
        tr,
        a,
        s1,
        s2,
        t0,
        public,
    }
}

/// The public key belonging to a secret seed.
pub fn public_key(level: Level, seed: &[u8; 32]) -> Vec<u8> {
    expand(level, seed).public
}

fn message_hash(tr: &[u8], context: &[u8], msg: &[u8]) -> Result<[u8; 64]> {
    let len = u8::try_from(context.len())
        .map_err(|_| DsmlError::invalid("an ML-DSA context has at most 255 bytes"))?;
    Ok(Shake::shake256(&[tr, &[0, len], context, msg]).bytes())
}

/// Sign `msg` under an optional `context` string (use `b""` for none).
pub fn sign(level: Level, seed: &[u8; 32], msg: &[u8], context: &[u8]) -> Result<Vec<u8>> {
    sign_with(level, seed, msg, context, &crate::SecureRng::new().bytes())
}

fn sign_with(
    level: Level,
    seed: &[u8; 32],
    msg: &[u8],
    context: &[u8],
    rnd: &[u8; 32],
) -> Result<Vec<u8>> {
    let p = level.params();
    let key = expand(level, seed);
    debug_assert_eq!(key.rho[..], key.public[..32]);
    let mu = message_hash(&key.tr, context, msg)?;
    let rho2: [u8; 64] = Shake::shake256(&[&key.k_seed, rnd, &mu]).bytes();
    let (s1, s2, t0) = (ntt_all(&key.s1), ntt_all(&key.s2), ntt_all(&key.t0));
    // each round succeeds with probability of about 1/4 to 1/5; the counter limit is unreachable
    for kappa in (0..u16::MAX as usize - p.l).step_by(p.l) {
        let y: Vec<Poly> = (0..p.l)
            .map(|r| {
                let n = ((kappa + r) as u16).to_le_bytes();
                let b = Shake::shake256(&[&rho2, &n]).bytes::<640>();
                unpack(&b, 20, |v| sub(GAMMA1, v))
            })
            .collect();
        let mut w = mat_vec(&key.a, &ntt_all(&y));
        w.iter_mut().for_each(inv_ntt);
        let mut w1 = vec![];
        w.iter().for_each(|p| pack(&mut w1, p, 4, high));
        let mut sig = vec![0u8; p.c_len];
        Shake::shake256(&[&mu, &w1]).read(&mut sig);
        let mut c = sample_in_ball(&sig, p.tau);
        ntt(&mut c);
        let z: Vec<Poly> = y
            .iter()
            .zip(scale(&c, &s1))
            .map(|(y, s)| zip(y, &s, add))
            .collect();
        let r: Vec<Poly> = w
            .iter()
            .zip(scale(&c, &s2))
            .map(|(w, s)| zip(w, &s, sub))
            .collect();
        let low: Vec<Poly> = r.iter().map(|p| p.map(|x| decompose(x).1)).collect();
        if too_long(&z, GAMMA1 - p.beta()) || too_long(&low, GAMMA2 - p.beta()) {
            continue;
        }
        let ct0 = scale(&c, &t0);
        if too_long(&ct0, GAMMA2) {
            continue;
        }
        for q in &z {
            pack(&mut sig, q, 20, |v| sub(GAMMA1, v));
        }
        let mut hints = vec![0u8; p.omega + p.k];
        let mut n = 0;
        for (i, (r, t)) in r.iter().zip(&ct0).enumerate() {
            for j in 0..N {
                if high(r[j]) != high(add(r[j], t[j])) {
                    if n < p.omega {
                        hints[n] = j as u8;
                    }
                    n += 1;
                }
            }
            hints[p.omega + i] = n.min(p.omega) as u8;
        }
        if n > p.omega {
            continue;
        }
        sig.extend(hints);
        return Ok(sig);
    }
    Err(DsmlError::numerical("ML-DSA signing did not converge"))
}

/// The positions of set hint bits; `None` unless the encoding is the unique canonical one.
fn decode_hints(b: &[u8], p: &Params) -> Option<Vec<[bool; N]>> {
    let mut out = vec![[false; N]; p.k];
    let mut at = 0;
    for (i, h) in out.iter_mut().enumerate() {
        let end = usize::from(b[p.omega + i]);
        if end < at || end > p.omega {
            return None;
        }
        let positions = &b[at..end];
        if positions.windows(2).any(|w| w[0] >= w[1]) {
            return None;
        }
        positions.iter().for_each(|&j| h[usize::from(j)] = true);
        at = end;
    }
    b[at..p.omega].iter().all(|&x| x == 0).then_some(out)
}

/// Verify a signature made by [`sign`] with the same `context`.
pub fn verify(level: Level, public: &[u8], msg: &[u8], context: &[u8], sig: &[u8]) -> Result<()> {
    let p = level.params();
    let bad = || DsmlError::security("ML-DSA signature verification failed");
    if public.len() != level.public_key_len() || sig.len() != level.signature_len() {
        return Err(bad());
    }
    let (c_seed, rest) = sig.split_at(p.c_len);
    let (z, hints) = rest.split_at(640 * p.l);
    let hints = decode_hints(hints, &p).ok_or_else(bad)?;
    let z: Vec<Poly> = z
        .chunks(640)
        .map(|b| unpack(b, 20, |v| sub(GAMMA1, v)))
        .collect();
    if too_long(&z, GAMMA1 - p.beta()) {
        return Err(bad());
    }
    let tr: [u8; 64] = Shake::shake256(&[public]).bytes();
    let mu = message_hash(&tr, context, msg)?;
    let mut c = sample_in_ball(c_seed, p.tau);
    ntt(&mut c);
    let az = mat_vec(&expand_a(&public[..32], &p), &ntt_all(&z));
    let mut w1 = vec![];
    for ((az, t1), h) in az.iter().zip(public[32..].chunks(320)).zip(&hints) {
        let mut t = unpack(t1, 10, |v| v << D);
        ntt(&mut t);
        let mut w: Poly = std::array::from_fn(|i| sub(az[i], mul(c[i], t[i])));
        inv_ntt(&mut w);
        let w: Poly = std::array::from_fn(|i| use_hint(h[i], w[i]));
        pack(&mut w1, &w, 4, |v| v);
    }
    let mut want = vec![0u8; p.c_len];
    Shake::shake256(&[&mu, &w1]).read(&mut want);
    if constant_time_eq(&want, c_seed) {
        Ok(())
    } else {
        Err(bad())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Slow, literal versions of the standard's rounding rules.
    #[test]
    fn rounding_matches_the_definition() {
        let centred = |r: i64, m: i64| {
            let x = r.rem_euclid(m);
            if x > m / 2 {
                x - m
            } else {
                x
            }
        };
        let q = i64::from(Q);
        let g = 2 * i64::from(GAMMA2);
        let picks = (0..Q).step_by(997).chain((0..=32).flat_map(|k| {
            let c = k * GAMMA2;
            c.saturating_sub(2)..(c + 3).min(Q)
        }));
        for r in picks {
            let ri = i64::from(r);
            let r0 = centred(ri, 1 << D);
            let got = power2round(r);
            assert_eq!(
                (i64::from(got.0), i64::from(got.1)),
                ((ri - r0) >> D, r0.rem_euclid(q))
            );
            let mut r0 = centred(ri, g);
            let r1 = if ri - r0 == q - 1 {
                r0 -= 1;
                0
            } else {
                (ri - r0) / g
            };
            let got = decompose(r);
            assert_eq!(
                (i64::from(got.0), i64::from(got.1)),
                (r1, r0.rem_euclid(q)),
                "{r}"
            );
        }
    }

    #[test]
    fn ntt_multiplies_polynomials() {
        // (x^255) * (x + 2) = 2·x^255 - 1  modulo x^256 + 1
        let (mut a, mut b) = (ZERO, ZERO);
        a[255] = 1;
        (b[0], b[1]) = (2, 1);
        ntt(&mut a);
        ntt(&mut b);
        let mut c = zip(&a, &b, mul);
        inv_ntt(&mut c);
        let mut want = ZERO;
        (want[0], want[255]) = (Q - 1, 2);
        assert_eq!(c, want);
    }

    #[test]
    fn sign_verify_and_reject() {
        for level in [Level::MlDsa65, Level::MlDsa87] {
            let pk = public_key(level, &[1; 32]);
            assert_eq!(pk.len(), level.public_key_len());
            for i in 0..8u8 {
                let sig = sign(level, &[1; 32], &[i; 40], b"model").unwrap();
                assert_eq!(sig.len(), level.signature_len());
                verify(level, &pk, &[i; 40], b"model", &sig).unwrap();
                assert!(verify(level, &pk, &[i + 1; 40], b"model", &sig).is_err());
                assert!(verify(level, &pk, &[i; 40], b"", &sig).is_err());
                let at = sig.len() / 8 * usize::from(i);
                let mut bad = sig.clone();
                bad[at] ^= 1;
                assert!(verify(level, &pk, &[i; 40], b"model", &bad).is_err());
            }
            let other = public_key(level, &[2; 32]);
            let sig = sign(level, &[1; 32], b"m", b"").unwrap();
            assert!(verify(level, &other, b"m", b"", &sig).is_err());
            assert!(verify(level, &pk[1..], b"m", b"", &sig).is_err());
            assert!(verify(level, &pk, b"m", b"", &sig[1..]).is_err());
            // a second encoding of the same hints must not be accepted
            let p = level.params();
            let mut b = vec![0u8; p.omega + p.k];
            assert!(decode_hints(&b, &p).is_some());
            b[p.omega - 1] = 7;
            assert!(decode_hints(&b, &p).is_none());
        }
    }
}
