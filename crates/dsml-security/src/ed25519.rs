//! Ed25519 public-key signatures (RFC 8032) and SHA-512 (FIPS 180-4).
//!
//! Public-key signing lets a publisher sign a model artifact with a private key and lets anyone
//! verify it with the public key. Nobody needs a shared secret, unlike HMAC.
//!
//! The field and group arithmetic follows the well-studied TweetNaCl reference design:
//! 16 limbs of 16 bits, a constant-time conditional swap in the Montgomery-style ladder, and
//! branch-free reduction modulo the group order. The implementation is verified against the
//! RFC 8032 test vectors (see tests). Verification is strict:
//! * `S` must be canonical (`S < L`);
//! * public keys must decode to a curve point.
//!
//! As with the rest of `dsml-security`, deployments with formal compliance requirements should
//! use an audited library; this module exists so the core workspace stays dependency-free.

use dsml_core::{DsmlError, Result};

// ---------------------------------------------------------------- SHA-512

const K512: [u64; 80] = [
    0x428a2f98d728ae22,
    0x7137449123ef65cd,
    0xb5c0fbcfec4d3b2f,
    0xe9b5dba58189dbbc,
    0x3956c25bf348b538,
    0x59f111f1b605d019,
    0x923f82a4af194f9b,
    0xab1c5ed5da6d8118,
    0xd807aa98a3030242,
    0x12835b0145706fbe,
    0x243185be4ee4b28c,
    0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f,
    0x80deb1fe3b1696b1,
    0x9bdc06a725c71235,
    0xc19bf174cf692694,
    0xe49b69c19ef14ad2,
    0xefbe4786384f25e3,
    0x0fc19dc68b8cd5b5,
    0x240ca1cc77ac9c65,
    0x2de92c6f592b0275,
    0x4a7484aa6ea6e483,
    0x5cb0a9dcbd41fbd4,
    0x76f988da831153b5,
    0x983e5152ee66dfab,
    0xa831c66d2db43210,
    0xb00327c898fb213f,
    0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2,
    0xd5a79147930aa725,
    0x06ca6351e003826f,
    0x142929670a0e6e70,
    0x27b70a8546d22ffc,
    0x2e1b21385c26c926,
    0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df,
    0x650a73548baf63de,
    0x766a0abb3c77b2a8,
    0x81c2c92e47edaee6,
    0x92722c851482353b,
    0xa2bfe8a14cf10364,
    0xa81a664bbc423001,
    0xc24b8b70d0f89791,
    0xc76c51a30654be30,
    0xd192e819d6ef5218,
    0xd69906245565a910,
    0xf40e35855771202a,
    0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,
    0x1e376c085141ab53,
    0x2748774cdf8eeb99,
    0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63,
    0x4ed8aa4ae3418acb,
    0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,
    0x78a5636f43172f60,
    0x84c87814a1f0ab72,
    0x8cc702081a6439ec,
    0x90befffa23631e28,
    0xa4506cebde82bde9,
    0xbef9a3f7b2c67915,
    0xc67178f2e372532b,
    0xca273eceea26619c,
    0xd186b8c721c0c207,
    0xeada7dd6cde0eb1e,
    0xf57d4f7fee6ed178,
    0x06f067aa72176fba,
    0x0a637dc5a2c898a6,
    0x113f9804bef90dae,
    0x1b710b35131c471b,
    0x28db77f523047d84,
    0x32caab7b40c72493,
    0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6,
    0x597f299cfc657e2a,
    0x5fcb6fab3ad6faec,
    0x6c44198c4a475817,
];

/// Streaming SHA-512.
#[derive(Clone)]
pub struct Sha512 {
    h: [u64; 8],
    buf: [u8; 128],
    len: usize,
    total: u128,
}

impl Default for Sha512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha512 {
    pub fn new() -> Self {
        Sha512 {
            h: [
                0x6a09e667f3bcc908,
                0xbb67ae8584caa73b,
                0x3c6ef372fe94f82b,
                0xa54ff53a5f1d36f1,
                0x510e527fade682d1,
                0x9b05688c2b3e6c1f,
                0x1f83d9abfb41bd6b,
                0x5be0cd19137e2179,
            ],
            buf: [0; 128],
            len: 0,
            total: 0,
        }
    }
    fn block(&mut self, b: &[u8]) {
        let mut w = [0u64; 80];
        for (i, wi) in w.iter_mut().take(16).enumerate() {
            *wi = u64::from_be_bytes(b[i * 8..i * 8 + 8].try_into().expect("8 bytes"));
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b_, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K512[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b_) ^ (a & c) ^ (b_ & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b_;
            b_ = a;
            a = t1.wrapping_add(t2);
        }
        for (hi, v) in self.h.iter_mut().zip([a, b_, c, d, e, f, g, h]) {
            *hi = hi.wrapping_add(v);
        }
    }
    pub fn update(&mut self, mut data: &[u8]) {
        self.total += data.len() as u128;
        if self.len > 0 {
            let take = (128 - self.len).min(data.len());
            self.buf[self.len..self.len + take].copy_from_slice(&data[..take]);
            self.len += take;
            data = &data[take..];
            if self.len == 128 {
                let b = self.buf;
                self.block(&b);
                self.len = 0;
            }
        }
        while data.len() >= 128 {
            self.block(&data[..128]);
            data = &data[128..];
        }
        self.buf[..data.len()].copy_from_slice(data);
        self.len += data.len();
    }
    pub fn finalize(mut self) -> [u8; 64] {
        let bits = self.total * 8;
        let mut pad = vec![0x80u8];
        let rem = (self.len + 1) % 128;
        pad.extend(std::iter::repeat(0).take(if rem <= 112 { 112 - rem } else { 240 - rem }));
        pad.extend_from_slice(&bits.to_be_bytes());
        let total = self.total;
        self.update(&pad);
        self.total = total;
        debug_assert_eq!(self.len, 0);
        let mut out = [0u8; 64];
        for (i, v) in self.h.iter().enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&v.to_be_bytes());
        }
        out
    }
}

/// One-shot SHA-512.
pub fn sha512(data: &[u8]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(data);
    h.finalize()
}

fn sha512_parts(parts: &[&[u8]]) -> [u8; 64] {
    let mut h = Sha512::new();
    for p in parts {
        h.update(p);
    }
    h.finalize()
}

// ---------------------------------------------------------------- field arithmetic mod 2^255 - 19

type Gf = [i64; 16];
const GF0: Gf = [0; 16];
const GF1: Gf = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
const D: Gf = [
    0x78a3, 0x1359, 0x4dca, 0x75eb, 0xd8ab, 0x4141, 0x0a4d, 0x0070, 0xe898, 0x7779, 0x4079, 0x8cc7,
    0xfe73, 0x2b6f, 0x6cee, 0x5203,
];
const D2: Gf = [
    0xf159, 0x26b2, 0x9b94, 0xebd6, 0xb156, 0x8283, 0x149a, 0x00e0, 0xd130, 0xeef3, 0x80f2, 0x198e,
    0xfce7, 0x56df, 0xd9dc, 0x2406,
];
const BX: Gf = [
    0xd51a, 0x8f25, 0x2d60, 0xc956, 0xa7b2, 0x9525, 0xc760, 0x692c, 0xdc5c, 0xfdd6, 0xe231, 0xc0a4,
    0x53fe, 0xcd6e, 0x36d3, 0x2169,
];
const BY: Gf = [
    0x6658, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666,
    0x6666, 0x6666, 0x6666, 0x6666,
];
const SQRT_M1: Gf = [
    0xa0b0, 0x4a0e, 0x1b27, 0xc4ee, 0xe478, 0xad2f, 0x1806, 0x2f43, 0xd7a7, 0x3dfb, 0x0099, 0x2b4d,
    0xdf0b, 0x4fc1, 0x2480, 0x2b83,
];

fn car(o: &mut Gf) {
    for i in 0..16 {
        o[i] += 1 << 16;
        let c = o[i] >> 16;
        if i < 15 {
            o[i + 1] += c - 1;
        } else {
            o[0] += 38 * (c - 1);
        }
        o[i] -= c << 16;
    }
}

fn sel(p: &mut Gf, q: &mut Gf, b: i64) {
    let c = !(b - 1);
    for i in 0..16 {
        let t = c & (p[i] ^ q[i]);
        p[i] ^= t;
        q[i] ^= t;
    }
}

fn pack25519(n: &Gf) -> [u8; 32] {
    let mut t = *n;
    car(&mut t);
    car(&mut t);
    car(&mut t);
    for _ in 0..2 {
        let mut m = GF0;
        m[0] = t[0] - 0xffed;
        for i in 1..15 {
            m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
            m[i - 1] &= 0xffff;
        }
        m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
        let b = (m[15] >> 16) & 1;
        m[14] &= 0xffff;
        sel(&mut t, &mut m, 1 - b);
    }
    let mut o = [0u8; 32];
    for i in 0..16 {
        o[2 * i] = (t[i] & 0xff) as u8;
        o[2 * i + 1] = (t[i] >> 8) as u8;
    }
    o
}

fn neq(a: &Gf, b: &Gf) -> bool {
    !crate::crypto::constant_time_eq(&pack25519(a), &pack25519(b))
}

fn par(a: &Gf) -> u8 {
    pack25519(a)[0] & 1
}

fn unpack25519(n: &[u8; 32]) -> Gf {
    let mut o = GF0;
    for i in 0..16 {
        o[i] = n[2 * i] as i64 + ((n[2 * i + 1] as i64) << 8);
    }
    o[15] &= 0x7fff;
    o
}

fn add_f(a: &Gf, b: &Gf) -> Gf {
    let mut o = GF0;
    for i in 0..16 {
        o[i] = a[i] + b[i];
    }
    o
}

fn sub_f(a: &Gf, b: &Gf) -> Gf {
    let mut o = GF0;
    for i in 0..16 {
        o[i] = a[i] - b[i];
    }
    o
}

fn mul_f(a: &Gf, b: &Gf) -> Gf {
    let mut t = [0i64; 31];
    for i in 0..16 {
        for j in 0..16 {
            t[i + j] += a[i] * b[j];
        }
    }
    for i in 0..15 {
        t[i] += 38 * t[i + 16];
    }
    let mut o = GF0;
    o.copy_from_slice(&t[..16]);
    car(&mut o);
    car(&mut o);
    o
}

fn sq(a: &Gf) -> Gf {
    mul_f(a, a)
}

fn inv(i: &Gf) -> Gf {
    let mut c = *i;
    for a in (0..=253).rev() {
        c = sq(&c);
        if a != 2 && a != 4 {
            c = mul_f(&c, i);
        }
    }
    c
}

fn pow2523(i: &Gf) -> Gf {
    let mut c = *i;
    for a in (0..=250).rev() {
        c = sq(&c);
        if a != 1 {
            c = mul_f(&c, i);
        }
    }
    c
}

// ---------------------------------------------------------------- group operations (extended coordinates)

type Point = [Gf; 4];

fn point_add(p: &mut Point, q: &Point) {
    let a = mul_f(&sub_f(&p[1], &p[0]), &sub_f(&q[1], &q[0]));
    let b = mul_f(&add_f(&p[0], &p[1]), &add_f(&q[0], &q[1]));
    let c = mul_f(&mul_f(&p[3], &q[3]), &D2);
    let d0 = mul_f(&p[2], &q[2]);
    let d = add_f(&d0, &d0);
    let e = sub_f(&b, &a);
    let f = sub_f(&d, &c);
    let g = add_f(&d, &c);
    let h = add_f(&b, &a);
    p[0] = mul_f(&e, &f);
    p[1] = mul_f(&h, &g);
    p[2] = mul_f(&g, &f);
    p[3] = mul_f(&e, &h);
}

fn cswap(p: &mut Point, q: &mut Point, b: u8) {
    for i in 0..4 {
        sel(&mut p[i], &mut q[i], b as i64);
    }
}

fn pack_point(p: &Point) -> [u8; 32] {
    let zi = inv(&p[2]);
    let tx = mul_f(&p[0], &zi);
    let ty = mul_f(&p[1], &zi);
    let mut r = pack25519(&ty);
    r[31] ^= par(&tx) << 7;
    r
}

fn scalarmult(q: &Point, s: &[u8; 32]) -> Point {
    let mut p: Point = [GF0, GF1, GF1, GF0];
    let mut q = *q;
    for i in (0..256).rev() {
        let b = (s[i / 8] >> (i & 7)) & 1;
        cswap(&mut p, &mut q, b);
        let pc = p;
        point_add(&mut q, &pc);
        let pc = p;
        point_add(&mut p, &pc);
        cswap(&mut p, &mut q, b);
    }
    p
}

fn scalarbase(s: &[u8; 32]) -> Point {
    let q: Point = [BX, BY, GF1, mul_f(&BX, &BY)];
    scalarmult(&q, s)
}

/// Decode a point and negate it (needed by verification). `None` if not on the curve.
fn unpack_neg(p: &[u8; 32]) -> Option<Point> {
    let mut r: Point = [GF0, GF0, GF1, GF0];
    r[1] = unpack25519(p);
    let num0 = sq(&r[1]);
    let den0 = mul_f(&num0, &D);
    let num = sub_f(&num0, &r[2]);
    let den = add_f(&r[2], &den0);
    let den2 = sq(&den);
    let den4 = sq(&den2);
    let den6 = mul_f(&den4, &den2);
    let mut t = mul_f(&mul_f(&den6, &num), &den);
    t = pow2523(&t);
    t = mul_f(&mul_f(&mul_f(&t, &num), &den), &den);
    r[0] = mul_f(&t, &den);
    let chk = mul_f(&sq(&r[0]), &den);
    if neq(&chk, &num) {
        r[0] = mul_f(&r[0], &SQRT_M1);
    }
    let chk = mul_f(&sq(&r[0]), &den);
    if neq(&chk, &num) {
        return None;
    }
    if par(&r[0]) == (p[31] >> 7) {
        r[0] = sub_f(&GF0, &r[0]);
    }
    r[3] = mul_f(&r[0], &r[1]);
    Some(r)
}

// ---------------------------------------------------------------- scalars mod L

const L: [i64; 32] = [
    0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x10,
];

fn mod_l(x: &mut [i64; 64]) -> [u8; 32] {
    for i in (32..64).rev() {
        let mut carry = 0i64;
        let mut j = i - 32;
        while j < i - 12 {
            x[j] += carry - 16 * x[i] * L[j - (i - 32)];
            carry = (x[j] + 128) >> 8;
            x[j] -= carry << 8;
            j += 1;
        }
        x[j] += carry;
        x[i] = 0;
    }
    let mut carry = 0i64;
    for j in 0..32 {
        x[j] += carry - (x[31] >> 4) * L[j];
        carry = x[j] >> 8;
        x[j] &= 255;
    }
    for j in 0..32 {
        x[j] -= carry * L[j];
    }
    let mut r = [0u8; 32];
    for i in 0..32 {
        x[i + 1] += x[i] >> 8;
        r[i] = (x[i] & 255) as u8;
    }
    r
}

fn reduce(h: &[u8; 64]) -> [u8; 32] {
    let mut x = [0i64; 64];
    for i in 0..64 {
        x[i] = h[i] as i64;
    }
    mod_l(&mut x)
}

/// `s < L` (canonical scalar) — rejects malleable signatures.
fn scalar_is_canonical(s: &[u8; 32]) -> bool {
    for i in (0..32).rev() {
        let l = L[i] as u8;
        if s[i] < l {
            return true;
        }
        if s[i] > l {
            return false;
        }
    }
    false // equal to L
}

// ---------------------------------------------------------------- public API

/// Generate a fresh 32-byte secret seed.
///
/// `std` has no CSPRNG API, so entropy is gathered from:
/// * the OS randomness behind `std::collections::hash_map::RandomState`;
/// * `/dev/urandom` where it exists;
/// * high-resolution time, the process id and stack addresses.
///
/// Everything is hashed with SHA-512. The result carries at least the 128 bits of OS entropy that
/// seed `RandomState`, which matches Ed25519's 128-bit security level.
pub fn generate_seed() -> [u8; 32] {
    use std::hash::{BuildHasher, Hasher};
    let mut h = Sha512::new();
    for i in 0..16u64 {
        let mut x = std::collections::hash_map::RandomState::new().build_hasher();
        x.write_u64(i);
        h.update(&x.finish().to_le_bytes());
    }
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        let mut b = [0u8; 64];
        if f.read_exact(&mut b).is_ok() {
            h.update(&b);
        }
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    h.update(&now.to_le_bytes());
    h.update(&std::process::id().to_le_bytes());
    let marker = 0u8;
    h.update(&(&marker as *const u8 as usize).to_le_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&h.finalize()[..32]);
    out
}

fn expand_seed(seed: &[u8; 32]) -> [u8; 64] {
    let mut d = sha512(seed);
    d[0] &= 248;
    d[31] &= 127;
    d[31] |= 64;
    d
}

/// Derive the 32-byte public key from a 32-byte secret seed.
pub fn public_key(seed: &[u8; 32]) -> [u8; 32] {
    let d = expand_seed(seed);
    pack_point(&scalarbase(d[..32].try_into().expect("32")))
}

/// Sign `msg` with the secret seed; returns the 64-byte signature `R || S`.
pub fn sign(seed: &[u8; 32], msg: &[u8]) -> [u8; 64] {
    let d = expand_seed(seed);
    let pk = pack_point(&scalarbase(d[..32].try_into().expect("32")));
    let r = reduce(&sha512_parts(&[&d[32..], msg]));
    let big_r = pack_point(&scalarbase(&r));
    let h = reduce(&sha512_parts(&[&big_r, &pk, msg]));
    let mut x = [0i64; 64];
    for i in 0..32 {
        x[i] = r[i] as i64;
    }
    for i in 0..32 {
        for j in 0..32 {
            x[i + j] += h[i] as i64 * d[j] as i64;
        }
    }
    let s = mod_l(&mut x);
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&big_r);
    sig[32..].copy_from_slice(&s);
    sig
}

/// Verify a signature. Returns `Ok(())` only for a valid, canonical signature.
pub fn verify(public_key: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> Result<()> {
    let fail = || DsmlError::security("Ed25519 signature verification failed");
    let s: [u8; 32] = sig[32..].try_into().expect("32");
    if !scalar_is_canonical(&s) {
        return Err(fail());
    }
    let q = unpack_neg(public_key)
        .ok_or_else(|| DsmlError::security("Ed25519 public key is not a valid curve point"))?;
    let h = reduce(&sha512_parts(&[&sig[..32], public_key, msg]));
    let mut p = scalarmult(&q, &h);
    let sb = scalarbase(&s);
    point_add(&mut p, &sb);
    let t = pack_point(&p);
    if crate::crypto::constant_time_eq(&t, &sig[..32]) {
        Ok(())
    } else {
        Err(fail())
    }
}

// ---------------------------------------------------------------- X25519 (RFC 7748)

/// X25519 Diffie–Hellman: multiply the Montgomery u-coordinate `point` by the clamped `scalar`.
/// Constant-time Montgomery ladder over the same field arithmetic as Ed25519.
pub fn x25519(scalar: &[u8; 32], point: &[u8; 32]) -> [u8; 32] {
    let mut z = *scalar;
    z[31] = (z[31] & 127) | 64;
    z[0] &= 248;
    let x = unpack25519(point);
    let mut a = GF1;
    let mut b = x;
    let mut c = GF0;
    let mut d = GF1;
    let k121665: Gf = [0xdb41, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for i in (0..=254).rev() {
        let r = ((z[i >> 3] >> (i & 7)) & 1) as i64;
        sel(&mut a, &mut b, r);
        sel(&mut c, &mut d, r);
        let mut e = add_f(&a, &c);
        a = sub_f(&a, &c);
        c = add_f(&b, &d);
        b = sub_f(&b, &d);
        d = sq(&e);
        let f = sq(&a);
        a = mul_f(&c, &a);
        c = mul_f(&b, &e);
        e = add_f(&a, &c);
        a = sub_f(&a, &c);
        b = sq(&a);
        c = sub_f(&d, &f);
        a = mul_f(&c, &k121665);
        a = add_f(&a, &d);
        c = mul_f(&c, &a);
        a = mul_f(&d, &f);
        d = mul_f(&b, &x);
        b = sq(&e);
        sel(&mut a, &mut b, r);
        sel(&mut c, &mut d, r);
    }
    pack25519(&mul_f(&a, &inv(&c)))
}

/// X25519 public key for a 32-byte secret (`x25519(secret, 9)`).
pub fn x25519_public(secret: &[u8; 32]) -> [u8; 32] {
    let mut nine = [0u8; 32];
    nine[0] = 9;
    x25519(secret, &nine)
}

/// Shared secret, rejecting the all-zero output that low-order peer points produce.
pub fn x25519_shared(secret: &[u8; 32], peer_public: &[u8; 32]) -> Result<[u8; 32]> {
    let s = x25519(secret, peer_public);
    if s.iter().all(|&b| b == 0) {
        return Err(DsmlError::security("X25519 peer key has low order"));
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::{from_hex, to_hex};

    fn h32(s: &str) -> [u8; 32] {
        from_hex(s).unwrap().try_into().unwrap()
    }

    #[test]
    fn sha512_vectors() {
        assert_eq!(
            to_hex(&sha512(b"abc")),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );
        assert_eq!(
            to_hex(&sha512(b"")),
            "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
        );
        // multi-block, streamed in odd chunks
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();
        let mut s = Sha512::new();
        for c in data.chunks(37) {
            s.update(c);
        }
        assert_eq!(s.finalize(), sha512(&data));
    }

    #[test]
    fn rfc7748_x25519_vectors() {
        assert_eq!(
            to_hex(&x25519(
                &h32("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4"),
                &h32("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c")
            )),
            "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552"
        );
        let a = h32("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a");
        let b = h32("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb");
        let (pa, pb) = (x25519_public(&a), x25519_public(&b));
        assert_eq!(
            to_hex(&pa),
            "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a"
        );
        assert_eq!(
            to_hex(&pb),
            "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f"
        );
        let k = "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742";
        assert_eq!(to_hex(&x25519_shared(&a, &pb).unwrap()), k);
        assert_eq!(to_hex(&x25519_shared(&b, &pa).unwrap()), k);
        assert!(x25519_shared(&a, &[0u8; 32]).is_err());
    }

    #[test]
    fn rfc8032_vectors() {
        let cases = [
            (
                "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
                "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
                "",
                "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
            ),
            (
                "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
                "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
                "72",
                "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
            ),
        ];
        for (sk, pk, msg, sig) in cases {
            let seed = h32(sk);
            let msg = from_hex(msg).unwrap();
            assert_eq!(to_hex(&public_key(&seed)), pk);
            let s = sign(&seed, &msg);
            assert_eq!(to_hex(&s), sig);
            assert!(verify(&h32(pk), &msg, &s).is_ok());
        }
    }

    #[test]
    fn rejects_tampering_and_malleability() {
        let seed = [42u8; 32];
        let pk = public_key(&seed);
        let sig = sign(&seed, b"model bytes");
        assert!(verify(&pk, b"model bytes", &sig).is_ok());
        assert!(verify(&pk, b"model bytez", &sig).is_err());
        let mut bad = sig;
        bad[5] ^= 1;
        assert!(verify(&pk, b"model bytes", &bad).is_err());
        // S + L is a classic malleability attack; must be rejected as non-canonical
        let mut mall = sig;
        let mut carry = 0u16;
        for i in 0..32 {
            let v = mall[32 + i] as u16 + L[i] as u16 + carry;
            mall[32 + i] = v as u8;
            carry = v >> 8;
        }
        assert!(verify(&pk, b"model bytes", &mall).is_err());
        assert_ne!(generate_seed(), generate_seed());
        let other = public_key(&[7u8; 32]);
        assert!(verify(&other, b"model bytes", &sig).is_err());
    }
}
