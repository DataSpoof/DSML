//! ChaCha20-Poly1305 authenticated encryption (RFC 8439), std-only.
//!
//! * [`chacha20_block`] / [`chacha20_xor`] — the ChaCha20 stream cipher (96-bit nonce, 32-bit counter);
//! * [`poly1305`] — the one-time authenticator;
//! * [`seal`] / [`open`] — the AEAD construction: ciphertext ‖ 16-byte tag, with additional data.
//!
//! [`open`] compares tags in constant time and returns no plaintext when authentication fails.
//! A (key, nonce) pair must never encrypt two different messages; callers derive nonces from
//! message sequence numbers.
//!
//! This implementation is checked against the RFC 8439 test vectors and, in CI, against the
//! `cryptography` Python package. It has not been externally audited.

use crate::crypto::constant_time_eq;
use dsml_core::{DsmlError, Result};

/// Length of a Poly1305 tag.
pub const TAG_LEN: usize = 16;

fn qr(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(7);
}

/// One 64-byte ChaCha20 keystream block.
pub fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let w = |b: &[u8], i: usize| {
        u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
    };
    let mut init = [0u32; 16];
    init[..4].copy_from_slice(&[0x6170_7865, 0x3320_646e, 0x7962_2d32, 0x6b20_6574]);
    for i in 0..8 {
        init[4 + i] = w(key, i);
    }
    init[12] = counter;
    for i in 0..3 {
        init[13 + i] = w(nonce, i);
    }
    let mut s = init;
    for _ in 0..10 {
        qr(&mut s, 0, 4, 8, 12);
        qr(&mut s, 1, 5, 9, 13);
        qr(&mut s, 2, 6, 10, 14);
        qr(&mut s, 3, 7, 11, 15);
        qr(&mut s, 0, 5, 10, 15);
        qr(&mut s, 1, 6, 11, 12);
        qr(&mut s, 2, 7, 8, 13);
        qr(&mut s, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        out[4 * i..4 * i + 4].copy_from_slice(&s[i].wrapping_add(init[i]).to_le_bytes());
    }
    out
}

/// XOR `data` with the keystream starting at block `counter`.
pub fn chacha20_xor(key: &[u8; 32], counter: u32, nonce: &[u8; 12], data: &mut [u8]) {
    for (i, chunk) in data.chunks_mut(64).enumerate() {
        let ks = chacha20_block(key, counter.wrapping_add(i as u32), nonce);
        chunk.iter_mut().zip(ks.iter()).for_each(|(d, k)| *d ^= k);
    }
}

/// Poly1305 tag of `msg` under a one-time 32-byte key (26-bit limb arithmetic).
pub fn poly1305(key: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    let le = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64;
    // clamp r
    let r0 = le(&key[0..]) & 0x3ff_ffff;
    let r1 = (le(&key[3..]) >> 2) & 0x3ff_ff03;
    let r2 = (le(&key[6..]) >> 4) & 0x3ff_c0ff;
    let r3 = (le(&key[9..]) >> 6) & 0x3f0_3fff;
    let r4 = (le(&key[12..]) >> 8) & 0x00f_ffff;
    let (s1, s2, s3, s4) = (r1 * 5, r2 * 5, r3 * 5, r4 * 5);
    let (mut h0, mut h1, mut h2, mut h3, mut h4) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for chunk in msg.chunks(16) {
        let mut b = [0u8; 17];
        b[..chunk.len()].copy_from_slice(chunk);
        b[chunk.len()] = 1;
        h0 += le(&b[0..]) & 0x3ff_ffff;
        h1 += (le(&b[3..]) >> 2) & 0x3ff_ffff;
        h2 += (le(&b[6..]) >> 4) & 0x3ff_ffff;
        h3 += (le(&b[9..]) >> 6) & 0x3ff_ffff;
        h4 += (le(&b[12..]) >> 8) | ((b[16] as u64) << 24);
        let d0 = h0 * r0 + h1 * s4 + h2 * s3 + h3 * s2 + h4 * s1;
        let mut d1 = h0 * r1 + h1 * r0 + h2 * s4 + h3 * s3 + h4 * s2;
        let mut d2 = h0 * r2 + h1 * r1 + h2 * r0 + h3 * s4 + h4 * s3;
        let mut d3 = h0 * r3 + h1 * r2 + h2 * r1 + h3 * r0 + h4 * s4;
        let mut d4 = h0 * r4 + h1 * r3 + h2 * r2 + h3 * r1 + h4 * r0;
        let mut c = d0 >> 26;
        h0 = d0 & 0x3ff_ffff;
        d1 += c;
        c = d1 >> 26;
        h1 = d1 & 0x3ff_ffff;
        d2 += c;
        c = d2 >> 26;
        h2 = d2 & 0x3ff_ffff;
        d3 += c;
        c = d3 >> 26;
        h3 = d3 & 0x3ff_ffff;
        d4 += c;
        c = d4 >> 26;
        h4 = d4 & 0x3ff_ffff;
        h0 += c * 5;
        c = h0 >> 26;
        h0 &= 0x3ff_ffff;
        h1 += c;
    }
    // full carry
    let mut c = h1 >> 26;
    h1 &= 0x3ff_ffff;
    h2 += c;
    c = h2 >> 26;
    h2 &= 0x3ff_ffff;
    h3 += c;
    c = h3 >> 26;
    h3 &= 0x3ff_ffff;
    h4 += c;
    c = h4 >> 26;
    h4 &= 0x3ff_ffff;
    h0 += c * 5;
    c = h0 >> 26;
    h0 &= 0x3ff_ffff;
    h1 += c;
    // g = h + 5 - 2^130; select h if g < 0 (constant time)
    let mut g0 = h0 + 5;
    c = g0 >> 26;
    g0 &= 0x3ff_ffff;
    let mut g1 = h1 + c;
    c = g1 >> 26;
    g1 &= 0x3ff_ffff;
    let mut g2 = h2 + c;
    c = g2 >> 26;
    g2 &= 0x3ff_ffff;
    let mut g3 = h3 + c;
    c = g3 >> 26;
    g3 &= 0x3ff_ffff;
    let g4 = (h4 + c).wrapping_sub(1 << 26);
    let mask = (g4 >> 63).wrapping_sub(1); // all ones when g4 ≥ 0 (use g)
    let sel = |h: u64, g: u64| (h & !mask) | (g & mask);
    let (h0, h1, h2, h3, h4) = (
        sel(h0, g0),
        sel(h1, g1),
        sel(h2, g2),
        sel(h3, g3),
        sel(h4, g4 & 0x3ff_ffff),
    );
    // h mod 2^128, + s
    let f0 = (h0 | (h1 << 26)) & 0xffff_ffff;
    let f1 = ((h1 >> 6) | (h2 << 20)) & 0xffff_ffff;
    let f2 = ((h2 >> 12) | (h3 << 14)) & 0xffff_ffff;
    let f3 = ((h3 >> 18) | (h4 << 8)) & 0xffff_ffff;
    let mut out = [0u8; 16];
    let mut carry = 0u64;
    for (i, f) in [f0, f1, f2, f3].into_iter().enumerate() {
        let v = f + le(&key[16 + 4 * i..]) + carry;
        out[4 * i..4 * i + 4].copy_from_slice(&(v as u32).to_le_bytes());
        carry = v >> 32;
    }
    out
}

fn mac_data(otk: &[u8; 32], aad: &[u8], ct: &[u8]) -> [u8; 16] {
    let pad = |n: usize| (16 - n % 16) % 16;
    let mut m = Vec::with_capacity(aad.len() + ct.len() + 48);
    m.extend_from_slice(aad);
    m.extend(std::iter::repeat(0u8).take(pad(aad.len())));
    m.extend_from_slice(ct);
    m.extend(std::iter::repeat(0u8).take(pad(ct.len())));
    m.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    m.extend_from_slice(&(ct.len() as u64).to_le_bytes());
    poly1305(otk, &m)
}
fn one_time_key(key: &[u8; 32], nonce: &[u8; 12]) -> [u8; 32] {
    let b = chacha20_block(key, 0, nonce);
    let mut k = [0u8; 32];
    k.copy_from_slice(&b[..32]);
    k
}

/// Encrypt and authenticate: returns `ciphertext ‖ tag`.
pub fn seal(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], plaintext: &[u8]) -> Vec<u8> {
    let mut out = plaintext.to_vec();
    chacha20_xor(key, 1, nonce, &mut out);
    let tag = mac_data(&one_time_key(key, nonce), aad, &out);
    out.extend_from_slice(&tag);
    out
}

/// Verify and decrypt `ciphertext ‖ tag`.
pub fn open(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], sealed: &[u8]) -> Result<Vec<u8>> {
    if sealed.len() < TAG_LEN {
        return Err(DsmlError::security("sealed message shorter than its tag"));
    }
    let (ct, tag) = sealed.split_at(sealed.len() - TAG_LEN);
    if !constant_time_eq(tag, &mac_data(&one_time_key(key, nonce), aad, ct)) {
        return Err(DsmlError::security("message failed authentication"));
    }
    let mut out = ct.to_vec();
    chacha20_xor(key, 1, nonce, &mut out);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::{from_hex, to_hex};

    fn h<const N: usize>(s: &str) -> [u8; N] {
        from_hex(s).unwrap().try_into().unwrap()
    }

    #[test]
    fn rfc8439_poly1305_vector() {
        let key: [u8; 32] = h("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b");
        assert_eq!(
            to_hex(&poly1305(&key, b"Cryptographic Forum Research Group")),
            "a8061dc1305136c6c22b8baf0c0127a9"
        );
    }

    #[test]
    fn rfc8439_aead_vector() {
        let key: [u8; 32] = h("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f");
        let nonce: [u8; 12] = h("070000004041424344454647");
        let aad = from_hex("50515253c0c1c2c3c4c5c6c7").unwrap();
        let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let sealed = seal(&key, &nonce, &aad, pt);
        assert_eq!(
            to_hex(&sealed[pt.len()..]),
            "1ae10b594f09e26a7e902ecbd0600691"
        );
        assert_eq!(&to_hex(&sealed[..16]), "d31a8d34648e60db7b86afbc53ef7ec2");
        assert_eq!(open(&key, &nonce, &aad, &sealed).unwrap(), pt.to_vec());
        // any flipped bit in ciphertext, tag, AAD or nonce is rejected
        for i in [0, 50, sealed.len() - 1] {
            let mut bad = sealed.clone();
            bad[i] ^= 1;
            assert!(open(&key, &nonce, &aad, &bad).is_err());
        }
        assert!(open(&key, &nonce, b"other", &sealed).is_err());
        assert!(open(&key, &h("070000004041424344454648"), &aad, &sealed).is_err());
        assert!(open(&key, &nonce, &aad, &sealed[..10]).is_err());
    }

    #[test]
    fn rfc8439_chacha20_block_vector() {
        let key: [u8; 32] = h("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f");
        let nonce: [u8; 12] = h("000000090000004a00000000");
        let b = chacha20_block(&key, 1, &nonce);
        assert_eq!(&to_hex(&b[..16]), "10f1e7e4d13b5915500fdd1fa32071c4");
    }

    #[test]
    fn poly1305_edge_cases() {
        // r = 0 leaves only s; all-ones message exercises the final reduction
        let mut key = [0u8; 32];
        key[16..].copy_from_slice(&[0xff; 16]);
        assert_eq!(poly1305(&key, &[0xff; 64]), [0xff; 16]);
        let empty = seal(&[7; 32], &[1; 12], b"", b"");
        assert_eq!(empty.len(), TAG_LEN);
        assert_eq!(
            open(&[7; 32], &[1; 12], b"", &empty).unwrap(),
            Vec::<u8>::new()
        );
    }
}
