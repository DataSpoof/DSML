//! SHAKE128 and SHAKE256 extendable-output functions (FIPS 202).

const RC: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808a,
    0x8000000080008000,
    0x000000000000808b,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008a,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000a,
    0x000000008000808b,
    0x800000000000008b,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800a,
    0x800000008000000a,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];
const ROT: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];
const LANE: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

fn keccak_f(a: &mut [u64; 25]) {
    for rc in RC {
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                a[x + 5 * y] ^= d;
            }
        }
        let mut t = a[1];
        for (&lane, &rot) in LANE.iter().zip(&ROT) {
            t = std::mem::replace(&mut a[lane], t.rotate_left(rot));
        }
        for row in a.chunks_mut(5) {
            let r = [row[0], row[1], row[2], row[3], row[4]];
            for x in 0..5 {
                row[x] = r[x] ^ (!r[(x + 1) % 5] & r[(x + 2) % 5]);
            }
        }
        a[0] ^= rc;
    }
}

/// An absorbed SHAKE state that yields any number of output bytes.
pub struct Shake {
    a: [u64; 25],
    rate: usize,
    pos: usize,
}

impl Shake {
    fn absorb(rate: usize, parts: &[&[u8]]) -> Self {
        let mut s = Shake {
            a: [0; 25],
            rate,
            pos: 0,
        };
        for &b in parts.iter().copied().flatten() {
            s.a[s.pos / 8] ^= u64::from(b) << (8 * (s.pos % 8));
            s.pos += 1;
            if s.pos == rate {
                keccak_f(&mut s.a);
                s.pos = 0;
            }
        }
        s.a[s.pos / 8] ^= 0x1f << (8 * (s.pos % 8));
        s.a[(rate - 1) / 8] ^= 0x80 << (8 * ((rate - 1) % 8));
        keccak_f(&mut s.a);
        s.pos = 0;
        s
    }
    /// SHAKE128 over the concatenation of `parts`.
    pub fn shake128(parts: &[&[u8]]) -> Self {
        Self::absorb(168, parts)
    }
    /// SHAKE256 over the concatenation of `parts`.
    pub fn shake256(parts: &[&[u8]]) -> Self {
        Self::absorb(136, parts)
    }
    pub fn read(&mut self, out: &mut [u8]) {
        for o in out {
            if self.pos == self.rate {
                keccak_f(&mut self.a);
                self.pos = 0;
            }
            *o = (self.a[self.pos / 8] >> (8 * (self.pos % 8))) as u8;
            self.pos += 1;
        }
    }
    pub fn bytes<const N: usize>(&mut self) -> [u8; N] {
        let mut b = [0u8; N];
        self.read(&mut b);
        b
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::to_hex;
    #[test]
    fn fips202_vectors() {
        assert_eq!(
            to_hex(&Shake::shake128(&[]).bytes::<32>()),
            "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26"
        );
        assert_eq!(
            to_hex(&Shake::shake256(&[]).bytes::<32>()),
            "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f"
        );
        // several blocks in and out, in uneven pieces
        let msg = vec![0xa3u8; 1000];
        let mut s = Shake::shake256(&[&msg[..137], &msg[137..]]);
        let mut a = vec![0u8; 500];
        s.read(&mut a[..13]);
        s.read(&mut a[13..]);
        let mut b = vec![0u8; 500];
        Shake::shake256(&[&msg]).read(&mut b);
        assert_eq!(a, b);
        assert_eq!(to_hex(&a[484..]), "f2fbcf870d1e95283d49c377177568bb");
    }
}
