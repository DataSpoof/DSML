//! Brotli decoder (RFC 7932), std-only. There is no Brotli encoder.
//!
//! The 122 784-byte static dictionary from RFC 7932 Appendix A is embedded
//! (`brotli_dictionary.bin`, MIT-licensed, © Google). Its SHA-256 is checked in the tests
//! against the value the RFC publishes.

use super::{corrupt, too_big};
use crate::Result;

static DICT: &[u8; 122_784] = include_bytes!("../brotli_dictionary.bin");
const NDBITS: [u32; 25] = [
    0, 0, 0, 0, 10, 10, 11, 11, 10, 10, 10, 10, 10, 9, 9, 8, 7, 7, 8, 7, 7, 6, 6, 5, 5,
];

fn dict_offset(len: usize) -> usize {
    (4..len).map(|l| l << NDBITS[l]).sum()
}

struct Bits<'a> {
    d: &'a [u8],
    pos: usize,
}
impl Bits<'_> {
    fn bit(&mut self) -> Result<u32> {
        let b = *self
            .d
            .get(self.pos / 8)
            .ok_or_else(|| corrupt("truncated Brotli stream"))?;
        let v = (b >> (self.pos % 8)) & 1;
        self.pos += 1;
        Ok(v as u32)
    }
    fn read(&mut self, n: u32) -> Result<u32> {
        let mut v = 0;
        for k in 0..n {
            v |= self.bit()? << k;
        }
        Ok(v)
    }
    fn peek4(&self) -> u32 {
        let mut v = 0;
        for k in 0..4 {
            let p = self.pos + k;
            let b = self.d.get(p / 8).copied().unwrap_or(0);
            v |= (((b >> (p % 8)) & 1) as u32) << k;
        }
        v
    }
    fn align(&mut self) -> Result<()> {
        while self.pos % 8 != 0 {
            if self.bit()? != 0 {
                return Err(corrupt("non-zero Brotli padding bits"));
            }
        }
        Ok(())
    }
}

/// Canonical prefix code, decoded bit by bit (codes are packed MSB first).
struct Prefix {
    counts: [u16; 16],
    symbols: Vec<u16>,
    single: Option<u16>,
}

impl Prefix {
    fn from_lengths(lens: &[u8]) -> Result<Prefix> {
        let mut counts = [0u16; 16];
        for &l in lens {
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        let nonzero: Vec<usize> = (0..lens.len()).filter(|&s| lens[s] > 0).collect();
        if nonzero.len() == 1 {
            return Ok(Prefix {
                counts,
                symbols: vec![],
                single: Some(nonzero[0] as u16),
            });
        }
        let mut symbols = vec![];
        for l in 1..16u8 {
            for (s, &x) in lens.iter().enumerate() {
                if x == l {
                    symbols.push(s as u16);
                }
            }
        }
        Ok(Prefix {
            counts,
            symbols,
            single: None,
        })
    }
    fn decode(&self, br: &mut Bits) -> Result<u16> {
        if let Some(s) = self.single {
            return Ok(s);
        }
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= br.bit()? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + code - first) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(corrupt("invalid Brotli prefix code"))
    }

    fn read(br: &mut Bits, alphabet: usize) -> Result<Prefix> {
        let hskip = br.read(2)?;
        if hskip == 1 {
            let bits = usize::BITS - (alphabet - 1).leading_zeros();
            let nsym = br.read(2)? as usize + 1;
            let mut syms = vec![];
            for _ in 0..nsym {
                let s = br.read(bits)? as usize;
                if s >= alphabet || syms.contains(&s) {
                    return Err(corrupt("invalid simple Brotli prefix code"));
                }
                syms.push(s);
            }
            let lens: &[u8] = match nsym {
                1 => &[0],
                2 => &[1, 1],
                3 => &[1, 2, 2],
                _ => {
                    if br.bit()? == 1 {
                        &[1, 2, 3, 3]
                    } else {
                        &[2, 2, 2, 2]
                    }
                }
            };
            if nsym == 1 {
                return Ok(Prefix {
                    counts: [0; 16],
                    symbols: vec![],
                    single: Some(syms[0] as u16),
                });
            }
            let mut l = vec![0u8; alphabet];
            for (s, &len) in syms.iter().zip(lens) {
                l[*s] = len;
            }
            return Prefix::from_lengths(&l);
        }
        const ORDER: [usize; 18] = [1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        const PL: [u8; 16] = [2, 2, 2, 3, 2, 2, 2, 4, 2, 2, 2, 3, 2, 2, 2, 4];
        const PV: [u8; 16] = [0, 4, 3, 2, 0, 4, 3, 1, 0, 4, 3, 2, 0, 4, 3, 5];
        let mut cl = [0u8; 18];
        let mut space = 32i32;
        let mut num = 0;
        for &o in &ORDER[hskip as usize..] {
            let p = br.peek4() as usize;
            br.pos += PL[p] as usize;
            let v = PV[p];
            cl[o] = v;
            if v != 0 {
                space -= 32 >> v;
                num += 1;
                if space <= 0 {
                    break;
                }
            }
        }
        if !(num == 1 || space == 0) {
            return Err(corrupt("invalid Brotli code length code"));
        }
        let clc = Prefix::from_lengths(&cl)?;
        let mut lens = vec![0u8; alphabet];
        let (mut sym, mut prev, mut repeat, mut repeat_len) = (0usize, 8u8, 0usize, 0u8);
        let mut space = 32768i32;
        while sym < alphabet && space > 0 {
            let c = clc.decode(br)? as u8;
            if c < 16 {
                repeat = 0;
                lens[sym] = c;
                sym += 1;
                if c != 0 {
                    prev = c;
                    space -= 32768 >> c;
                }
            } else {
                let (extra, new_len) = if c == 16 { (2, prev) } else { (3, 0) };
                if repeat_len != new_len {
                    repeat = 0;
                    repeat_len = new_len;
                }
                let old = repeat;
                if repeat > 0 {
                    repeat = (repeat - 2) << extra;
                }
                repeat += br.read(extra)? as usize + 3;
                let delta = repeat - old;
                if sym + delta > alphabet {
                    return Err(corrupt("Brotli code length repeat past the alphabet"));
                }
                for l in &mut lens[sym..sym + delta] {
                    *l = repeat_len;
                }
                sym += delta;
                if repeat_len != 0 {
                    space -= (delta as i32) * (32768 >> repeat_len);
                }
            }
        }
        if space != 0 {
            return Err(corrupt("Brotli code lengths do not form a complete code"));
        }
        Prefix::from_lengths(&lens)
    }
}

fn var_u8(br: &mut Bits) -> Result<usize> {
    if br.bit()? == 0 {
        return Ok(1);
    }
    let n = br.read(3)?;
    Ok(if n == 0 {
        2
    } else {
        (1usize << n) + br.read(n)? as usize + 1
    })
}

const BLOCK_LEN: [(u32, u32); 26] = [
    (1, 2),
    (5, 2),
    (9, 2),
    (13, 2),
    (17, 3),
    (25, 3),
    (33, 3),
    (41, 3),
    (49, 4),
    (65, 4),
    (81, 4),
    (97, 4),
    (113, 5),
    (145, 5),
    (177, 5),
    (209, 5),
    (241, 6),
    (305, 6),
    (369, 7),
    (497, 8),
    (753, 9),
    (1265, 10),
    (2289, 11),
    (4337, 12),
    (8433, 13),
    (16625, 24),
];
const INSERT: [(u32, u32); 24] = [
    (0, 0),
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 1),
    (8, 1),
    (10, 2),
    (14, 2),
    (18, 3),
    (26, 3),
    (34, 4),
    (50, 4),
    (66, 5),
    (98, 5),
    (130, 6),
    (194, 7),
    (322, 8),
    (578, 9),
    (1090, 10),
    (2114, 12),
    (6210, 14),
    (22594, 24),
];
const COPY: [(u32, u32); 24] = [
    (2, 0),
    (3, 0),
    (4, 0),
    (5, 0),
    (6, 0),
    (7, 0),
    (8, 0),
    (9, 0),
    (10, 1),
    (12, 1),
    (14, 2),
    (18, 2),
    (22, 3),
    (30, 3),
    (38, 4),
    (54, 4),
    (70, 5),
    (102, 5),
    (134, 6),
    (198, 7),
    (326, 8),
    (582, 9),
    (1094, 10),
    (2118, 24),
];

/// Block-type switching for one category (literal, command or distance).
struct Blocks {
    n: usize,
    types: Option<Prefix>,
    counts: Option<Prefix>,
    left: usize,
    cur: usize,
    prev: usize,
}
impl Blocks {
    fn read(br: &mut Bits) -> Result<Blocks> {
        let n = var_u8(br)?;
        if n < 2 {
            return Ok(Blocks {
                n,
                types: None,
                counts: None,
                left: usize::MAX,
                cur: 0,
                prev: 1,
            });
        }
        let types = Prefix::read(br, n + 2)?;
        let counts = Prefix::read(br, 26)?;
        let left = Self::count(&counts, br)?;
        Ok(Blocks {
            n,
            types: Some(types),
            counts: Some(counts),
            left,
            cur: 0,
            prev: 1,
        })
    }
    fn count(p: &Prefix, br: &mut Bits) -> Result<usize> {
        let (base, bits) = BLOCK_LEN[p.decode(br)? as usize];
        Ok((base + br.read(bits)?) as usize)
    }
    /// Account for one symbol, switching block type first if the current block is used up.
    fn step(&mut self, br: &mut Bits) -> Result<usize> {
        if self.left == 0 {
            let (Some(t), Some(c)) = (&self.types, &self.counts) else {
                return Err(corrupt("Brotli block count exhausted"));
            };
            let s = t.decode(br)? as usize;
            let mut next = match s {
                0 => self.prev,
                1 => self.cur + 1,
                _ => s - 2,
            };
            if next >= self.n {
                next -= self.n;
            }
            self.prev = self.cur;
            self.cur = next;
            self.left = Self::count(c, br)?;
        }
        self.left -= 1;
        Ok(self.cur)
    }
}

fn context_map(br: &mut Bits, size: usize) -> Result<(usize, Vec<u8>)> {
    let ntrees = var_u8(br)?;
    if ntrees < 2 {
        return Ok((ntrees, vec![0; size]));
    }
    let rlemax = if br.bit()? == 1 {
        br.read(4)? as usize + 1
    } else {
        0
    };
    let code = Prefix::read(br, ntrees + rlemax)?;
    let mut map = Vec::with_capacity(size);
    while map.len() < size {
        let s = code.decode(br)? as usize;
        if s == 0 {
            map.push(0);
        } else if s <= rlemax {
            let run = (1usize << s) + br.read(s as u32)? as usize;
            if map.len() + run > size {
                return Err(corrupt("Brotli context map run too long"));
            }
            map.extend(std::iter::repeat(0).take(run));
        } else {
            map.push((s - rlemax) as u8);
        }
    }
    if br.bit()? == 1 {
        let mut mtf: Vec<u8> = (0..=255).collect();
        for v in map.iter_mut() {
            let i = *v as usize;
            let x = mtf[i];
            mtf.remove(i);
            mtf.insert(0, x);
            *v = x;
        }
    }
    if map.iter().any(|&t| t as usize >= ntrees) {
        return Err(corrupt("Brotli context map refers to a missing tree"));
    }
    Ok((ntrees, map))
}

fn lut0(b: u8) -> u8 {
    const T: [u8; 128] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 8, 12, 16, 12, 12, 20, 12, 16, 24, 28, 12, 12, 32, 12, 36, 12, 44, 44, 44, 44, 44,
        44, 44, 44, 44, 44, 32, 32, 24, 40, 28, 12, 12, 48, 52, 52, 52, 48, 52, 52, 52, 48, 52, 52,
        52, 52, 52, 48, 52, 52, 52, 52, 52, 48, 52, 52, 52, 52, 52, 24, 12, 28, 12, 12, 12, 56, 60,
        60, 60, 56, 60, 60, 60, 56, 60, 60, 60, 60, 60, 56, 60, 60, 60, 60, 60, 56, 60, 60, 60, 60,
        60, 24, 12, 28, 12, 0,
    ];
    if b < 128 {
        T[b as usize]
    } else if b < 192 {
        b & 1
    } else {
        2 + (b & 1)
    }
}
fn lut1(b: u8) -> u8 {
    match b {
        0..=31 => 0,
        b'0'..=b'9' => 2,
        b'A'..=b'Z' => 2,
        b'a'..=b'z' => 3,
        b' ' | 127..=223 => 0,
        224..=255 => 2,
        _ => 1,
    }
}
fn lut2(b: u8) -> u8 {
    match b {
        0 => 0,
        1..=15 => 1,
        16..=63 => 2,
        64..=127 => 3,
        128..=191 => 4,
        192..=239 => 5,
        240..=254 => 6,
        255 => 7,
    }
}

fn context(mode: u8, p1: u8, p2: u8) -> usize {
    (match mode {
        0 => p1 & 0x3F,
        1 => p1 >> 2,
        2 => lut0(p1) | lut1(p2),
        _ => (lut2(p1) << 3) | lut2(p2),
    }) as usize
}

#[derive(Clone, Copy)]
enum T {
    Id,
    Up1,
    UpAll,
    OmitFirst(usize),
    OmitLast(usize),
}

const TRANSFORMS: [(&str, T, &str); 121] = {
    use T::*;
    [
        ("", Id, ""),
        ("", Id, " "),
        (" ", Id, " "),
        ("", OmitFirst(1), ""),
        ("", Up1, " "),
        ("", Id, " the "),
        (" ", Id, ""),
        ("s ", Id, " "),
        ("", Id, " of "),
        ("", Up1, ""),
        ("", Id, " and "),
        ("", OmitFirst(2), ""),
        ("", OmitLast(1), ""),
        (", ", Id, " "),
        ("", Id, ", "),
        (" ", Up1, " "),
        ("", Id, " in "),
        ("", Id, " to "),
        ("e ", Id, " "),
        ("", Id, "\""),
        ("", Id, "."),
        ("", Id, "\">"),
        ("", Id, "\n"),
        ("", OmitLast(3), ""),
        ("", Id, "]"),
        ("", Id, " for "),
        ("", OmitFirst(3), ""),
        ("", OmitLast(2), ""),
        ("", Id, " a "),
        ("", Id, " that "),
        (" ", Up1, ""),
        ("", Id, ". "),
        (".", Id, ""),
        (" ", Id, ", "),
        ("", OmitFirst(4), ""),
        ("", Id, " with "),
        ("", Id, "'"),
        ("", Id, " from "),
        ("", Id, " by "),
        ("", OmitFirst(5), ""),
        ("", OmitFirst(6), ""),
        (" the ", Id, ""),
        ("", OmitLast(4), ""),
        ("", Id, ". The "),
        ("", UpAll, ""),
        ("", Id, " on "),
        ("", Id, " as "),
        ("", Id, " is "),
        ("", OmitLast(7), ""),
        ("", OmitLast(1), "ing "),
        ("", Id, "\n\t"),
        ("", Id, ":"),
        (" ", Id, ". "),
        ("", Id, "ed "),
        ("", OmitFirst(9), ""),
        ("", OmitFirst(7), ""),
        ("", OmitLast(6), ""),
        ("", Id, "("),
        ("", Up1, ", "),
        ("", OmitLast(8), ""),
        ("", Id, " at "),
        ("", Id, "ly "),
        (" the ", Id, " of "),
        ("", OmitLast(5), ""),
        ("", OmitLast(9), ""),
        (" ", Up1, ", "),
        ("", Up1, "\""),
        (".", Id, "("),
        ("", UpAll, " "),
        ("", Up1, "\">"),
        ("", Id, "=\""),
        (" ", Id, "."),
        (".com/", Id, ""),
        (" the ", Id, " of the "),
        ("", Up1, "'"),
        ("", Id, ". This "),
        ("", Id, ","),
        (".", Id, " "),
        ("", Up1, "("),
        ("", Up1, "."),
        ("", Id, " not "),
        (" ", Id, "=\""),
        ("", Id, "er "),
        (" ", UpAll, " "),
        ("", Id, "al "),
        (" ", UpAll, ""),
        ("", Id, "='"),
        ("", UpAll, "\""),
        ("", Up1, ". "),
        (" ", Id, "("),
        ("", Id, "ful "),
        (" ", Up1, ". "),
        ("", Id, "ive "),
        ("", Id, "less "),
        ("", UpAll, "'"),
        ("", Id, "est "),
        (" ", Up1, "."),
        ("", UpAll, "\">"),
        (" ", Id, "='"),
        ("", Up1, ","),
        ("", Id, "ize "),
        ("", UpAll, "."),
        ("\u{a0}", Id, ""),
        (" ", Id, ","),
        ("", Up1, "=\""),
        ("", UpAll, "=\""),
        ("", Id, "ous "),
        ("", UpAll, ", "),
        ("", Up1, "='"),
        (" ", Up1, ","),
        (" ", UpAll, "=\""),
        (" ", UpAll, ", "),
        ("", UpAll, ","),
        ("", UpAll, "("),
        ("", UpAll, ". "),
        (" ", UpAll, "."),
        ("", UpAll, "='"),
        (" ", UpAll, ". "),
        (" ", Up1, "=\""),
        (" ", UpAll, "='"),
        (" ", Up1, "='"),
    ]
};

fn upper(w: &mut [u8], i: usize) -> usize {
    let c = w[i];
    if c < 0xC0 {
        if c.is_ascii_lowercase() {
            w[i] ^= 32;
        }
        1
    } else if c < 0xE0 {
        if i + 1 < w.len() {
            w[i + 1] ^= 32;
        }
        2
    } else {
        if i + 2 < w.len() {
            w[i + 2] ^= 5;
        }
        3
    }
}

fn transform(word: &[u8], id: usize) -> Vec<u8> {
    let (pre, t, suf) = TRANSFORMS[id];
    let mut w: Vec<u8> = match t {
        T::OmitFirst(k) => word.get(k..).unwrap_or(&[]).to_vec(),
        T::OmitLast(k) => word[..word.len().saturating_sub(k)].to_vec(),
        _ => word.to_vec(),
    };
    match t {
        T::Up1 if !w.is_empty() => {
            upper(&mut w, 0);
        }
        T::UpAll => {
            let mut i = 0;
            while i < w.len() {
                i += upper(&mut w, i);
            }
        }
        _ => {}
    }
    let mut out = pre.as_bytes().to_vec();
    out.extend(w);
    out.extend_from_slice(suf.as_bytes());
    out
}

/// Decompress a Brotli stream into at most `limit` bytes.
pub fn brotli_decompress(src: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut br = Bits { d: src, pos: 0 };
    let wbits = if br.bit()? == 0 {
        16
    } else {
        let n = br.read(3)?;
        if n != 0 {
            17 + n
        } else {
            let m = br.read(3)?;
            if m == 1 {
                return Err(corrupt("large-window Brotli is not supported"));
            }
            if m == 0 {
                17
            } else {
                8 + m
            }
        }
    };
    let max_back = (1usize << wbits) - 16;
    let mut out: Vec<u8> = vec![];
    let mut dist_rb = [16usize, 15, 11, 4]; // [4th, 3rd, 2nd, last]
    loop {
        let last = br.bit()? == 1;
        if last && br.bit()? == 1 {
            break;
        }
        let nibbles = match br.read(2)? {
            3 => 0,
            n => n + 4,
        };
        if nibbles == 0 {
            if br.bit()? != 0 {
                return Err(corrupt("reserved Brotli bit set"));
            }
            let nb = br.read(2)?;
            let skip = if nb == 0 {
                0
            } else {
                br.read(8 * nb)? as usize + 1
            };
            br.align()?;
            br.pos += 8 * skip;
            if br.pos > src.len() * 8 {
                return Err(corrupt("truncated Brotli metadata"));
            }
            if last {
                break;
            }
            continue;
        }
        let mut mlen = br.read(4 * nibbles)? as usize + 1;
        if out.len() + mlen > limit {
            return Err(too_big(limit));
        }
        if !last && br.bit()? == 1 {
            br.align()?;
            let s = br.pos / 8;
            let b = src
                .get(s..s + mlen)
                .ok_or_else(|| corrupt("truncated uncompressed Brotli block"))?;
            out.extend_from_slice(b);
            br.pos += 8 * mlen;
            continue;
        }
        let mut bl = Blocks::read(&mut br)?;
        let mut bi = Blocks::read(&mut br)?;
        let mut bd = Blocks::read(&mut br)?;
        let npostfix = br.read(2)?;
        let ndirect = (br.read(4)? << npostfix) as usize;
        let modes: Vec<u8> = (0..bl.n)
            .map(|_| br.read(2).map(|m| m as u8))
            .collect::<Result<_>>()?;
        let (ntl, cmapl) = context_map(&mut br, 64 * bl.n)?;
        let (ntd, cmapd) = context_map(&mut br, 4 * bd.n)?;
        let lit: Vec<Prefix> = (0..ntl)
            .map(|_| Prefix::read(&mut br, 256))
            .collect::<Result<_>>()?;
        let cmd: Vec<Prefix> = (0..bi.n)
            .map(|_| Prefix::read(&mut br, 704))
            .collect::<Result<_>>()?;
        let dist_alpha = 16 + ndirect + (48 << npostfix);
        let dist: Vec<Prefix> = (0..ntd)
            .map(|_| Prefix::read(&mut br, dist_alpha))
            .collect::<Result<_>>()?;
        while mlen > 0 {
            let it = bi.step(&mut br)?;
            let sym = cmd[it].decode(&mut br)? as usize;
            let cell = sym >> 6;
            const IOFF: [usize; 11] = [0, 0, 0, 0, 8, 8, 0, 16, 8, 16, 16];
            const COFF: [usize; 11] = [0, 8, 0, 8, 0, 8, 16, 0, 16, 8, 16];
            let ic = IOFF[cell] + ((sym >> 3) & 7);
            let cc = COFF[cell] + (sym & 7);
            let implicit_zero = sym < 128;
            let (ib, ibits) = INSERT[ic];
            let ilen = (ib + br.read(ibits)?) as usize;
            let (cb, cbits) = COPY[cc];
            let clen = (cb + br.read(cbits)?) as usize;
            if ilen > mlen {
                return Err(corrupt("Brotli insert past the meta-block"));
            }
            for _ in 0..ilen {
                let t = bl.step(&mut br)?;
                let n = out.len();
                let p1 = if n > 0 { out[n - 1] } else { 0 };
                let p2 = if n > 1 { out[n - 2] } else { 0 };
                let tree = cmapl[64 * t + context(modes[t], p1, p2)] as usize;
                out.push(lit[tree].decode(&mut br)? as u8);
            }
            mlen -= ilen;
            if mlen == 0 {
                break;
            }
            let dcode = if implicit_zero {
                0
            } else {
                let t = bd.step(&mut br)?;
                let ctx = if clen > 4 { 3 } else { clen - 2 };
                dist[cmapd[4 * t + ctx] as usize].decode(&mut br)? as usize
            };
            let last_d = dist_rb[3] as i64;
            let second = dist_rb[2] as i64;
            let distance: i64 = match dcode {
                0 => last_d,
                1 => second,
                2 => dist_rb[1] as i64,
                3 => dist_rb[0] as i64,
                4..=9 => {
                    const D: [i64; 6] = [-1, 1, -2, 2, -3, 3];
                    last_d + D[dcode - 4]
                }
                10..=15 => {
                    const D: [i64; 6] = [-1, 1, -2, 2, -3, 3];
                    second + D[dcode - 10]
                }
                c if c < 16 + ndirect => (c - 15) as i64,
                c => {
                    let c = c - ndirect - 16;
                    let nbits = 1 + (c >> (npostfix + 1)) as u32;
                    let hcode = c >> npostfix;
                    let lcode = c & ((1 << npostfix) - 1);
                    let offset = ((2 + (hcode & 1)) << nbits) - 4;
                    let extra = br.read(nbits)? as usize;
                    (((offset + extra) << npostfix) + lcode + ndirect + 1) as i64
                }
            };
            if distance <= 0 {
                return Err(corrupt("non-positive Brotli distance"));
            }
            let distance = distance as usize;
            let max_d = max_back.min(out.len());
            if distance > max_d {
                // static dictionary reference
                if !(4..=24).contains(&clen) {
                    return Err(corrupt("invalid Brotli dictionary word length"));
                }
                let word_id = distance - max_d - 1;
                let nb = NDBITS[clen];
                let idx = word_id & ((1 << nb) - 1);
                let tid = word_id >> nb;
                if tid >= TRANSFORMS.len() {
                    return Err(corrupt("invalid Brotli dictionary transform"));
                }
                let off = dict_offset(clen) + idx * clen;
                let w = transform(&DICT[off..off + clen], tid);
                if w.len() > mlen {
                    return Err(corrupt("Brotli dictionary word past the meta-block"));
                }
                out.extend_from_slice(&w);
                mlen -= w.len();
            } else {
                if dcode != 0 {
                    dist_rb = [dist_rb[1], dist_rb[2], dist_rb[3], distance];
                }
                if clen > mlen {
                    return Err(corrupt("Brotli copy past the meta-block"));
                }
                let start = out.len() - distance;
                for k in 0..clen {
                    let b = out[start + k];
                    out.push(b);
                }
                mlen -= clen;
            }
        }
        if last {
            break;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dictionary_layout() {
        assert_eq!(dict_offset(25), DICT.len());
        assert_eq!(&DICT[..4], b"time");
    }

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    /// Streams produced by the reference `brotli` CLI.
    #[test]
    fn decodes_reference_streams() {
        assert_eq!(brotli_decompress(&hex("3f"), 10).unwrap(), b"");
        assert_eq!(
            brotli_decompress(&hex("8f028068656c6c6f0a03"), 10).unwrap(),
            b"hello\n"
        );
        let q11 = hex(concat!(
            "1f4500e02d0e7893f194d1a580ddb4af15a8cad0349919db9b0639c3d353",
            "616f0de23297171c72e070cb5b5e04c1069c618dcbf23c24f4a03ac133d8",
            "cf479b327b5feb14"
        ));
        assert_eq!(
            brotli_decompress(&q11, 1000).unwrap(),
            b"The quick brown fox jumps over the lazy dog. The world of the people.\n".to_vec()
        );
        assert!(brotli_decompress(&q11, 10).is_err());
        assert!(brotli_decompress(&q11[..q11.len() - 3], 1000).is_err());
    }
}
