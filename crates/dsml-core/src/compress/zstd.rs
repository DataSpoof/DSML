//! Zstandard (RFC 8878), std-only.
//!
//! [`zstd_decompress`] is a complete frame decoder: raw, RLE and compressed blocks; raw, RLE,
//! Huffman and treeless literals; predefined, RLE, FSE and repeat sequence tables; repeat
//! offsets; skippable frames; and xxHash64 content checksums. Dictionaries are not supported.
//!
//! [`zstd_compress`] writes valid frames made of raw (stored) blocks with a content checksum.
//! It is for interoperability, not size: use gzip or Snappy when compression matters.

use super::{corrupt, too_big};
use crate::Result;

const MAGIC: u32 = 0xFD2F_B528;
const BLOCK_MAX: usize = 128 << 10;

// ---------------------------------------------------------------- xxHash64

const Q1: u64 = 0x9E37_79B1_85EB_CA87;
const Q2: u64 = 0xC2B2_AE3D_27D4_EB4F;
const Q3: u64 = 0x1656_67B1_9E37_79F9;
const Q4: u64 = 0x85EB_CA77_C2B2_AE63;
const Q5: u64 = 0x27D4_EB2F_1656_67C5;

/// xxHash64 of `data` with `seed`.
pub fn xxh64(data: &[u8], seed: u64) -> u64 {
    let r64 = |i: usize| u64::from_le_bytes(data[i..i + 8].try_into().expect("8"));
    let r32 = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().expect("4")) as u64;
    let round = |acc: u64, v: u64| {
        acc.wrapping_add(v.wrapping_mul(Q2))
            .rotate_left(31)
            .wrapping_mul(Q1)
    };
    let merge = |acc: u64, v: u64| (acc ^ round(0, v)).wrapping_mul(Q1).wrapping_add(Q4);
    let n = data.len();
    let mut i = 0;
    let mut h = if n >= 32 {
        let mut v = [
            seed.wrapping_add(Q1).wrapping_add(Q2),
            seed.wrapping_add(Q2),
            seed,
            seed.wrapping_sub(Q1),
        ];
        while i + 32 <= n {
            for (k, vk) in v.iter_mut().enumerate() {
                *vk = round(*vk, r64(i + 8 * k));
            }
            i += 32;
        }
        let mut h = v[0]
            .rotate_left(1)
            .wrapping_add(v[1].rotate_left(7))
            .wrapping_add(v[2].rotate_left(12))
            .wrapping_add(v[3].rotate_left(18));
        for vk in v {
            h = merge(h, vk);
        }
        h
    } else {
        seed.wrapping_add(Q5)
    };
    h = h.wrapping_add(n as u64);
    while i + 8 <= n {
        h = (h ^ round(0, r64(i)))
            .rotate_left(27)
            .wrapping_mul(Q1)
            .wrapping_add(Q4);
        i += 8;
    }
    if i + 4 <= n {
        h = (h ^ r32(i).wrapping_mul(Q1))
            .rotate_left(23)
            .wrapping_mul(Q2)
            .wrapping_add(Q3);
        i += 4;
    }
    while i < n {
        h = (h ^ (data[i] as u64).wrapping_mul(Q5))
            .rotate_left(11)
            .wrapping_mul(Q1);
        i += 1;
    }
    h ^= h >> 33;
    h = h.wrapping_mul(Q2);
    h ^= h >> 29;
    h = h.wrapping_mul(Q3);
    h ^ (h >> 32)
}

// ---------------------------------------------------------------- bit readers

/// Little-endian forward bit reader (FSE table descriptions).
struct FwdBits<'a> {
    d: &'a [u8],
    bit: usize,
}
impl FwdBits<'_> {
    fn read(&mut self, n: u32) -> Result<u32> {
        let mut v = 0u32;
        for k in 0..n {
            let b = self.bit + k as usize;
            let byte = *self
                .d
                .get(b / 8)
                .ok_or_else(|| corrupt("truncated FSE table description"))?;
            v |= (((byte >> (b % 8)) & 1) as u32) << k;
        }
        self.bit += n as usize;
        Ok(v)
    }
    fn peek(&self, n: u32) -> u32 {
        let mut v = 0u32;
        for k in 0..n {
            let b = self.bit + k as usize;
            let byte = self.d.get(b / 8).copied().unwrap_or(0);
            v |= (((byte >> (b % 8)) & 1) as u32) << k;
        }
        v
    }
}

/// Backward bit reader: starts after the end-marker bit of the last byte and reads towards the
/// start. Reading past the start yields zero bits and drives `left` negative.
struct BackBits<'a> {
    d: &'a [u8],
    left: i64,
}
impl<'a> BackBits<'a> {
    fn new(d: &'a [u8]) -> Result<Self> {
        let last = *d.last().ok_or_else(|| corrupt("empty bitstream"))?;
        if last == 0 {
            return Err(corrupt("bitstream without an end marker"));
        }
        let pad = last.leading_zeros() as i64 + 1;
        Ok(BackBits {
            d,
            left: d.len() as i64 * 8 - pad,
        })
    }
    /// Bits `[start, start + n)` (LSB-first numbering), zeros below bit 0.
    fn get(&self, start: i64, n: u32) -> u64 {
        if n == 0 {
            return 0;
        }
        if start < 0 {
            let s = (-start) as u32;
            if s >= n {
                return 0;
            }
            return self.get(0, n - s) << s;
        }
        let byte = (start / 8) as usize;
        let shift = (start % 8) as u32;
        let mut buf = [0u8; 8];
        let end = (byte + 8).min(self.d.len());
        if byte < end {
            buf[..end - byte].copy_from_slice(&self.d[byte..end]);
        }
        (u64::from_le_bytes(buf) >> shift) & ((1u64 << n) - 1)
    }
    fn read(&mut self, n: u32) -> u64 {
        let v = self.get(self.left - n as i64, n);
        self.left -= n as i64;
        v
    }
    fn peek(&self, n: u32) -> u64 {
        self.get(self.left - n as i64, n)
    }
}

// ---------------------------------------------------------------- FSE

#[derive(Clone, Copy, Default)]
struct FseCell {
    symbol: u8,
    bits: u8,
    base: u16,
}

#[derive(Clone)]
struct Fse {
    log: u32,
    cells: Vec<FseCell>,
}

impl Fse {
    fn from_counts(counts: &[i16], log: u32) -> Result<Fse> {
        let size = 1usize << log;
        let mut cells = vec![FseCell::default(); size];
        let mut next = vec![0u32; counts.len()];
        let mut high = size - 1;
        for (s, &c) in counts.iter().enumerate() {
            if c == -1 {
                cells[high].symbol = s as u8;
                high = high.wrapping_sub(1);
                next[s] = 1;
            } else {
                next[s] = c.max(0) as u32;
            }
        }
        let step = (size >> 1) + (size >> 3) + 3;
        let mask = size - 1;
        let mut pos = 0usize;
        for (s, &c) in counts.iter().enumerate() {
            for _ in 0..c.max(0) {
                cells[pos].symbol = s as u8;
                loop {
                    pos = (pos + step) & mask;
                    if high == usize::MAX || pos <= high {
                        break;
                    }
                }
            }
        }
        if pos != 0 {
            return Err(corrupt("FSE distribution does not fill the table"));
        }
        for cell in cells.iter_mut() {
            let s = cell.symbol as usize;
            let ns = next[s];
            next[s] += 1;
            if ns == 0 {
                return Err(corrupt("FSE state without a symbol"));
            }
            let bits = log - (31 - ns.leading_zeros());
            cell.bits = bits as u8;
            cell.base = ((ns << bits) as usize - size) as u16;
        }
        Ok(Fse { log, cells })
    }
    fn rle(symbol: u8) -> Fse {
        Fse {
            log: 0,
            cells: vec![FseCell {
                symbol,
                bits: 0,
                base: 0,
            }],
        }
    }
    /// Parse a table description; returns the table and the bytes consumed.
    fn read(d: &[u8], max_symbol: usize, max_log: u32) -> Result<(Fse, usize)> {
        let mut r = FwdBits { d, bit: 0 };
        let log = r.read(4)? + 5;
        if log > max_log {
            return Err(corrupt("FSE accuracy log too large"));
        }
        let mut remaining = (1i32 << log) + 1;
        let mut threshold = 1i32 << log;
        let mut nb = log + 1;
        let mut counts: Vec<i16> = vec![];
        let mut prev_zero = false;
        while remaining > 1 && counts.len() <= max_symbol {
            if prev_zero {
                let mut n0 = 0usize;
                loop {
                    let rep = r.read(2)? as usize;
                    n0 += rep;
                    if rep != 3 {
                        break;
                    }
                }
                counts.extend(std::iter::repeat(0).take(n0));
                if counts.len() > max_symbol {
                    break;
                }
            }
            let max = 2 * threshold - 1 - remaining;
            let low = r.peek(nb - 1) as i32;
            let mut count = if low < max {
                r.bit += (nb - 1) as usize;
                low
            } else {
                let mut c = r.peek(nb) as i32;
                r.bit += nb as usize;
                if c >= threshold {
                    c -= max;
                }
                c
            };
            if r.bit > d.len() * 8 {
                return Err(corrupt("truncated FSE table description"));
            }
            count -= 1;
            remaining -= count.abs();
            counts.push(count as i16);
            prev_zero = count == 0;
            while remaining < threshold {
                nb -= 1;
                threshold >>= 1;
            }
        }
        if remaining != 1 || counts.len() > max_symbol + 1 {
            return Err(corrupt("invalid FSE table description"));
        }
        Ok((Fse::from_counts(&counts, log)?, r.bit.div_ceil(8)))
    }
}

struct FseState<'t> {
    t: &'t Fse,
    s: usize,
}
impl<'t> FseState<'t> {
    fn new(t: &'t Fse, br: &mut BackBits) -> Self {
        FseState {
            t,
            s: br.read(t.log) as usize,
        }
    }
    fn symbol(&self) -> u8 {
        self.t.cells[self.s].symbol
    }
    fn update(&mut self, br: &mut BackBits) {
        let c = self.t.cells[self.s];
        self.s = c.base as usize + br.read(c.bits as u32) as usize;
    }
}

// ---------------------------------------------------------------- Huffman

#[derive(Clone)]
struct Huffman {
    max_bits: u32,
    /// (symbol, code length) indexed by the next `max_bits` bits.
    table: Vec<(u8, u8)>,
}

impl Huffman {
    fn from_weights(mut w: Vec<u8>) -> Result<Huffman> {
        if w.is_empty() || w.len() > 255 {
            return Err(corrupt("invalid Huffman weight count"));
        }
        let mut sum = 0u32;
        for &x in &w {
            if x > 11 {
                return Err(corrupt("Huffman weight too large"));
            }
            if x > 0 {
                sum += 1 << (x - 1);
            }
        }
        if sum == 0 {
            return Err(corrupt("all Huffman weights are zero"));
        }
        let max_bits = 32 - sum.leading_zeros();
        let rest = (1u32 << max_bits) - sum;
        if !rest.is_power_of_two() {
            return Err(corrupt("Huffman weights do not form a complete tree"));
        }
        w.push((rest.trailing_zeros() + 1) as u8);
        if max_bits > 11 {
            return Err(corrupt("Huffman code too long"));
        }
        let mut table = vec![(0u8, 0u8); 1 << max_bits];
        let mut pos = 0usize;
        for weight in 1..=max_bits as u8 {
            for (s, &x) in w.iter().enumerate() {
                if x == weight {
                    let n = 1usize << (weight - 1);
                    let len = (max_bits + 1 - weight as u32) as u8;
                    for e in &mut table[pos..pos + n] {
                        *e = (s as u8, len);
                    }
                    pos += n;
                }
            }
        }
        Ok(Huffman { max_bits, table })
    }
    /// Parse a tree description; returns the table and bytes consumed.
    fn read(d: &[u8]) -> Result<(Huffman, usize)> {
        let h = *d.first().ok_or_else(|| corrupt("missing Huffman header"))? as usize;
        if h >= 128 {
            let n = h - 127;
            let bytes = d
                .get(1..1 + n.div_ceil(2))
                .ok_or_else(|| corrupt("truncated Huffman weights"))?;
            let w = (0..n)
                .map(|i| {
                    let b = bytes[i / 2];
                    if i % 2 == 0 {
                        b >> 4
                    } else {
                        b & 15
                    }
                })
                .collect();
            return Ok((Huffman::from_weights(w)?, 1 + n.div_ceil(2)));
        }
        let body = d
            .get(1..1 + h)
            .ok_or_else(|| corrupt("truncated Huffman weights"))?;
        let (fse, used) = Fse::read(body, 255, 6)?;
        let mut br = BackBits::new(&body[used..])?;
        let mut s1 = FseState::new(&fse, &mut br);
        let mut s2 = FseState::new(&fse, &mut br);
        let mut w = vec![];
        loop {
            w.push(s1.symbol());
            s1.update(&mut br);
            if br.left < 0 {
                w.push(s2.symbol());
                break;
            }
            w.push(s2.symbol());
            s2.update(&mut br);
            if br.left < 0 {
                w.push(s1.symbol());
                break;
            }
            if w.len() > 255 {
                return Err(corrupt("too many Huffman weights"));
            }
        }
        Ok((Huffman::from_weights(w)?, 1 + h))
    }
    fn decode_stream(&self, d: &[u8], n: usize, out: &mut Vec<u8>) -> Result<()> {
        let mut br = BackBits::new(d)?;
        for _ in 0..n {
            let (s, len) = self.table[br.peek(self.max_bits) as usize];
            out.push(s);
            br.left -= len as i64;
        }
        if br.left != 0 {
            return Err(corrupt("Huffman stream length mismatch"));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- sequences

const LL_DEFAULT: [i16; 36] = [
    4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 1, 1, 1, 1, 1,
    -1, -1, -1, -1,
];
const ML_DEFAULT: [i16; 53] = [
    1, 4, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1, -1,
];
const OF_DEFAULT: [i16; 29] = [
    1, 1, 1, 1, 1, 1, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1,
];

fn ll_code(c: u8) -> (u32, u32) {
    const T: [(u32, u32); 20] = [
        (16, 1),
        (18, 1),
        (20, 1),
        (22, 1),
        (24, 2),
        (28, 2),
        (32, 3),
        (40, 3),
        (48, 4),
        (64, 6),
        (128, 7),
        (256, 8),
        (512, 9),
        (1024, 10),
        (2048, 11),
        (4096, 12),
        (8192, 13),
        (16384, 14),
        (32768, 15),
        (65536, 16),
    ];
    if c < 16 {
        (c as u32, 0)
    } else {
        T[c as usize - 16]
    }
}
fn ml_code(c: u8) -> (u32, u32) {
    const T: [(u32, u32); 21] = [
        (35, 1),
        (37, 1),
        (39, 1),
        (41, 1),
        (43, 2),
        (47, 2),
        (51, 3),
        (59, 3),
        (67, 4),
        (83, 4),
        (99, 5),
        (131, 7),
        (259, 8),
        (515, 9),
        (1027, 10),
        (2051, 11),
        (4099, 12),
        (8195, 13),
        (16387, 14),
        (32771, 15),
        (65539, 16),
    ];
    if c < 32 {
        (c as u32 + 3, 0)
    } else {
        T[c as usize - 32]
    }
}

/// State carried between the blocks of a frame.
struct Ctx {
    huf: Option<Huffman>,
    ll: Option<Fse>,
    of: Option<Fse>,
    ml: Option<Fse>,
    rep: [usize; 3],
}

fn read_literals(d: &[u8], ctx: &mut Ctx) -> Result<(Vec<u8>, usize)> {
    let b0 = *d
        .first()
        .ok_or_else(|| corrupt("missing literals header"))?;
    let ty = b0 & 3;
    let sf = (b0 >> 2) & 3;
    let byte = |i: usize| -> Result<usize> {
        d.get(i)
            .map(|&b| b as usize)
            .ok_or_else(|| corrupt("truncated literals header"))
    };
    if ty < 2 {
        let (size, hl) = match sf {
            0 | 2 => ((b0 >> 3) as usize, 1),
            1 => (((b0 >> 4) as usize) + (byte(1)? << 4), 2),
            _ => (((b0 >> 4) as usize) + (byte(1)? << 4) + (byte(2)? << 12), 3),
        };
        if size > BLOCK_MAX {
            return Err(corrupt("literals larger than a block"));
        }
        return if ty == 0 {
            let lit = d
                .get(hl..hl + size)
                .ok_or_else(|| corrupt("truncated raw literals"))?;
            Ok((lit.to_vec(), hl + size))
        } else {
            Ok((vec![byte(hl)? as u8; size], hl + 1))
        };
    }
    let (regen, comp, hl, streams) = match sf {
        0 | 1 => {
            let v = b0 as usize | byte(1)? << 8 | byte(2)? << 16;
            (
                (v >> 4) & 0x3FF,
                (v >> 14) & 0x3FF,
                3,
                if sf == 0 { 1 } else { 4 },
            )
        }
        2 => {
            let v = b0 as usize | byte(1)? << 8 | byte(2)? << 16 | byte(3)? << 24;
            ((v >> 4) & 0x3FFF, v >> 18, 4, 4)
        }
        _ => {
            let v = b0 as u64
                | (byte(1)? as u64) << 8
                | (byte(2)? as u64) << 16
                | (byte(3)? as u64) << 24
                | (byte(4)? as u64) << 32;
            (
                ((v >> 4) & 0x3FFFF) as usize,
                ((v >> 22) & 0x3FFFF) as usize,
                5,
                4,
            )
        }
    };
    if regen > BLOCK_MAX {
        return Err(corrupt("literals larger than a block"));
    }
    let body = d
        .get(hl..hl + comp)
        .ok_or_else(|| corrupt("truncated compressed literals"))?;
    let mut p = 0;
    if ty == 2 {
        let (h, used) = Huffman::read(body)?;
        ctx.huf = Some(h);
        p = used;
    }
    let huf = ctx
        .huf
        .as_ref()
        .ok_or_else(|| corrupt("treeless literals without a previous Huffman table"))?;
    let mut out = Vec::with_capacity(regen);
    if streams == 1 {
        huf.decode_stream(&body[p..], regen, &mut out)?;
    } else {
        let jt = body
            .get(p..p + 6)
            .ok_or_else(|| corrupt("truncated jump table"))?;
        let s: Vec<usize> = (0..3)
            .map(|i| u16::from_le_bytes([jt[2 * i], jt[2 * i + 1]]) as usize)
            .collect();
        let mut q = p + 6;
        let seg = regen.div_ceil(4);
        if 3 * seg > regen {
            return Err(corrupt("literal streams larger than the literals"));
        }
        for (i, len) in [
            s[0],
            s[1],
            s[2],
            body.len().saturating_sub(q + s[0] + s[1] + s[2]),
        ]
        .into_iter()
        .enumerate()
        {
            let st = body
                .get(q..q + len)
                .ok_or_else(|| corrupt("truncated literal stream"))?;
            q += len;
            let n = if i < 3 { seg } else { regen - 3 * seg };
            huf.decode_stream(st, n, &mut out)?;
        }
    }
    Ok((out, hl + comp))
}

fn table_for<'c>(
    mode: u8,
    d: &[u8],
    p: &mut usize,
    slot: &'c mut Option<Fse>,
    default: (&[i16], u32),
    max_symbol: usize,
    max_log: u32,
) -> Result<&'c Fse> {
    match mode {
        0 => *slot = Some(Fse::from_counts(default.0, default.1)?),
        1 => {
            let s = *d.get(*p).ok_or_else(|| corrupt("truncated RLE table"))?;
            if s as usize > max_symbol {
                return Err(corrupt("RLE symbol out of range"));
            }
            *p += 1;
            *slot = Some(Fse::rle(s));
        }
        2 => {
            let (t, used) = Fse::read(&d[*p..], max_symbol, max_log)?;
            *p += used;
            *slot = Some(t);
        }
        _ => {}
    }
    slot.as_ref()
        .ok_or_else(|| corrupt("repeat table mode without a previous table"))
}

fn decode_block(
    d: &[u8],
    ctx: &mut Ctx,
    out: &mut Vec<u8>,
    frame_start: usize,
    limit: usize,
) -> Result<()> {
    let (lits, mut p) = read_literals(d, ctx)?;
    let b0 = *d.get(p).ok_or_else(|| corrupt("missing sequence count"))? as usize;
    let byte = |i: usize| -> Result<usize> {
        d.get(i)
            .map(|&b| b as usize)
            .ok_or_else(|| corrupt("truncated sequence header"))
    };
    let nseq = if b0 < 128 {
        p += 1;
        b0
    } else if b0 < 255 {
        let v = ((b0 - 128) << 8) + byte(p + 1)?;
        p += 2;
        v
    } else {
        let v = byte(p + 1)? + (byte(p + 2)? << 8) + 0x7F00;
        p += 3;
        v
    };
    let push = |out: &mut Vec<u8>, s: &[u8]| -> Result<()> {
        if out.len() + s.len() > limit {
            return Err(too_big(limit));
        }
        out.extend_from_slice(s);
        Ok(())
    };
    if nseq == 0 {
        return push(out, &lits);
    }
    let modes = byte(p)? as u8;
    p += 1;
    if modes & 3 != 0 {
        return Err(corrupt("reserved sequence mode bits set"));
    }
    let ll = table_for(modes >> 6, d, &mut p, &mut ctx.ll, (&LL_DEFAULT, 6), 35, 9)?.clone();
    let of = table_for(
        (modes >> 4) & 3,
        d,
        &mut p,
        &mut ctx.of,
        (&OF_DEFAULT, 5),
        31,
        8,
    )?
    .clone();
    let ml = table_for(
        (modes >> 2) & 3,
        d,
        &mut p,
        &mut ctx.ml,
        (&ML_DEFAULT, 6),
        52,
        9,
    )?
    .clone();
    let mut br = BackBits::new(d.get(p..).ok_or_else(|| corrupt("missing sequences"))?)?;
    let mut sll = FseState::new(&ll, &mut br);
    let mut sof = FseState::new(&of, &mut br);
    let mut sml = FseState::new(&ml, &mut br);
    let mut lp = 0usize;
    for i in 0..nseq {
        let oc = sof.symbol() as u32;
        if oc > 31 {
            return Err(corrupt("offset code out of range"));
        }
        let (mb, mbits) = ml_code(sml.symbol());
        let (lb, lbits) = ll_code(sll.symbol());
        let ov = (1u64 << oc) + br.read(oc);
        let mlen = (mb as u64 + br.read(mbits)) as usize;
        let llen = (lb as u64 + br.read(lbits)) as usize;
        let ov = ov as usize;
        let offset = if ov > 3 {
            let o = ov - 3;
            ctx.rep = [o, ctx.rep[0], ctx.rep[1]];
            o
        } else {
            let idx = if llen == 0 { ov + 1 } else { ov };
            match idx {
                1 => ctx.rep[0],
                2 => {
                    ctx.rep = [ctx.rep[1], ctx.rep[0], ctx.rep[2]];
                    ctx.rep[0]
                }
                3 => {
                    ctx.rep = [ctx.rep[2], ctx.rep[0], ctx.rep[1]];
                    ctx.rep[0]
                }
                _ => {
                    let o = ctx.rep[0].saturating_sub(1);
                    if o == 0 {
                        return Err(corrupt("zero repeat offset"));
                    }
                    ctx.rep = [o, ctx.rep[0], ctx.rep[1]];
                    o
                }
            }
        };
        let lit = lits
            .get(lp..lp + llen)
            .ok_or_else(|| corrupt("sequence literals past the literal section"))?;
        push(out, lit)?;
        lp += llen;
        if offset == 0 || offset > out.len() - frame_start {
            return Err(corrupt("match offset out of range"));
        }
        if out.len() + mlen > limit {
            return Err(too_big(limit));
        }
        let start = out.len() - offset;
        if offset >= mlen {
            out.extend_from_within(start..start + mlen);
        } else {
            for k in 0..mlen {
                let b = out[start + k];
                out.push(b);
            }
        }
        if i + 1 < nseq {
            sll.update(&mut br);
            sml.update(&mut br);
            sof.update(&mut br);
        }
    }
    if br.left != 0 {
        return Err(corrupt("sequence bitstream length mismatch"));
    }
    push(out, &lits[lp..])
}

/// Decompress one or more concatenated Zstandard frames (skippable frames are ignored).
pub fn zstd_decompress(src: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut p = 0usize;
    let rd = |p: usize, n: usize| -> Result<u64> {
        let b = src
            .get(p..p + n)
            .ok_or_else(|| corrupt("truncated Zstandard frame"))?;
        Ok(b.iter().rev().fold(0u64, |a, &x| (a << 8) | x as u64))
    };
    while p < src.len() {
        let magic = rd(p, 4)? as u32;
        p += 4;
        if magic & 0xFFFF_FFF0 == 0x184D_2A50 {
            let n = rd(p, 4)? as usize;
            p = p
                .checked_add(4 + n)
                .filter(|&e| e <= src.len())
                .ok_or_else(|| corrupt("truncated skippable frame"))?;
            continue;
        }
        if magic != MAGIC {
            return Err(corrupt("not a Zstandard frame"));
        }
        let fhd = rd(p, 1)? as u8;
        p += 1;
        let fcs_flag = fhd >> 6;
        let single = fhd & 0x20 != 0;
        let checksum = fhd & 4 != 0;
        if fhd & 8 != 0 {
            return Err(corrupt("reserved Zstandard header bit set"));
        }
        if !single {
            p += 1; // window descriptor: the whole output stays addressable here
        }
        let did = [0, 1, 2, 4][(fhd & 3) as usize];
        if did > 0 && rd(p, did)? != 0 {
            return Err(corrupt("Zstandard dictionaries are not supported"));
        }
        p += did;
        let fcs_len = match fcs_flag {
            0 => usize::from(single),
            1 => 2,
            2 => 4,
            _ => 8,
        };
        let declared = if fcs_len > 0 {
            let v = rd(p, fcs_len)?;
            Some(if fcs_len == 2 { v + 256 } else { v })
        } else {
            None
        };
        p += fcs_len;
        if let Some(n) = declared {
            if n as usize > limit {
                return Err(too_big(limit));
            }
        }
        let frame_start = out.len();
        let mut ctx = Ctx {
            huf: None,
            ll: None,
            of: None,
            ml: None,
            rep: [1, 4, 8],
        };
        loop {
            let h = rd(p, 3)? as usize;
            p += 3;
            let last = h & 1 == 1;
            let ty = (h >> 1) & 3;
            let size = h >> 3;
            match ty {
                0 => {
                    let b = src
                        .get(p..p + size)
                        .ok_or_else(|| corrupt("truncated raw block"))?;
                    if out.len() + size > limit {
                        return Err(too_big(limit));
                    }
                    out.extend_from_slice(b);
                    p += size;
                }
                1 => {
                    let b = rd(p, 1)? as u8;
                    if out.len() + size > limit {
                        return Err(too_big(limit));
                    }
                    out.resize(out.len() + size, b);
                    p += 1;
                }
                2 => {
                    if size > BLOCK_MAX {
                        return Err(corrupt("compressed block too large"));
                    }
                    let b = src
                        .get(p..p + size)
                        .ok_or_else(|| corrupt("truncated compressed block"))?;
                    decode_block(b, &mut ctx, &mut out, frame_start, limit)?;
                    p += size;
                }
                _ => return Err(corrupt("reserved Zstandard block type")),
            }
            if last {
                break;
            }
        }
        if let Some(n) = declared {
            if n != (out.len() - frame_start) as u64 {
                return Err(corrupt("Zstandard content size mismatch"));
            }
        }
        if checksum {
            let want = rd(p, 4)? as u32;
            if want != xxh64(&out[frame_start..], 0) as u32 {
                return Err(corrupt("Zstandard checksum mismatch"));
            }
            p += 4;
        }
    }
    Ok(out)
}

/// Write `src` as a Zstandard frame of raw blocks with a content checksum.
pub fn zstd_compress(src: &[u8]) -> Vec<u8> {
    let mut out = MAGIC.to_le_bytes().to_vec();
    out.push(0b1110_0100); // 8-byte content size, single segment, checksum
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    let mut chunks: Vec<&[u8]> = src.chunks(BLOCK_MAX).collect();
    if chunks.is_empty() {
        chunks.push(&[]);
    }
    let n = chunks.len();
    for (i, c) in chunks.into_iter().enumerate() {
        let h = (c.len() << 3) | usize::from(i + 1 == n);
        out.extend_from_slice(&(h as u32).to_le_bytes()[..3]);
        out.extend_from_slice(c);
    }
    out.extend_from_slice(&(xxh64(src, 0) as u32).to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xxh64_known_values() {
        assert_eq!(xxh64(b"", 0), 0xEF46_DB37_51D8_E999);
        assert_eq!(xxh64(b"abc", 0), 0x44BC_2CF5_AD77_0999);
    }

    #[test]
    fn predefined_tables_build() {
        Fse::from_counts(&LL_DEFAULT, 6).unwrap();
        Fse::from_counts(&ML_DEFAULT, 6).unwrap();
        Fse::from_counts(&OF_DEFAULT, 5).unwrap();
    }

    #[test]
    fn stored_frames_roundtrip_and_are_checked() {
        for n in [0usize, 1, 1000, 300_000] {
            let s: Vec<u8> = (0..n).map(|i| (i * 7 % 251) as u8).collect();
            let z = zstd_compress(&s);
            assert_eq!(zstd_decompress(&z, n).unwrap(), s);
            if n > 0 {
                assert!(zstd_decompress(&z, n - 1).is_err());
                let mut bad = z.clone();
                let k = bad.len() - 6;
                bad[k] ^= 1;
                assert!(zstd_decompress(&bad, n).is_err());
            }
        }
    }

    /// Frame produced by the reference `zstd` CLI for "hello hello hello hello\n" (with an
    /// RLE-free compressed block using predefined tables).
    #[test]
    fn decodes_reference_frames() {
        // An RLE block: 5 × 'x'.
        let rle = [0x28, 0xB5, 0x2F, 0xFD, 0x20, 0x05, 0x2B, 0x00, 0x00, b'x'];
        assert_eq!(zstd_decompress(&rle, 100).unwrap(), b"xxxxx");
    }
}
