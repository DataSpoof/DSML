//! Std-only compression codecs used by the file-format readers: CRC-32, Adler-32,
//! DEFLATE (RFC 1951) with zlib (RFC 1950) and gzip (RFC 1952) framing, Snappy, LZ4 (block and
//! frame), Zstandard (full decoder, stored-block encoder) and Brotli (decoder only).
//!
//! Every decoder takes an explicit output limit, so a small hostile input cannot expand into an
//! unbounded allocation (a "decompression bomb"). The DEFLATE encoder uses LZ77 with hash chains
//! and the fixed Huffman code. It produces valid, interoperable streams, but does not compress as
//! well as zlib's dynamic-Huffman encoder.

use crate::{simd, DsmlError, Result};

pub mod brotli;
pub mod lz4;
pub mod zstd;

pub use brotli::brotli_decompress;
pub use lz4::{
    lz4_block_compress, lz4_block_decompress, lz4_frame_compress, lz4_frame_decompress, xxh32,
};
pub use zstd::{xxh64, zstd_compress, zstd_decompress};

/// Default cap on decompressed output: 1 GiB.
pub const DEFAULT_MAX_OUTPUT: usize = 1 << 30;

fn corrupt(msg: &str) -> DsmlError {
    DsmlError::serialization(format!("corrupt compressed data: {msg}"))
}

fn too_big(limit: usize) -> DsmlError {
    DsmlError::resource(format!("decompressed data exceeds the {limit}-byte limit"))
}

// ---------------------------------------------------------------- checksums

/// `CRC_TABLES[k][b]`: the CRC of byte `b` followed by `k` zero bytes.
const fn crc_tables() -> [[u32; 256]; 16] {
    let mut t = [[0u32; 256]; 16];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut k = 1;
    while k < 16 {
        let mut i = 0;
        while i < 256 {
            let c = t[k - 1][i];
            t[k][i] = t[0][(c & 0xFF) as usize] ^ (c >> 8);
            i += 1;
        }
        k += 1;
    }
    t
}
static CRC_TABLES: [[u32; 256]; 16] = crc_tables();

/// Incremental CRC-32 (IEEE 802.3, as used by PNG, gzip and zip).
#[derive(Clone, Copy, Debug)]
pub struct Crc32(u32);

impl Default for Crc32 {
    fn default() -> Self {
        Crc32(0xFFFF_FFFF)
    }
}

impl Crc32 {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn update(&mut self, data: &[u8]) {
        let mut c = self.0;
        let t = &CRC_TABLES;
        // sixteen bytes per step: the contributions of the bytes are independent
        let mut blocks = data.chunks_exact(16);
        for b in &mut blocks {
            let x = c ^ u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            c = t[15][(x & 0xFF) as usize]
                ^ t[14][(x >> 8 & 0xFF) as usize]
                ^ t[13][(x >> 16 & 0xFF) as usize]
                ^ t[12][(x >> 24) as usize];
            for (k, &v) in b[4..].iter().enumerate() {
                c ^= t[11 - k][v as usize];
            }
        }
        for &b in blocks.remainder() {
            c = t[0][((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
        }
        self.0 = c;
    }
    pub fn finish(self) -> u32 {
        self.0 ^ 0xFFFF_FFFF
    }
}

/// CRC-32 of a byte slice.
pub fn crc32(data: &[u8]) -> u32 {
    let mut c = Crc32::new();
    c.update(data);
    c.finish()
}

/// Adler-32 checksum (zlib).
pub fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        // 32 bytes at a time: b grows by 32 a, plus each byte times its distance to the end
        let mut blocks = chunk.chunks_exact(32);
        simd::vectorize(|| {
            for block in &mut blocks {
                let (mut sum, mut weighted) = (0u32, 0u32);
                for (i, &x) in block.iter().enumerate() {
                    sum += x as u32;
                    weighted += (32 - i as u32) * x as u32;
                }
                b += 32 * a + weighted;
                a += sum;
            }
        });
        for &x in blocks.remainder() {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

// ---------------------------------------------------------------- inflate

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    nbits: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        BitReader {
            data,
            pos: 0,
            buf: 0,
            nbits: 0,
        }
    }
    /// Top the buffer up to at least 56 bits, or to all that is left. Bits above `nbits` may
    /// already hold the next bytes; adding the same bytes again does not change them.
    #[inline(always)]
    fn refill(&mut self) {
        if let Some(b) = self.data.get(self.pos..self.pos + 8) {
            let word = u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            self.buf |= word << self.nbits;
            self.pos += ((63 - self.nbits) >> 3) as usize;
            self.nbits |= 56;
            return;
        }
        while self.nbits <= 56 {
            let Some(&b) = self.data.get(self.pos) else {
                return;
            };
            self.pos += 1;
            self.buf |= (b as u64) << self.nbits;
            self.nbits += 8;
        }
    }
    #[inline(always)]
    fn bits(&mut self, n: u32) -> Result<u32> {
        if self.nbits < n {
            self.refill();
            if self.nbits < n {
                return Err(corrupt("truncated deflate stream"));
            }
        }
        let v = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.nbits -= n;
        Ok(v)
    }
    fn align(&mut self) {
        let r = self.nbits % 8;
        self.buf >>= r;
        self.nbits -= r;
    }
    /// Bytes consumed so far, counting whole bytes still buffered as unconsumed.
    fn consumed(&self) -> usize {
        self.pos - (self.nbits / 8) as usize
    }
}

/// Codes of up to this many bits are decoded with one table look-up.
const FAST_BITS: u32 = 10;

struct Huffman {
    count: [u16; 16],
    symbol: Vec<u16>,
    /// For the next `FAST_BITS` bits: symbol · 16 + code length, or 0 for longer codes.
    fast: Vec<u16>,
}

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Huffman> {
        let mut count = [0u16; 16];
        for &l in lengths {
            count[l as usize] += 1;
        }
        let mut left: i32 = 1;
        for &c in &count[1..] {
            left = (left << 1) - c as i32;
            if left < 0 {
                return Err(corrupt("over-subscribed Huffman code"));
            }
        }
        let mut offs = [0u16; 16];
        for len in 1..15 {
            offs[len + 1] = offs[len] + count[len];
        }
        let mut symbol = vec![0u16; lengths.len()];
        for (s, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbol[offs[l as usize] as usize] = s as u16;
                offs[l as usize] += 1;
            }
        }
        count[0] = 0;
        let mut fast = vec![0u16; 1 << FAST_BITS];
        let (mut code, mut k) = (0usize, 0usize);
        for len in 1..=FAST_BITS {
            for _ in 0..count[len as usize] {
                // the first bit of a code is its highest and arrives lowest in the buffer
                let start = code.reverse_bits() >> (usize::BITS - len);
                for i in (start..1 << FAST_BITS).step_by(1 << len) {
                    fast[i] = symbol[k] << 4 | len as u16;
                }
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        Ok(Huffman {
            count,
            symbol,
            fast,
        })
    }
    #[inline(always)]
    fn decode(&self, br: &mut BitReader) -> Result<u16> {
        if br.nbits < 15 {
            br.refill();
        }
        let e = self.fast[(br.buf & ((1 << FAST_BITS) - 1)) as usize];
        let len = (e & 15) as u32;
        if len != 0 && len <= br.nbits {
            br.buf >>= len;
            br.nbits -= len;
            return Ok(e >> 4);
        }
        self.decode_slow(br)
    }
    #[cold]
    fn decode_slow(&self, br: &mut BitReader) -> Result<u16> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..16 {
            code |= br.bits(1)? as i32;
            let count = self.count[len] as i32;
            if code - first < count {
                return Ok(self.symbol[(index + code - first) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(corrupt("invalid Huffman code"))
    }
}

const LBASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEXT: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DBASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DEXT: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

fn fixed_lengths() -> (Vec<u8>, Vec<u8>) {
    let mut lit = vec![8u8; 288];
    lit[144..256].fill(9);
    lit[256..280].fill(7);
    (lit, vec![5u8; 30])
}

fn inflate_codes(
    br: &mut BitReader,
    out: &mut Vec<u8>,
    lit: &Huffman,
    dist: &Huffman,
    limit: usize,
) -> Result<()> {
    loop {
        let sym = lit.decode(br)? as usize;
        if sym < 256 {
            if out.len() >= limit {
                return Err(too_big(limit));
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let i = sym - 257;
            if i >= 29 {
                return Err(corrupt("invalid length symbol"));
            }
            let len = LBASE[i] as usize + br.bits(LEXT[i] as u32)? as usize;
            let ds = dist.decode(br)? as usize;
            if ds >= 30 {
                return Err(corrupt("invalid distance symbol"));
            }
            let d = DBASE[ds] as usize + br.bits(DEXT[ds] as u32)? as usize;
            if d > out.len() {
                return Err(corrupt("distance points before the start of the output"));
            }
            if out.len() + len > limit {
                return Err(too_big(limit));
            }
            let start = out.len() - d;
            if d >= len {
                out.extend_from_within(start..start + len);
            } else if d == 1 {
                let b = out[start];
                out.resize(start + 1 + len, b);
            } else {
                // the copy repeats the last d bytes
                for k in 0..len {
                    let b = out[start + k];
                    out.push(b);
                }
            }
        }
    }
}

/// Inflate a raw DEFLATE stream. Returns the output and the number of input bytes consumed.
pub fn inflate_raw(data: &[u8], limit: usize) -> Result<(Vec<u8>, usize)> {
    let mut br = BitReader::new(data);
    let mut out = Vec::new();
    loop {
        let last = br.bits(1)?;
        match br.bits(2)? {
            0 => {
                br.align();
                let len = br.bits(16)? as usize;
                let nlen = br.bits(16)? as usize;
                if len != (!nlen & 0xFFFF) {
                    return Err(corrupt("stored block length check failed"));
                }
                if out.len() + len > limit {
                    return Err(too_big(limit));
                }
                // the bit buffer is byte-aligned here; drain it first, then copy directly
                let mut remaining = len;
                while remaining > 0 && br.nbits >= 8 {
                    out.push(br.bits(8)? as u8);
                    remaining -= 1;
                }
                let end = br
                    .pos
                    .checked_add(remaining)
                    .filter(|&e| e <= data.len())
                    .ok_or_else(|| corrupt("truncated stored block"))?;
                out.extend_from_slice(&data[br.pos..end]);
                br.pos = end;
                if br.nbits == 0 {
                    // forget the bytes read ahead
                    br.buf = 0;
                }
            }
            1 => {
                let (l, d) = fixed_lengths();
                inflate_codes(
                    &mut br,
                    &mut out,
                    &Huffman::new(&l)?,
                    &Huffman::new(&d)?,
                    limit,
                )?;
            }
            2 => {
                let hlit = br.bits(5)? as usize + 257;
                let hdist = br.bits(5)? as usize + 1;
                let hclen = br.bits(4)? as usize + 4;
                if hlit > 286 || hdist > 30 {
                    return Err(corrupt("too many length or distance codes"));
                }
                const ORDER: [usize; 19] = [
                    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                ];
                let mut cl = [0u8; 19];
                for &o in ORDER.iter().take(hclen) {
                    cl[o] = br.bits(3)? as u8;
                }
                let clh = Huffman::new(&cl)?;
                let mut lengths = vec![0u8; hlit + hdist];
                let mut i = 0;
                while i < hlit + hdist {
                    let sym = clh.decode(&mut br)?;
                    let (val, rep) = match sym {
                        0..=15 => (sym as u8, 1),
                        16 => {
                            if i == 0 {
                                return Err(corrupt("repeat with no previous length"));
                            }
                            (lengths[i - 1], 3 + br.bits(2)? as usize)
                        }
                        17 => (0, 3 + br.bits(3)? as usize),
                        _ => (0, 11 + br.bits(7)? as usize),
                    };
                    if i + rep > hlit + hdist {
                        return Err(corrupt("code lengths overflow"));
                    }
                    lengths[i..i + rep].fill(val);
                    i += rep;
                }
                if lengths[256] == 0 {
                    return Err(corrupt("missing end-of-block code"));
                }
                let lit = Huffman::new(&lengths[..hlit])?;
                let dist = Huffman::new(&lengths[hlit..])?;
                inflate_codes(&mut br, &mut out, &lit, &dist, limit)?;
            }
            _ => return Err(corrupt("reserved block type")),
        }
        if last == 1 {
            return Ok((out, br.consumed()));
        }
    }
}

// ---------------------------------------------------------------- deflate

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    nbits: u32,
}

impl BitWriter {
    fn put(&mut self, v: u32, n: u32) {
        self.buf |= (v as u64) << self.nbits;
        self.nbits += n;
        while self.nbits >= 8 {
            self.out.push(self.buf as u8);
            self.buf >>= 8;
            self.nbits -= 8;
        }
    }
    /// Huffman codes are sent most-significant bit first.
    fn put_code(&mut self, code: u32, len: u32) {
        let mut r = 0;
        for i in 0..len {
            r |= ((code >> i) & 1) << (len - 1 - i);
        }
        self.put(r, len);
    }
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.out.push(self.buf as u8);
        }
        self.out
    }
}

fn fixed_lit(w: &mut BitWriter, s: u32) {
    match s {
        0..=143 => w.put_code(0x30 + s, 8),
        144..=255 => w.put_code(0x190 + s - 144, 9),
        256..=279 => w.put_code(s - 256, 7),
        _ => w.put_code(0xC0 + s - 280, 8),
    }
}

/// Compress with raw DEFLATE (LZ77 + fixed Huffman code, single block).
pub fn deflate_raw(data: &[u8]) -> Vec<u8> {
    const WSIZE: usize = 32768;
    const HBITS: usize = 15;
    const MAX_CHAIN: usize = 64;
    let mut w = BitWriter {
        out: Vec::with_capacity(data.len() / 2 + 16),
        buf: 0,
        nbits: 0,
    };
    w.put(1, 1); // BFINAL
    w.put(1, 2); // BTYPE = fixed
    let mut head = vec![usize::MAX; 1 << HBITS];
    let mut prev = vec![usize::MAX; WSIZE];
    let hash = |i: usize| -> usize {
        let v = (data[i] as u32) | (data[i + 1] as u32) << 8 | (data[i + 2] as u32) << 16;
        (v.wrapping_mul(0x9E37_79B1) >> (32 - HBITS)) as usize
    };
    let insert = |i: usize, head: &mut Vec<usize>, prev: &mut Vec<usize>| {
        if i + 2 < data.len() {
            let h = hash(i);
            prev[i % WSIZE] = head[h];
            head[h] = i;
        }
    };
    let mut i = 0;
    while i < data.len() {
        let (mut best_len, mut best_d) = (0usize, 0usize);
        if i + 2 < data.len() {
            let mut cand = head[hash(i)];
            let max_len = (data.len() - i).min(258);
            let mut chain = 0;
            while cand != usize::MAX && i - cand <= WSIZE && chain < MAX_CHAIN {
                let mut l = 0;
                while l < max_len && data[cand + l] == data[i + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    best_d = i - cand;
                    if l == max_len {
                        break;
                    }
                }
                let nxt = prev[cand % WSIZE];
                if nxt == usize::MAX || nxt >= cand {
                    break;
                }
                cand = nxt;
                chain += 1;
            }
        }
        if best_len >= 3 {
            let li = if best_len == 258 {
                28
            } else {
                LBASE
                    .iter()
                    .rposition(|&b| b as usize <= best_len)
                    .expect("len")
            };
            fixed_lit(&mut w, 257 + li as u32);
            w.put((best_len - LBASE[li] as usize) as u32, LEXT[li] as u32);
            let di = DBASE
                .iter()
                .rposition(|&b| b as usize <= best_d)
                .expect("dist");
            w.put_code(di as u32, 5);
            w.put((best_d - DBASE[di] as usize) as u32, DEXT[di] as u32);
            for k in 0..best_len {
                insert(i + k, &mut head, &mut prev);
            }
            i += best_len;
        } else {
            fixed_lit(&mut w, data[i] as u32);
            insert(i, &mut head, &mut prev);
            i += 1;
        }
    }
    fixed_lit(&mut w, 256);
    w.finish()
}

/// zlib-wrapped DEFLATE.
pub fn zlib_compress(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x9C];
    out.extend(deflate_raw(data));
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// Decompress a zlib stream, verifying its header and Adler-32 checksum.
pub fn zlib_decompress(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    if data.len() < 6 {
        return Err(corrupt("zlib stream too short"));
    }
    let (cmf, flg) = (data[0], data[1]);
    if cmf & 0x0F != 8 || cmf >> 4 > 7 || (cmf as u16 * 256 + flg as u16) % 31 != 0 {
        return Err(corrupt("bad zlib header"));
    }
    if flg & 0x20 != 0 {
        return Err(DsmlError::unsupported(
            "zlib preset dictionaries are not supported",
        ));
    }
    let (out, used) = inflate_raw(&data[2..], limit)?;
    let at = 2 + used;
    let tail = data
        .get(at..at + 4)
        .ok_or_else(|| corrupt("missing zlib checksum"))?;
    if u32::from_be_bytes([tail[0], tail[1], tail[2], tail[3]]) != adler32(&out) {
        return Err(corrupt("zlib Adler-32 mismatch"));
    }
    Ok(out)
}

/// gzip container (single member, no file name).
pub fn gzip_compress(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x1F, 0x8B, 8, 0, 0, 0, 0, 0, 0, 255];
    out.extend(deflate_raw(data));
    out.extend_from_slice(&crc32(data).to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

/// Decompress gzip data (all concatenated members), verifying CRC-32 and size of each member.
pub fn gzip_decompress(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut p = 0;
    while p < data.len() {
        let h = data
            .get(p..p + 10)
            .ok_or_else(|| corrupt("truncated gzip header"))?;
        if h[0] != 0x1F || h[1] != 0x8B || h[2] != 8 {
            return Err(corrupt("bad gzip header"));
        }
        let flags = h[3];
        p += 10;
        if flags & 4 != 0 {
            let x = data
                .get(p..p + 2)
                .ok_or_else(|| corrupt("truncated gzip extra"))?;
            p += 2 + u16::from_le_bytes([x[0], x[1]]) as usize;
        }
        for bit in [8u8, 16] {
            if flags & bit != 0 {
                let z = data
                    .get(p..)
                    .and_then(|s| s.iter().position(|&b| b == 0))
                    .ok_or_else(|| corrupt("unterminated gzip string"))?;
                p += z + 1;
            }
        }
        if flags & 2 != 0 {
            p += 2;
        }
        let body = data
            .get(p..)
            .ok_or_else(|| corrupt("truncated gzip member"))?;
        let (member, used) = inflate_raw(body, limit - out.len())?;
        p += used;
        let t = data
            .get(p..p + 8)
            .ok_or_else(|| corrupt("missing gzip trailer"))?;
        if u32::from_le_bytes([t[0], t[1], t[2], t[3]]) != crc32(&member)
            || u32::from_le_bytes([t[4], t[5], t[6], t[7]]) != member.len() as u32
        {
            return Err(corrupt("gzip CRC or size mismatch"));
        }
        p += 8;
        out.extend(member);
    }
    Ok(out)
}

// ---------------------------------------------------------------- snappy

fn read_varint(data: &[u8], p: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let b = *data.get(*p).ok_or_else(|| corrupt("truncated varint"))?;
        *p += 1;
        v |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err(corrupt("varint too long"))
}

fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Decompress a raw Snappy block (the format Parquet uses).
pub fn snappy_decompress(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut p = 0;
    let n = read_varint(data, &mut p)? as usize;
    if n > limit {
        return Err(too_big(limit));
    }
    let mut out = Vec::with_capacity(n);
    while p < data.len() {
        let tag = data[p];
        p += 1;
        let (len, off) = match tag & 3 {
            0 => {
                let mut len = (tag >> 2) as usize;
                if len >= 60 {
                    let nb = len - 59;
                    let b = data
                        .get(p..p + nb)
                        .ok_or_else(|| corrupt("truncated literal length"))?;
                    len = b.iter().rev().fold(0usize, |a, &x| (a << 8) | x as usize);
                    p += nb;
                }
                let len = len + 1;
                let lit = data
                    .get(p..p + len)
                    .ok_or_else(|| corrupt("truncated literal"))?;
                if out.len() + len > n {
                    return Err(corrupt("snappy output longer than declared"));
                }
                out.extend_from_slice(lit);
                p += len;
                continue;
            }
            1 => {
                let b = *data.get(p).ok_or_else(|| corrupt("truncated copy"))? as usize;
                p += 1;
                (
                    4 + ((tag >> 2) & 7) as usize,
                    ((tag as usize >> 5) << 8) | b,
                )
            }
            2 => {
                let b = data
                    .get(p..p + 2)
                    .ok_or_else(|| corrupt("truncated copy"))?;
                p += 2;
                (
                    (tag >> 2) as usize + 1,
                    u16::from_le_bytes([b[0], b[1]]) as usize,
                )
            }
            _ => {
                let b = data
                    .get(p..p + 4)
                    .ok_or_else(|| corrupt("truncated copy"))?;
                p += 4;
                (
                    (tag >> 2) as usize + 1,
                    u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize,
                )
            }
        };
        if off == 0 || off > out.len() || out.len() + len > n {
            return Err(corrupt("invalid snappy copy"));
        }
        let start = out.len() - off;
        for k in 0..len {
            let b = out[start + k];
            out.push(b);
        }
    }
    if out.len() != n {
        return Err(corrupt("snappy output shorter than declared"));
    }
    Ok(out)
}

/// Compress to a raw Snappy block (greedy 4-byte hash matching).
pub fn snappy_compress(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + data.len() / 6 + 8);
    write_varint(&mut out, data.len() as u64);
    let emit_literal = |out: &mut Vec<u8>, lit: &[u8]| {
        if lit.is_empty() {
            return;
        }
        let n = lit.len() - 1;
        if n < 60 {
            out.push((n as u8) << 2);
        } else {
            let bytes = (n as u32).to_le_bytes();
            let nb = 4 - bytes.iter().rev().take_while(|&&b| b == 0).count();
            out.push(((59 + nb) as u8) << 2);
            out.extend_from_slice(&bytes[..nb]);
        }
        out.extend_from_slice(lit);
    };
    const HBITS: u32 = 14;
    let mut table = vec![usize::MAX; 1 << HBITS];
    let (mut i, mut lit_start) = (0usize, 0usize);
    while i + 4 <= data.len() {
        let v = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        let h = (v.wrapping_mul(0x1E35_A7BD) >> (32 - HBITS)) as usize;
        let cand = table[h];
        table[h] = i;
        if cand != usize::MAX && i - cand <= 65535 && data[cand..cand + 4] == data[i..i + 4] {
            emit_literal(&mut out, &data[lit_start..i]);
            let mut len = 4;
            while i + len < data.len() && data[cand + len] == data[i + len] {
                len += 1;
            }
            let off = (i - cand) as u16;
            let mut rem = len;
            while rem > 0 {
                let l = rem.min(64);
                out.push((((l - 1) as u8) << 2) | 2);
                out.extend_from_slice(&off.to_le_bytes());
                rem -= l;
            }
            i += len;
            lit_start = i;
        } else {
            i += 1;
        }
    }
    emit_literal(&mut out, &data[lit_start..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize) -> Vec<u8> {
        let mut r = crate::Rng::new(5);
        let words = [
            &b"alpha "[..],
            b"beta ",
            b"gamma ",
            b"delta\n",
            b"0123456789",
        ];
        let mut v = vec![];
        while v.len() < n {
            v.extend_from_slice(words[r.gen_range(words.len())]);
            if r.bernoulli(0.1) {
                v.push(r.gen_range(256) as u8);
            }
        }
        v.truncate(n);
        v
    }

    #[test]
    fn checksums_match_known_values() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }

    #[test]
    fn deflate_roundtrips_and_compresses() {
        for n in [0, 1, 2, 3, 100, 70_000] {
            let d = sample(n);
            let z = zlib_compress(&d);
            assert_eq!(zlib_decompress(&z, DEFAULT_MAX_OUTPUT).unwrap(), d, "n={n}");
            let g = gzip_compress(&d);
            assert_eq!(gzip_decompress(&g, DEFAULT_MAX_OUTPUT).unwrap(), d);
            if n == 70_000 {
                assert!(z.len() < n / 2, "compressed {} of {n}", z.len());
            }
        }
        let long = vec![7u8; 100_000];
        assert_eq!(
            zlib_decompress(&zlib_compress(&long), DEFAULT_MAX_OUTPUT).unwrap(),
            long
        );
    }

    #[test]
    fn inflates_zlib_dynamic_and_stored_blocks() {
        // python: random.seed(3); 120 letters from "eeeeeeeeettttttaaaaooooiinnsshhrdlu "; zlib level 9
        // -> a dynamic-Huffman block
        let z = [
            0x78, 0xda, 0x0d, 0x8c, 0xc1, 0x09, 0x00, 0x41, 0x0c, 0x02, 0x5b, 0x49, 0x6b, 0xc2,
            0x0a, 0x09, 0x2c, 0x09, 0x5c, 0xdc, 0xfe, 0xcf, 0xa7, 0x3a, 0x23, 0x1e, 0x2b, 0xc9,
            0x44, 0x48, 0xf9, 0x22, 0x5b, 0xd2, 0x2d, 0x52, 0x1c, 0x22, 0x6b, 0x7b, 0xe9, 0xc4,
            0x4f, 0xd8, 0xe9, 0x53, 0xf3, 0x5a, 0x1e, 0x34, 0x8f, 0x02, 0xec, 0xa5, 0xb9, 0x16,
            0xb1, 0x6d, 0xaa, 0x26, 0x70, 0xe0, 0x86, 0xf4, 0xde, 0x80, 0x5f, 0xa6, 0x58, 0x95,
            0xb7, 0x82, 0x07, 0x8b, 0x59, 0xdc, 0x09, 0x2b, 0x3f, 0x7e, 0x1f, 0x30, 0x54,
        ];
        let text = "aueiheeha tthu hntttlieeteoeahisnseieeertasondiountoeatouetaaeehheoenteasneeeio adaeoeeeuetnaateooieiihli edasaosalo oen";
        assert_eq!(zlib_decompress(&z, 1000).unwrap(), text.as_bytes());
        // python: zlib.compress(b"hello hello hello hello world", 9)  (fixed block)
        let f = [
            0x78, 0xda, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0xc0, 0x20, 0xcb, 0xf3, 0x8b,
            0x72, 0x52, 0x00, 0xa3, 0x8a, 0x0a, 0xf9,
        ];
        assert_eq!(
            zlib_decompress(&f, 1000).unwrap(),
            b"hello hello hello hello world"
        );
        // python: zlib.compress(b"abc", 0)  (stored block)
        let s = [
            0x78, 0x01, 0x01, 0x03, 0x00, 0xfc, 0xff, 0x61, 0x62, 0x63, 0x02, 0x4d, 0x01, 0x27,
        ];
        assert_eq!(zlib_decompress(&s, 1000).unwrap(), b"abc");
    }

    #[test]
    fn decompression_limits_and_corruption_are_errors() {
        let z = zlib_compress(&vec![0u8; 10_000]);
        assert!(zlib_decompress(&z, 1000).is_err());
        let mut bad = zlib_compress(b"some data here");
        let n = bad.len();
        bad[n - 1] ^= 1;
        assert!(zlib_decompress(&bad, 1000).is_err());
        assert!(zlib_decompress(&[0x78, 0x9C, 0xFF, 0xFF, 0xFF, 0xFF], 1000).is_err());
        assert!(snappy_decompress(&[10, 0b0000_0001, 5], 100).is_err());
    }

    #[test]
    fn snappy_roundtrips() {
        for n in [0, 5, 64, 1000, 200_000] {
            let d = sample(n);
            let c = snappy_compress(&d);
            assert_eq!(snappy_decompress(&c, DEFAULT_MAX_OUTPUT).unwrap(), d);
            if n == 200_000 {
                assert!(c.len() < n * 2 / 3);
            }
        }
        // reference block from the Snappy format description: "abcdabcdabcd"
        let r = [12, 0x0c, b'a', b'b', b'c', b'd', 0x1e, 0x04, 0x00];
        assert_eq!(snappy_decompress(&r, 100).unwrap(), b"abcdabcdabcd");
    }
}
