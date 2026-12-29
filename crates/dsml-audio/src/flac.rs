//! FLAC (Free Lossless Audio Codec) decoding and encoding, std-only.
//!
//! **Decoder:** the full FLAC format as written by `libFLAC` and `libsndfile`:
//! * CONSTANT, VERBATIM, FIXED (orders 0–4) and LPC (orders 1–32) subframes;
//! * Rice and Rice2 residual coding, including escaped partitions;
//! * wasted-bits shifts;
//! * independent, left/side, side/right and mid/side stereo;
//! * fixed and variable block sizes;
//! * 4–32 bits per sample, 1–8 channels.
//!
//! The frame header CRC-8 and frame CRC-16 are verified. The decoded sample count is capped
//! (as for WAV) to bound memory use.
//!
//! **Encoder:** 4096-sample blocks; for stereo the cheapest of independent, left/side, side/right
//! and mid/side coding; and for each subframe the cheapest of
//! CONSTANT, VERBATIM or FIXED order 0–4 with partitioned Rice coding. Output is fully lossless
//! and standard, with compression close to `flac -1`/`-2`. LPC analysis is not used when encoding.

use crate::wav::Audio;
use dsml_core::{DsmlError, Result};

/// Maximum number of decoded samples (all channels) accepted.
pub const MAX_SAMPLES: usize = 1_000_000_000;

fn bad(msg: &str) -> DsmlError {
    DsmlError::serialization(format!("invalid FLAC: {msg}"))
}

fn crc8(data: &[u8]) -> u8 {
    let mut c = 0u8;
    for &b in data {
        c ^= b;
        for _ in 0..8 {
            c = if c & 0x80 != 0 {
                (c << 1) ^ 0x07
            } else {
                c << 1
            };
        }
    }
    c
}

/// `CRC16[k][b]`: the CRC of byte `b` followed by `k` zero bytes.
const CRC16: [[u16; 256]; 8] = {
    let mut t = [[0u16; 256]; 8];
    let mut b = 0;
    while b < 256 {
        let (mut c, mut k) = ((b as u16) << 8, 0);
        while k < 8 {
            let mut bit = 0;
            while bit < 8 {
                c = if c & 0x8000 != 0 {
                    (c << 1) ^ 0x8005
                } else {
                    c << 1
                };
                bit += 1;
            }
            t[k][b] = c;
            k += 1;
        }
        b += 1;
    }
    t
};

fn crc16(data: &[u8]) -> u16 {
    let mut c = 0u16;
    let chunks = data.chunks_exact(8);
    let tail = chunks.remainder();
    for b in chunks {
        let first = [b[0] ^ (c >> 8) as u8, b[1] ^ c as u8];
        c = CRC16[7][first[0] as usize] ^ CRC16[6][first[1] as usize];
        for (k, b) in b[2..].iter().enumerate() {
            c ^= CRC16[5 - k][*b as usize];
        }
    }
    for b in tail {
        c = (c << 8) ^ CRC16[0][((c >> 8) as u8 ^ b) as usize];
    }
    c
}

struct BitReader<'a> {
    d: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    /// The next bits, first one highest: at least 57, with zeros after the end of the data.
    #[inline(always)]
    fn peek(&self) -> u64 {
        let at = self.bit / 8;
        let word = match self.d.get(at..at + 8) {
            Some(b) => u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            None => {
                let mut w = [0u8; 8];
                let rest = self.d.get(at..).unwrap_or(&[]);
                w[..rest.len()].copy_from_slice(rest);
                u64::from_be_bytes(w)
            }
        };
        word << (self.bit % 8)
    }
    /// The next `n ≤ 57` bits.
    #[inline(always)]
    fn read(&mut self, n: u32) -> Result<u64> {
        debug_assert!(n <= 57);
        if n == 0 {
            return Ok(0);
        }
        if self.bit + n as usize > self.d.len() * 8 {
            return Err(bad("unexpected end of frame"));
        }
        let v = self.peek() >> (64 - n);
        self.bit += n as usize;
        Ok(v)
    }
    fn signed(&mut self, n: u32) -> Result<i64> {
        if n == 0 {
            return Ok(0);
        }
        let v = self.read(n)?;
        Ok(((v << (64 - n)) as i64) >> (64 - n))
    }
    /// The number of zeros before the next one, which is consumed too.
    #[inline(always)]
    fn unary(&mut self) -> Result<u32> {
        let mut q = 0u32;
        loop {
            let zeros = self.peek().leading_zeros().min(56);
            if zeros < 56 {
                self.bit += zeros as usize + 1;
                q += zeros;
                break;
            }
            self.bit += 56;
            q += 56;
            if q > 1 << 20 {
                return Err(bad("unary run too long"));
            }
            if self.bit > self.d.len() * 8 {
                return Err(bad("unexpected end of frame"));
            }
        }
        if q > 1 << 20 {
            return Err(bad("unary run too long"));
        }
        Ok(q)
    }
    fn align(&mut self) {
        self.bit = self.bit.div_ceil(8) * 8;
    }
    fn byte_pos(&self) -> usize {
        self.bit / 8
    }
}

struct StreamInfo {
    sample_rate: u32,
    channels: usize,
    bps: u32,
    total: u64,
}

fn residual(br: &mut BitReader, out: &mut Vec<i64>, block: usize, order: usize) -> Result<()> {
    let method = br.read(2)?;
    if method > 1 {
        return Err(bad("reserved residual coding method"));
    }
    let (pbits, esc) = if method == 0 { (4, 15) } else { (5, 31) };
    let porder = br.read(4)? as u32;
    let parts = 1usize << porder;
    if block % parts != 0 || (block >> porder) < order {
        return Err(bad("bad partition order"));
    }
    for p in 0..parts {
        let n = (block >> porder) - if p == 0 { order } else { 0 };
        let k = br.read(pbits)? as u32;
        if k == esc {
            let bits = br.read(5)? as u32;
            for _ in 0..n {
                out.push(br.signed(bits)?);
            }
        } else {
            for _ in 0..n {
                let q = br.unary()? as u64;
                let u = (q << k) | br.read(k)?;
                out.push((u >> 1) as i64 ^ -((u & 1) as i64));
            }
        }
    }
    Ok(())
}

fn subframe(br: &mut BitReader, block: usize, bps: u32) -> Result<Vec<i64>> {
    if br.read(1)? != 0 {
        return Err(bad("subframe padding bit set"));
    }
    let ty = br.read(6)? as usize;
    let mut wasted = 0u32;
    if br.read(1)? == 1 {
        wasted = br.unary()? + 1;
        if wasted >= bps {
            return Err(bad("too many wasted bits"));
        }
    }
    let bps = bps - wasted;
    let mut s: Vec<i64> = Vec::with_capacity(block);
    // Predicted samples of a valid stream fit in `bps` bits. A corrupt one can make them grow
    // without bound, so stop well before the i64 arithmetic below could overflow.
    let limit = 1i64 << (bps + 8);
    let in_range = |v: i64| {
        if v.abs() < limit {
            Ok(v)
        } else {
            Err(bad("sample out of range"))
        }
    };
    match ty {
        0 => {
            let v = br.signed(bps)?;
            s.resize(block, v);
        }
        1 => {
            for _ in 0..block {
                s.push(br.signed(bps)?);
            }
        }
        8..=12 => {
            let order = ty - 8;
            if order > block {
                return Err(bad("predictor order exceeds block size"));
            }
            for _ in 0..order {
                s.push(br.signed(bps)?);
            }
            let mut res = Vec::with_capacity(block);
            residual(br, &mut res, block, order)?;
            for r in res {
                let i = s.len();
                let pred = match order {
                    0 => 0,
                    1 => s[i - 1],
                    2 => 2 * s[i - 1] - s[i - 2],
                    3 => 3 * s[i - 1] - 3 * s[i - 2] + s[i - 3],
                    _ => 4 * s[i - 1] - 6 * s[i - 2] + 4 * s[i - 3] - s[i - 4],
                };
                s.push(in_range(pred + r)?);
            }
        }
        32..=63 => {
            let order = ty - 31;
            if order > block {
                return Err(bad("predictor order exceeds block size"));
            }
            for _ in 0..order {
                s.push(br.signed(bps)?);
            }
            let prec = br.read(4)? as u32;
            if prec == 15 {
                return Err(bad("invalid LPC precision"));
            }
            let shift = br.signed(5)?;
            if shift < 0 {
                return Err(bad("negative LPC shift"));
            }
            let coefs: Vec<i64> = (0..order)
                .map(|_| br.signed(prec + 1))
                .collect::<Result<_>>()?;
            let mut res = Vec::with_capacity(block);
            residual(br, &mut res, block, order)?;
            // oldest sample first
            let coefs: Vec<i64> = coefs.into_iter().rev().collect();
            for r in res {
                let acc = coefs
                    .iter()
                    .zip(&s[s.len() - order..])
                    .fold(0i64, |acc, (c, v)| acc.wrapping_add(c.wrapping_mul(*v)));
                s.push(in_range((acc >> shift) + r)?);
            }
        }
        _ => return Err(bad("reserved subframe type")),
    }
    if wasted > 0 {
        for v in s.iter_mut() {
            *v <<= wasted;
        }
    }
    Ok(s)
}

/// Decode a FLAC file. Samples are scaled to [-1, 1) and interleaved.
pub fn read_flac(bytes: &[u8]) -> Result<Audio> {
    if bytes.len() < 8 || &bytes[..4] != b"fLaC" {
        return Err(bad("missing fLaC signature"));
    }
    let mut p = 4;
    let mut info: Option<StreamInfo> = None;
    loop {
        let h = bytes
            .get(p..p + 4)
            .ok_or_else(|| bad("truncated metadata"))?;
        let (last, ty) = (h[0] & 0x80 != 0, h[0] & 0x7F);
        let len = ((h[1] as usize) << 16) | ((h[2] as usize) << 8) | h[3] as usize;
        let body = bytes
            .get(p + 4..p + 4 + len)
            .ok_or_else(|| bad("truncated metadata block"))?;
        if ty == 0 {
            if len < 34 {
                return Err(bad("short STREAMINFO"));
            }
            let mut br = BitReader { d: body, bit: 80 };
            let sample_rate = br.read(20)? as u32;
            let channels = br.read(3)? as usize + 1;
            let bps = br.read(5)? as u32 + 1;
            let total = br.read(36)?;
            if bps < 4 {
                return Err(bad("unsupported bit depth"));
            }
            info = Some(StreamInfo {
                sample_rate,
                channels,
                bps,
                total,
            });
        }
        p += 4 + len;
        if last {
            break;
        }
    }
    let info = info.ok_or_else(|| bad("missing STREAMINFO"))?;
    if info.total as u128 * info.channels as u128 > MAX_SAMPLES as u128 {
        return Err(DsmlError::resource("FLAC stream exceeds the sample limit"));
    }
    let mut interleaved: Vec<i64> = Vec::with_capacity(
        (info.total as usize)
            .saturating_mul(info.channels)
            .min(1 << 26),
    );
    let mut sample_rate = info.sample_rate;
    while p + 2 <= bytes.len() {
        if bytes[p] != 0xFF || bytes[p + 1] & 0xFE != 0xF8 {
            // tolerate trailing junk (for example ID3v1 tags) only after at least one frame
            if interleaved.is_empty() {
                return Err(bad("lost frame sync"));
            }
            break;
        }
        let frame = &bytes[p..];
        let mut br = BitReader { d: frame, bit: 16 };
        let bs_code = br.read(4)?;
        let sr_code = br.read(4)?;
        let ch_code = br.read(4)? as usize;
        let ss_code = br.read(3)?;
        br.read(1)?;
        // UTF-8-style coded frame/sample number
        let first = br.read(8)?;
        let extra = match first {
            0x00..=0x7F => 0,
            0xC0..=0xDF => 1,
            0xE0..=0xEF => 2,
            0xF0..=0xF7 => 3,
            0xF8..=0xFB => 4,
            0xFC..=0xFD => 5,
            0xFE => 6,
            _ => return Err(bad("bad coded frame number")),
        };
        for _ in 0..extra {
            if br.read(8)? & 0xC0 != 0x80 {
                return Err(bad("bad coded frame number"));
            }
        }
        let block = match bs_code {
            1 => 192,
            2..=5 => 576 << (bs_code - 2),
            6 => br.read(8)? as usize + 1,
            7 => br.read(16)? as usize + 1,
            8..=15 => 256 << (bs_code - 8),
            _ => return Err(bad("reserved block size")),
        };
        match sr_code {
            0 => {}
            1..=11 => {
                sample_rate = [
                    0, 88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000,
                ][sr_code as usize]
            }
            12 => sample_rate = br.read(8)? as u32 * 1000,
            13 => sample_rate = br.read(16)? as u32,
            14 => sample_rate = br.read(16)? as u32 * 10,
            _ => return Err(bad("invalid sample rate code")),
        }
        let bps = match ss_code {
            0 => info.bps,
            1 => 8,
            2 => 12,
            4 => 16,
            5 => 20,
            6 => 24,
            7 => 32,
            _ => return Err(bad("reserved sample size")),
        };
        let hlen = br.byte_pos();
        if br.read(8)? as u8 != crc8(&frame[..hlen]) {
            return Err(bad("frame header CRC mismatch"));
        }
        let (nch, side) = match ch_code {
            0..=7 => (ch_code + 1, None),
            8..=10 => (2, Some(ch_code)),
            _ => return Err(bad("reserved channel assignment")),
        };
        if nch != info.channels {
            return Err(bad("channel count changes mid-stream"));
        }
        let mut chans = Vec::with_capacity(nch);
        for c in 0..nch {
            let extra_bit = match side {
                Some(8) | Some(10) => u32::from(c == 1),
                Some(9) => u32::from(c == 0),
                _ => 0,
            };
            chans.push(subframe(&mut br, block, bps + extra_bit)?);
        }
        br.align();
        let flen = br.byte_pos();
        if br.read(16)? as u16 != crc16(&frame[..flen]) {
            return Err(bad("frame CRC mismatch"));
        }
        match side {
            Some(8) => {
                for i in 0..block {
                    chans[1][i] = chans[0][i] - chans[1][i];
                }
            }
            Some(9) => {
                for i in 0..block {
                    chans[0][i] += chans[1][i];
                }
            }
            Some(10) => {
                for i in 0..block {
                    let (m, s) = (chans[0][i], chans[1][i]);
                    let m = (m << 1) | (s & 1);
                    chans[0][i] = (m + s) >> 1;
                    chans[1][i] = (m - s) >> 1;
                }
            }
            _ => {}
        }
        if interleaved.len() + block * nch > MAX_SAMPLES {
            return Err(DsmlError::resource("FLAC stream exceeds the sample limit"));
        }
        for i in 0..block {
            for ch in &chans {
                interleaved.push(ch[i]);
            }
        }
        p += flen + 2;
    }
    let scale = 1.0 / (1u64 << (info.bps - 1)) as f64;
    Ok(Audio {
        sample_rate,
        channels: info.channels as u16,
        samples: interleaved
            .iter()
            .map(|&v| (v as f64 * scale) as f32)
            .collect(),
    })
}

// ---------------------------------------------------------------- encoder

struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    fn new() -> Self {
        BitWriter {
            out: vec![],
            acc: 0,
            n: 0,
        }
    }
    fn put(&mut self, v: u64, bits: u32) {
        for i in (0..bits).rev() {
            self.acc = (self.acc << 1) | ((v >> i) & 1);
            self.n += 1;
            if self.n == 8 {
                self.out.push(self.acc as u8);
                self.acc = 0;
                self.n = 0;
            }
        }
    }
    fn signed(&mut self, v: i64, bits: u32) {
        self.put(v as u64 & ((1u64 << bits) - 1), bits);
    }
    fn align(&mut self) {
        while self.n != 0 {
            self.put(0, 1);
        }
    }
}

fn rice_bits(res: &[i64], k: u32) -> u64 {
    res.iter()
        .map(|&r| {
            let u = ((r << 1) ^ (r >> 63)) as u64;
            (u >> k) + 1 + k as u64
        })
        .sum()
}

fn best_k(res: &[i64], max_k: u32) -> u32 {
    // rice_bits is convex in k: start near log2(mean) and search a small window
    let mean = res
        .iter()
        .map(|&r| ((r << 1) ^ (r >> 63)) as u64)
        .sum::<u64>()
        / res.len().max(1) as u64;
    let guess = (64 - mean.leading_zeros()).min(max_k);
    (guess.saturating_sub(2)..=(guess + 1).min(max_k))
        .min_by_key(|&k| rice_bits(res, k))
        .unwrap_or(0)
}

/// Choose a partition order and per-partition Rice parameters; returns (bits, porder, ks).
/// `rice2` selects 5-bit parameters (needed for residuals wider than ~16 bits).
fn plan_residual(res: &[i64], block: usize, order: usize, rice2: bool) -> (u64, u32, Vec<u32>) {
    let (pbits, max_k) = if rice2 { (5, 30) } else { (4, 14) };
    let mut best = (u64::MAX, 0u32, vec![]);
    for porder in 0..=8u32 {
        let parts = 1usize << porder;
        if block % parts != 0 || (block >> porder) < order || (porder > 0 && (block >> porder) < 16)
        {
            break;
        }
        let mut bits = 2 + 4;
        let mut ks = vec![];
        let mut start = 0;
        for p in 0..parts {
            let n = (block >> porder) - if p == 0 { order } else { 0 };
            let slice = &res[start..start + n];
            let k = best_k(slice, max_k);
            bits += pbits + rice_bits(slice, k);
            ks.push(k);
            start += n;
        }
        if bits < best.0 {
            best = (bits, porder, ks);
        }
    }
    best
}

fn encode_subframe(w: &mut BitWriter, s: &[i64], bps: u32) {
    let block = s.len();
    if s.iter().all(|&v| v == s[0]) {
        w.put(0, 1);
        w.put(0, 6);
        w.put(0, 1);
        w.signed(s[0], bps);
        return;
    }
    let mut best: Option<(u64, usize, Vec<i64>, u32, Vec<u32>)> = None;
    for order in 0..=4usize.min(block.saturating_sub(1)) {
        let res: Vec<i64> = (order..block)
            .map(|i| {
                s[i] - match order {
                    0 => 0,
                    1 => s[i - 1],
                    2 => 2 * s[i - 1] - s[i - 2],
                    3 => 3 * s[i - 1] - 3 * s[i - 2] + s[i - 3],
                    _ => 4 * s[i - 1] - 6 * s[i - 2] + 4 * s[i - 3] - s[i - 4],
                }
            })
            .collect();
        let (bits, porder, ks) = plan_residual(&res, block, order, bps > 16);
        let total = bits + (order as u64) * bps as u64;
        if best.as_ref().map_or(true, |b| total < b.0) {
            best = Some((total, order, res, porder, ks));
        }
    }
    let verbatim = block as u64 * bps as u64;
    match best {
        Some((bits, order, res, porder, ks)) if bits < verbatim => {
            w.put(0, 1);
            w.put(8 + order as u64, 6);
            w.put(0, 1);
            for &v in &s[..order] {
                w.signed(v, bps);
            }
            let rice2 = bps > 16;
            w.put(u64::from(rice2), 2);
            w.put(porder as u64, 4);
            let mut start = 0;
            for (p, &k) in ks.iter().enumerate() {
                let n = (block >> porder) - if p == 0 { order } else { 0 };
                w.put(k as u64, if rice2 { 5 } else { 4 });
                for &r in &res[start..start + n] {
                    let u = ((r << 1) ^ (r >> 63)) as u64;
                    let q = u >> k;
                    for _ in 0..q {
                        w.put(0, 1);
                    }
                    w.put(1, 1);
                    w.put(u & ((1u64 << k) - 1), k);
                }
                start += n;
            }
        }
        _ => {
            w.put(0, 1);
            w.put(1, 6);
            w.put(0, 1);
            for &v in s {
                w.signed(v, bps);
            }
        }
    }
}

/// Encode interleaved audio as FLAC with `bits_per_sample` of 8, 16 or 24.
pub fn write_flac(a: &Audio, bits_per_sample: u32) -> Result<Vec<u8>> {
    if ![8, 16, 24].contains(&bits_per_sample) {
        return Err(DsmlError::param("bits_per_sample", "must be 8, 16 or 24"));
    }
    let ch = a.channels as usize;
    if ch == 0 || ch > 8 || a.samples.len() % ch != 0 {
        return Err(DsmlError::invalid(
            "FLAC needs 1-8 channels and whole frames",
        ));
    }
    if a.sample_rate == 0 || a.sample_rate >= 1 << 20 {
        return Err(DsmlError::invalid("sample rate out of range for FLAC"));
    }
    let frames = a.samples.len() / ch;
    let maxv = (1i64 << (bits_per_sample - 1)) - 1;
    let q: Vec<i64> = a
        .samples
        .iter()
        .map(|&v| {
            ((v as f64) * (maxv + 1) as f64)
                .round()
                .clamp(-(maxv + 1) as f64, maxv as f64) as i64
        })
        .collect();
    const BLOCK: usize = 4096;
    let mut out = b"fLaC".to_vec();
    let mut si = BitWriter::new();
    si.put(BLOCK.min(frames.max(16)) as u64, 16);
    si.put(BLOCK.min(frames.max(16)) as u64, 16);
    si.put(0, 24);
    si.put(0, 24);
    si.put(a.sample_rate as u64, 20);
    si.put(ch as u64 - 1, 3);
    si.put(bits_per_sample as u64 - 1, 5);
    si.put(frames as u64, 36);
    si.put(0, 64); // MD5 unknown (all zero is allowed by the format)
    si.put(0, 64);
    out.extend_from_slice(&[0x80, 0, 0, 34]);
    out.extend(si.out);
    let ss_code = match bits_per_sample {
        8 => 1,
        16 => 4,
        _ => 6,
    };
    for (fi, start) in (0..frames).step_by(BLOCK).enumerate() {
        let n = BLOCK.min(frames - start);
        let mut w = BitWriter::new();
        w.put(0b11111111111110, 14);
        w.put(0, 1);
        w.put(0, 1); // fixed blocking
        w.put(7, 4); // 16-bit block size follows
        w.put(0, 4); // sample rate from STREAMINFO
                     // stereo: pick the cheapest of independent, left/side, side/right and mid/side
        let chans: Vec<Vec<i64>> = (0..ch)
            .map(|c| (0..n).map(|i| q[(start + i) * ch + c]).collect())
            .collect();
        let mut plan: Vec<(Vec<i64>, u32)> =
            chans.iter().map(|c| (c.clone(), bits_per_sample)).collect();
        let mut assignment = ch as u64 - 1;
        if ch == 2 {
            let (l, r) = (&chans[0], &chans[1]);
            let side: Vec<i64> = l.iter().zip(r).map(|(a, b)| a - b).collect();
            let mid: Vec<i64> = l.iter().zip(r).map(|(a, b)| (a + b) >> 1).collect();
            let cost = |s: &[i64], bps: u32| {
                let mut t = BitWriter::new();
                encode_subframe(&mut t, s, bps);
                t.out.len() * 8 + t.n as usize
            };
            let (cl, cr, cs, cm) = (
                cost(l, bits_per_sample),
                cost(r, bits_per_sample),
                cost(&side, bits_per_sample + 1),
                cost(&mid, bits_per_sample),
            );
            let options = [(cl + cr, 1u64), (cl + cs, 8), (cs + cr, 9), (cm + cs, 10)];
            let best = options.iter().min_by_key(|o| o.0).expect("options").1;
            assignment = best;
            plan = match best {
                8 => vec![(l.clone(), bits_per_sample), (side, bits_per_sample + 1)],
                9 => vec![(side, bits_per_sample + 1), (r.clone(), bits_per_sample)],
                10 => vec![(mid, bits_per_sample), (side, bits_per_sample + 1)],
                _ => plan,
            };
        }
        w.put(assignment, 4);
        w.put(ss_code, 3);
        w.put(0, 1);
        // UTF-8 coded frame number
        let fnum = fi as u32;
        if fnum < 0x80 {
            w.put(fnum as u64, 8);
        } else {
            let mut bytes = vec![];
            let mut v = fnum;
            while v >= 0x40 >> bytes.len() {
                bytes.push(0x80 | (v & 0x3F) as u8);
                v >>= 6;
            }
            let lead = (0xFF00u16 >> (bytes.len() + 1)) as u8 | v as u8;
            w.put(lead as u64, 8);
            for b in bytes.iter().rev() {
                w.put(*b as u64, 8);
            }
        }
        w.put(n as u64 - 1, 16);
        let c8 = crc8(&w.out);
        w.put(c8 as u64, 8);
        for (s, bps) in &plan {
            encode_subframe(&mut w, s, *bps);
        }
        w.align();
        let c16 = crc16(&w.out);
        w.put(c16 as u64, 16);
        out.extend(w.out);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Found by fuzzing: a corrupt subframe whose predictions grow without bound is an error,
    /// not an arithmetic overflow.
    #[test]
    fn runaway_predictor_is_rejected() {
        const BLOCK: usize = 4096;
        // (type, bits after the warm-up samples): fixed order 4, and LPC order 1 with
        // precision 15, shift 0 and the largest coefficient
        for (ty, order) in [(12u64, 4usize), (32, 1)] {
            let mut w = BitWriter::new();
            w.put(0, 1);
            w.put(ty, 6);
            w.put(0, 1); // no wasted bits
            for _ in 0..order {
                w.put(32_767, 16);
            }
            if ty == 32 {
                w.put(14, 4);
                w.put(0, 5);
                w.put(16_383, 15);
            }
            w.put(0, 2); // 4-bit Rice parameters
            w.put(0, 4); // one partition
            w.put(15, 4); // escape: raw residuals
            w.put(31, 5);
            for _ in order..BLOCK {
                w.put((1 << 30) - 1, 31);
            }
            w.put(0, 7);
            let err = subframe(&mut BitReader { d: &w.out, bit: 0 }, BLOCK, 16).unwrap_err();
            assert!(err.to_string().contains("out of range"), "{err}");
        }
    }

    fn tone(sr: u32, ch: u16, n: usize) -> Audio {
        let mut r = dsml_core::Rng::new(3);
        let mut s = vec![];
        for i in 0..n {
            for c in 0..ch {
                let t = i as f64 / sr as f64;
                s.push(
                    (0.5 * (2.0 * std::f64::consts::PI * (440.0 + 110.0 * c as f64) * t).sin()
                        + 0.01 * r.normal()) as f32,
                );
            }
        }
        Audio {
            sample_rate: sr,
            channels: ch,
            samples: s,
        }
    }

    #[test]
    fn crcs_match_reference_values() {
        assert_eq!(crc8(b"123456789"), 0xF4);
        assert_eq!(crc16(b"123456789"), 0xFEE8);
    }

    #[test]
    fn lossless_roundtrip_and_compression() {
        for (ch, bps, n) in [
            (1u16, 16u32, 10_000usize),
            (2, 24, 9_000),
            (2, 8, 100),
            (3, 16, 5),
        ] {
            let a = tone(44_100, ch, n);
            let f = write_flac(&a, bps).unwrap();
            let b = read_flac(&f).unwrap();
            assert_eq!(
                (b.sample_rate, b.channels, b.samples.len()),
                (44_100, ch, a.samples.len())
            );
            let scale = (1u64 << (bps - 1)) as f64;
            for (x, y) in a.samples.iter().zip(&b.samples) {
                assert!(
                    ((*x as f64) - (*y as f64)).abs() <= 1.0 / scale + 1e-7,
                    "{x} vs {y}"
                );
            }
            // decoding is exact: re-encoding the decoded audio gives identical bytes
            assert_eq!(write_flac(&b, bps).unwrap(), f);
            if n >= 9_000 {
                let raw = n * ch as usize * bps as usize / 8;
                // the added noise (std 0.01) bounds what any lossless coder can achieve, mostly at 24 bits
                assert!(f.len() < raw * 9 / 10, "{} vs raw {raw}", f.len());
            }
        }
    }

    #[test]
    fn correlated_stereo_uses_side_coding() {
        let m = tone(22_050, 1, 6000);
        // identical channels: the side channel is constant, so stereo costs about one mono channel
        let st = Audio {
            sample_rate: 22_050,
            channels: 2,
            samples: m.samples.iter().flat_map(|&v| [v, v]).collect(),
        };
        let f = write_flac(&st, 16).unwrap();
        let mono = write_flac(&m, 16).unwrap().len();
        assert!(
            f.len() < mono * 11 / 10,
            "stereo {} vs mono {mono}",
            f.len()
        );
        let back = read_flac(&f).unwrap();
        for (x, y) in st.samples.iter().zip(&back.samples) {
            assert!((x - y).abs() <= 1.0 / 32768.0 + 1e-7);
        }
    }

    #[test]
    fn decodes_constant_side_channels_and_detects_corruption() {
        let silent = Audio {
            sample_rate: 8000,
            channels: 2,
            samples: vec![0.25; 2 * 5000],
        };
        let f = write_flac(&silent, 16).unwrap();
        assert!(
            f.len() < 200,
            "constant subframes should be tiny: {}",
            f.len()
        );
        assert_eq!(read_flac(&f).unwrap().samples, silent.samples);
        let mut bad = write_flac(&tone(16_000, 1, 3000), 16).unwrap();
        let k = bad.len() / 2;
        bad[k] ^= 0x40;
        assert!(read_flac(&bad).is_err());
        assert!(read_flac(b"fLaC").is_err());
    }
}
