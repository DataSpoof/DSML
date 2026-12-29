//! Baseline JPEG (ITU-T T.81) decoding and encoding, std-only.
//!
//! **Decoder:** baseline, extended sequential and progressive Huffman DCT (SOF0/SOF1/SOF2),
//! 8-bit samples, greyscale or three-component YCbCr (or RGB when an Adobe APP14 marker says
//! so), any chroma subsampling factors, interleaved and non-interleaved scans, spectral
//! selection and successive approximation (DC/AC first and refinement scans with EOB runs),
//! restart intervals, and 8- or 16-bit quantisation tables. Chroma is upsampled by nearest
//! neighbour. Lossless, arithmetic-coded, 12-bit and CMYK files are rejected with an
//! `Unsupported` error.
//!
//! **Encoder:** baseline, 4:4:4, the standard Annex K Huffman tables and IJG-style quality-scaled
//! quantisation tables. Greyscale for 1–2 channel images and YCbCr for 3–4 (alpha is dropped).

use crate::image::{Image, MAX_PIXELS};
use dsml_core::{simd, DsmlError, Result};

/// `ZIGZAG[k]` is the natural (row-major) index of the k-th coefficient in zig-zag order.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

fn bad(msg: &str) -> DsmlError {
    DsmlError::serialization(format!("invalid JPEG: {msg}"))
}

/// `t[u][x] = C(u)/2 · cos((2x+1)uπ/16)`, the basis functions of the 8-point DCT.
fn cos_table() -> [[f32; 8]; 8] {
    let mut t = [[0f32; 8]; 8];
    for (u, row) in t.iter_mut().enumerate() {
        for (x, v) in row.iter_mut().enumerate() {
            let c = if u == 0 {
                std::f32::consts::FRAC_1_SQRT_2
            } else {
                1.0
            };
            *v = 0.5 * c * (((2 * x + 1) * u) as f32 * std::f32::consts::PI / 16.0).cos();
        }
    }
    t
}

/// `out += a · row`.
#[inline(always)]
fn add_row(out: &mut [f32; 8], a: f32, row: &[f32; 8]) {
    for (o, r) in out.iter_mut().zip(row) {
        *o += a * r;
    }
}

/// Separable 2-D inverse DCT of the product of quantised coefficients and their quantisation steps
/// (both in natural order).
#[inline(always)]
fn idct(coef: &[i16], q: &[f32; 64], t: &[[f32; 8]; 8]) -> [[f32; 8]; 8] {
    let mut rows = [[0f32; 8]; 8];
    let mut used = [false; 8];
    for (v, (c, q)) in coef.chunks_exact(8).zip(q.chunks_exact(8)).enumerate() {
        for u in 0..8 {
            // most coefficients are zero
            if c[u] != 0 {
                used[v] = true;
                add_row(&mut rows[v], c[u] as f32 * q[u], &t[u]);
            }
        }
    }
    let mut out = [[0f32; 8]; 8];
    for v in 0..8 {
        if used[v] {
            for (out, a) in out.iter_mut().zip(&t[v]) {
                add_row(out, *a, &rows[v]);
            }
        }
    }
    out
}

/// Separable 2-D forward DCT; `out[v][u]`.
#[inline(always)]
fn fdct(px: &[[f32; 8]; 8], t: &[[f32; 8]; 8], tt: &[[f32; 8]; 8]) -> [[f32; 8]; 8] {
    let mut rows = [[0f32; 8]; 8];
    for (row, px) in rows.iter_mut().zip(px) {
        for (p, basis) in px.iter().zip(tt) {
            add_row(row, *p, basis);
        }
    }
    let mut out = [[0f32; 8]; 8];
    for (out, basis) in out.iter_mut().zip(t) {
        for (a, row) in basis.iter().zip(&rows) {
            add_row(out, *a, row);
        }
    }
    out
}

/// Rows of blocks per parallel task: all of them for small images.
fn rows_per_task(pixels: usize, rows: usize) -> usize {
    let threads = dsml_core::parallel::default_threads();
    if pixels < 1 << 18 || dsml_core::parallel::in_worker() {
        rows.max(1)
    } else {
        rows.div_ceil(2 * threads).max(1)
    }
}

#[derive(Clone)]
struct HuffTable {
    maxcode: [i32; 17],
    valptr: [i32; 17],
    mincode: [i32; 17],
    vals: Vec<u8>,
    /// For the next [`FAST_BITS`] bits: code length · 256 + value, or 0 for longer codes.
    fast: Vec<u16>,
}

/// Codes of up to this many bits are decoded with one table look-up.
const FAST_BITS: u32 = 9;

impl HuffTable {
    fn new(bits: &[u8; 16], vals: &[u8]) -> Result<HuffTable> {
        if bits.iter().map(|&b| b as usize).sum::<usize>() != vals.len() || vals.len() > 256 {
            return Err(bad("Huffman table size mismatch"));
        }
        let (mut maxcode, mut valptr, mut mincode) = ([-1i32; 17], [0i32; 17], [0i32; 17]);
        let (mut code, mut k) = (0i32, 0i32);
        for len in 1..=16 {
            let n = bits[len - 1] as i32;
            if n > 0 {
                valptr[len] = k;
                mincode[len] = code;
                code += n;
                k += n;
                maxcode[len] = code - 1;
            }
            if code > (1 << len) {
                return Err(bad("over-subscribed Huffman table"));
            }
            code <<= 1;
        }
        let mut fast = vec![0u16; 1 << FAST_BITS];
        for len in 1..=FAST_BITS as usize {
            let spare = FAST_BITS as usize - len;
            for code in mincode[len]..=maxcode[len] {
                let value = vals[(valptr[len] + code - mincode[len]) as usize];
                let start = (code as usize) << spare;
                fast[start..start + (1 << spare)].fill((len as u16) << 8 | value as u16);
            }
        }
        Ok(HuffTable {
            maxcode,
            valptr,
            mincode,
            vals: vals.to_vec(),
            fast,
        })
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    /// The lowest `nbits` bits are the next ones, first bit highest.
    buf: u64,
    nbits: u32,
    padded: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        BitReader {
            data,
            pos,
            buf: 0,
            nbits: 0,
            padded: 0,
        }
    }
    /// Top the buffer up to more than 48 bits. After the entropy-coded data (at a marker, which is
    /// not consumed) come zeros.
    #[inline(always)]
    fn refill(&mut self) -> Result<()> {
        if self.nbits <= 16 {
            if let Some(b) = self.data.get(self.pos..self.pos + 8) {
                let word = u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
                // six bytes at once, if none of them can be 0xFF (which needs care)
                let inverted = !word;
                let zero = inverted.wrapping_sub(0x0101_0101_0101_0101) & word;
                if zero & 0x8080_8080_8080_8080 == 0 {
                    self.buf = self.buf << 48 | word >> 16;
                    self.pos += 6;
                    self.nbits += 48;
                    return Ok(());
                }
            }
        }
        while self.nbits <= 48 {
            let mut byte = 0;
            match self.data.get(self.pos) {
                Some(0xFF) => match self.data.get(self.pos + 1) {
                    Some(0) => {
                        byte = 0xFF;
                        self.pos += 2;
                    }
                    _ => self.padded += 1,
                },
                Some(&b) => {
                    byte = b;
                    self.pos += 1;
                }
                None => self.padded += 1,
            }
            if self.padded > 1024 {
                return Err(bad("entropy-coded data is truncated"));
            }
            self.buf = self.buf << 8 | byte as u64;
            self.nbits += 8;
        }
        Ok(())
    }
    fn bit(&mut self) -> Result<u32> {
        Ok(self.receive(1)? as u32)
    }
    /// The next `n ≤ 16` bits.
    #[inline(always)]
    fn receive(&mut self, n: u32) -> Result<i32> {
        if self.nbits < n {
            self.refill()?;
        }
        self.nbits -= n;
        Ok((self.buf >> self.nbits) as i32 & ((1 << n) - 1))
    }
    #[inline(always)]
    fn decode(&mut self, h: &HuffTable) -> Result<u8> {
        // enough for the longest code and the 16 bits that can follow it
        if self.nbits < 32 {
            self.refill()?;
        }
        let next = (self.buf >> (self.nbits - FAST_BITS)) as usize & ((1 << FAST_BITS) - 1);
        let e = h.fast[next];
        if e != 0 {
            self.nbits -= (e >> 8) as u32;
            return Ok(e as u8);
        }
        for len in FAST_BITS + 1..=16 {
            let code = (self.buf >> (self.nbits - len)) as i32 & ((1 << len) - 1);
            let l = len as usize;
            if code <= h.maxcode[l] {
                self.nbits -= len;
                return Ok(h.vals[(h.valptr[l] + code - h.mincode[l]) as usize]);
            }
        }
        Err(bad("invalid Huffman code"))
    }
    /// Skip to the next RSTn marker and reset the bit buffer.
    fn restart(&mut self) -> Result<()> {
        self.nbits = 0;
        self.padded = 0;
        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xFF && (0xD0..=0xD7).contains(&self.data[self.pos + 1]) {
                self.pos += 2;
                return Ok(());
            }
            self.pos += 1;
        }
        Err(bad("missing restart marker"))
    }
}

#[inline(always)]
fn extend(v: i32, t: u32) -> i32 {
    if t == 0 {
        0
    } else if v < (1 << (t - 1)) {
        v - (1 << t) + 1
    } else {
        v
    }
}

struct Component {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    plane: Vec<f32>,
    pw: usize,
    ph: usize,
    pred: i32,
    /// Quantised coefficients (natural order), 64 per block.
    coefs: Vec<i16>,
    /// Quantisation steps (natural order), from the first scan of the component.
    q: Option<[f32; 64]>,
}

impl Component {
    /// Compute the samples from the coefficients.
    fn reconstruct(&mut self, t: &[[f32; 8]; 8]) {
        let (coefs, pw) = (std::mem::take(&mut self.coefs), self.pw);
        // a component without any scan stays at zero
        let Some(q) = self.q else { return };
        let task = rows_per_task(self.plane.len(), self.ph / 8);
        dsml_core::parallel::par_chunks_mut(&mut self.plane, task * 8 * pw, |i, plane| {
            simd::vectorize(|| {
                let coefs = coefs[i * task * 8 * pw..].chunks_exact(8 * pw);
                for (rows, coefs) in plane.chunks_exact_mut(8 * pw).zip(coefs) {
                    for (bx, coef) in coefs.chunks_exact(64).enumerate() {
                        let block = idct(coef, &q, t);
                        for (row, px) in rows.chunks_exact_mut(pw).zip(&block) {
                            for (o, v) in row[bx * 8..bx * 8 + 8].iter_mut().zip(px) {
                                *o = (v + 128.0).clamp(0.0, 255.0);
                            }
                        }
                    }
                }
            })
        });
    }
}

/// One scan of a progressive JPEG.
struct ProgScan<'a> {
    comps: Vec<(usize, Option<&'a HuffTable>, Option<&'a HuffTable>)>,
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
}

/// Decode one block of a progressive scan into `c.coefs`.
fn prog_block(
    r: &mut BitReader,
    c: &mut Component,
    dct: Option<&HuffTable>,
    act: Option<&HuffTable>,
    s: &ProgScan,
    block: usize,
    eobrun: &mut u32,
) -> Result<()> {
    let co = &mut c.coefs[block * 64..block * 64 + 64];
    if s.ss == 0 {
        if s.ah == 0 {
            let t = r.decode(dct.ok_or_else(|| bad("missing DC Huffman table"))?)? as u32;
            if t > 11 {
                return Err(bad("bad DC category"));
            }
            c.pred = c.pred.wrapping_add(extend(r.receive(t)?, t));
            co[0] = (c.pred << s.al) as i16;
        } else if r.bit()? == 1 {
            co[0] |= 1 << s.al;
        }
        return Ok(());
    }
    let act = act.ok_or_else(|| bad("missing AC Huffman table"))?;
    if s.ah == 0 {
        if *eobrun > 0 {
            *eobrun -= 1;
            return Ok(());
        }
        let mut k = s.ss;
        while k <= s.se {
            let rs = r.decode(act)?;
            let (run, size) = ((rs >> 4) as usize, (rs & 15) as u32);
            if size == 0 {
                if run < 15 {
                    *eobrun = (1 << run) - 1;
                    if run > 0 {
                        *eobrun += r.receive(run as u32)? as u32;
                    }
                    break;
                }
                k += 16;
                continue;
            }
            k += run;
            if k > 63 {
                return Err(bad("AC coefficient index out of range"));
            }
            co[ZIGZAG[k]] = (extend(r.receive(size)?, size) * (1 << s.al)) as i16;
            k += 1;
        }
        return Ok(());
    }
    // AC refinement (successive approximation).
    let p1 = 1i16 << s.al;
    let m1 = -1i16 << s.al;
    let mut k = s.ss;
    let refine = |r: &mut BitReader, v: &mut i16| -> Result<()> {
        if r.bit()? == 1 && *v & p1 == 0 {
            *v = v.wrapping_add(if *v >= 0 { p1 } else { m1 });
        }
        Ok(())
    };
    if *eobrun == 0 {
        while k <= s.se {
            let rs = r.decode(act)?;
            let (mut run, size) = ((rs >> 4) as i32, rs & 15);
            let mut val = 0i16;
            if size != 0 {
                val = if r.bit()? == 1 { p1 } else { m1 };
            } else if run != 15 {
                *eobrun = 1 << run;
                if run > 0 {
                    *eobrun += r.receive(run as u32)? as u32;
                }
                break;
            }
            while k <= s.se {
                let z = ZIGZAG[k];
                if co[z] != 0 {
                    refine(r, &mut co[z])?;
                } else {
                    run -= 1;
                    if run < 0 {
                        break;
                    }
                }
                k += 1;
            }
            if val != 0 {
                if k > 63 {
                    return Err(bad("AC coefficient index out of range"));
                }
                co[ZIGZAG[k]] = val;
            }
            k += 1;
        }
    }
    if *eobrun > 0 {
        while k <= s.se {
            let z = ZIGZAG[k];
            if co[z] != 0 {
                refine(r, &mut co[z])?;
            }
            k += 1;
        }
        *eobrun -= 1;
    }
    Ok(())
}

/// Decode a baseline JPEG into an [`Image`] (1 channel for greyscale, 3 for colour), samples in [0, 1].
pub fn decode_jpeg(bytes: &[u8]) -> Result<Image> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return Err(bad("missing SOI marker"));
    }
    let t = cos_table();
    let mut qt: [Option<[u16; 64]>; 4] = [None; 4];
    let mut dc: [Option<HuffTable>; 4] = [None, None, None, None];
    let mut ac: [Option<HuffTable>; 4] = [None, None, None, None];
    let mut comps: Vec<Component> = vec![];
    let (mut width, mut height) = (0usize, 0usize);
    let (mut hmax, mut vmax) = (1usize, 1usize);
    let mut restart = 0usize;
    let mut adobe_transform: Option<u8> = None;
    let mut decoded_any = false;
    let mut progressive = false;
    let mut p = 2;
    loop {
        // find the next marker (skip fill bytes)
        while p < bytes.len() && bytes[p] != 0xFF {
            p += 1;
        }
        while p < bytes.len() && bytes[p] == 0xFF {
            p += 1;
        }
        let m = *bytes.get(p).ok_or_else(|| bad("missing EOI marker"))?;
        p += 1;
        if m == 0xD9 {
            break;
        }
        if (0xD0..=0xD7).contains(&m) || m == 0x01 {
            continue;
        }
        let lb = bytes
            .get(p..p + 2)
            .ok_or_else(|| bad("truncated segment"))?;
        let len = u16::from_be_bytes([lb[0], lb[1]]) as usize;
        if len < 2 {
            return Err(bad("bad segment length"));
        }
        let seg = bytes
            .get(p + 2..p + len)
            .ok_or_else(|| bad("truncated segment"))?;
        p += len;
        match m {
            0xDB => {
                let mut q = 0;
                while q < seg.len() {
                    let (pq, tq) = (seg[q] >> 4, (seg[q] & 15) as usize);
                    q += 1;
                    if tq > 3 {
                        return Err(bad("bad quantisation table id"));
                    }
                    let mut tab = [0u16; 64];
                    for (k, v) in tab.iter_mut().enumerate() {
                        *v = if pq == 0 {
                            *seg.get(q + k).ok_or_else(|| bad("truncated DQT"))? as u16
                        } else {
                            let b = seg
                                .get(q + 2 * k..q + 2 * k + 2)
                                .ok_or_else(|| bad("truncated DQT"))?;
                            u16::from_be_bytes([b[0], b[1]])
                        };
                    }
                    q += if pq == 0 { 64 } else { 128 };
                    qt[tq] = Some(tab);
                }
            }
            0xC4 => {
                let mut q = 0;
                while q < seg.len() {
                    let (tc, th) = (seg[q] >> 4, (seg[q] & 15) as usize);
                    let bits: [u8; 16] = seg
                        .get(q + 1..q + 17)
                        .ok_or_else(|| bad("truncated DHT"))?
                        .try_into()
                        .expect("16");
                    let n: usize = bits.iter().map(|&b| b as usize).sum();
                    let vals = seg
                        .get(q + 17..q + 17 + n)
                        .ok_or_else(|| bad("truncated DHT"))?;
                    q += 17 + n;
                    if th > 3 || tc > 1 {
                        return Err(bad("bad Huffman table id"));
                    }
                    let tab = HuffTable::new(&bits, vals)?;
                    if tc == 0 {
                        dc[th] = Some(tab);
                    } else {
                        ac[th] = Some(tab);
                    }
                }
            }
            0xC0..=0xC2 => {
                progressive = m == 0xC2;
                if seg.len() < 6 || seg[0] != 8 {
                    return Err(DsmlError::unsupported(
                        "only 8-bit JPEG samples are supported",
                    ));
                }
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                let n = seg[5] as usize;
                if width == 0 || height == 0 {
                    return Err(DsmlError::unsupported("JPEG with zero size or DNL marker"));
                }
                if width * height > MAX_PIXELS {
                    return Err(DsmlError::resource("JPEG exceeds the pixel limit"));
                }
                if n != 1 && n != 3 {
                    return Err(DsmlError::unsupported(format!(
                        "JPEG with {n} components (only greyscale and YCbCr are supported)"
                    )));
                }
                if seg.len() < 6 + 3 * n {
                    return Err(bad("truncated SOF"));
                }
                for i in 0..n {
                    let c = &seg[6 + 3 * i..9 + 3 * i];
                    let (h, v) = ((c[1] >> 4) as usize, (c[1] & 15) as usize);
                    if !(1..=4).contains(&h) || !(1..=4).contains(&v) || c[2] > 3 {
                        return Err(bad("bad sampling factor or table id"));
                    }
                    comps.push(Component {
                        id: c[0],
                        h,
                        v,
                        tq: c[2] as usize,
                        plane: vec![],
                        pw: 0,
                        ph: 0,
                        pred: 0,
                        coefs: vec![],
                        q: None,
                    });
                }
                hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
                vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
                let (mcux, mcuy) = (width.div_ceil(8 * hmax), height.div_ceil(8 * vmax));
                for c in comps.iter_mut() {
                    c.pw = mcux * c.h * 8;
                    c.ph = mcuy * c.v * 8;
                    c.plane = vec![0.0; c.pw * c.ph];
                    c.coefs = vec![0; c.pw * c.ph];
                }
            }
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return Err(DsmlError::unsupported(
                    "lossless and arithmetic-coded JPEG are not supported",
                ));
            }
            0xDD => {
                if seg.len() < 2 {
                    return Err(bad("bad DRI"));
                }
                restart = u16::from_be_bytes([seg[0], seg[1]]) as usize;
            }
            0xEE => {
                if seg.len() >= 12 && &seg[..5] == b"Adobe" {
                    adobe_transform = Some(seg[11]);
                }
            }
            0xDA => {
                if comps.is_empty() {
                    return Err(bad("SOS before SOF"));
                }
                let ns = *seg.first().ok_or_else(|| bad("bad SOS"))? as usize;
                if ns == 0 || ns > 4 || seg.len() < 1 + 2 * ns + 3 {
                    return Err(bad("bad SOS"));
                }
                let mut scan = vec![];
                for i in 0..ns {
                    let (cid, tabs) = (seg[1 + 2 * i], seg[2 + 2 * i]);
                    let ci = comps
                        .iter()
                        .position(|c| c.id == cid)
                        .ok_or_else(|| bad("scan references unknown component"))?;
                    let (td, ta) = ((tabs >> 4) as usize, (tabs & 15) as usize);
                    if td > 3 || ta > 3 {
                        return Err(bad("bad table selector"));
                    }
                    let c = &mut comps[ci];
                    if c.q.is_none() {
                        let tab = qt[c.tq]
                            .as_ref()
                            .ok_or_else(|| bad("missing quantisation table"))?;
                        let mut q = [0f32; 64];
                        for (&z, &step) in ZIGZAG.iter().zip(tab) {
                            q[z] = step as f32;
                        }
                        c.q = Some(q);
                    }
                    scan.push((ci, td, ta));
                }
                if progressive {
                    let spec = &seg[1 + 2 * ns..];
                    let (ss, se) = (spec[0] as usize, spec[1] as usize);
                    let (ah, al) = ((spec[2] >> 4) as u32, (spec[2] & 15) as u32);
                    if ss > se || se > 63 || al > 13 || (ss == 0 && se != 0) || (ss > 0 && ns != 1)
                    {
                        return Err(bad("bad progressive scan parameters"));
                    }
                    let s = ProgScan {
                        comps: scan
                            .iter()
                            .map(|&(ci, td, ta)| (ci, dc[td].as_ref(), ac[ta].as_ref()))
                            .collect(),
                        ss,
                        se,
                        ah,
                        al,
                    };
                    let mut reader = BitReader::new(bytes, p);
                    for c in comps.iter_mut() {
                        c.pred = 0;
                    }
                    let mut eobrun = 0u32;
                    let mut count = 0usize;
                    let (mcux, mcuy) = (width.div_ceil(8 * hmax), height.div_ceil(8 * vmax));
                    let total = if ns == 1 {
                        let c = &comps[s.comps[0].0];
                        ((width * c.h).div_ceil(hmax)).div_ceil(8)
                            * ((height * c.v).div_ceil(vmax)).div_ceil(8)
                    } else {
                        mcux * mcuy
                    };
                    let mut after_unit = |reader: &mut BitReader,
                                          comps: &mut [Component],
                                          eobrun: &mut u32|
                     -> Result<()> {
                        count += 1;
                        if restart > 0 && count % restart == 0 && count < total {
                            reader.restart()?;
                            *eobrun = 0;
                            for c in comps.iter_mut() {
                                c.pred = 0;
                            }
                        }
                        Ok(())
                    };
                    if ns == 1 {
                        let (ci, dct, act) = s.comps[0];
                        let c = &comps[ci];
                        let bw = ((width * c.h).div_ceil(hmax)).div_ceil(8);
                        let bh = ((height * c.v).div_ceil(vmax)).div_ceil(8);
                        let stride = c.pw / 8;
                        for by in 0..bh {
                            for bx in 0..bw {
                                prog_block(
                                    &mut reader,
                                    &mut comps[ci],
                                    dct,
                                    act,
                                    &s,
                                    by * stride + bx,
                                    &mut eobrun,
                                )?;
                                after_unit(&mut reader, &mut comps, &mut eobrun)?;
                            }
                        }
                    } else {
                        for my in 0..mcuy {
                            for mx in 0..mcux {
                                for &(ci, dct, act) in &s.comps {
                                    let (h, v, stride) =
                                        (comps[ci].h, comps[ci].v, comps[ci].pw / 8);
                                    for by in 0..v {
                                        for bx in 0..h {
                                            let b = (my * v + by) * stride + mx * h + bx;
                                            prog_block(
                                                &mut reader,
                                                &mut comps[ci],
                                                dct,
                                                act,
                                                &s,
                                                b,
                                                &mut eobrun,
                                            )?;
                                        }
                                    }
                                }
                                after_unit(&mut reader, &mut comps, &mut eobrun)?;
                            }
                        }
                    }
                    p = reader.pos;
                    decoded_any = true;
                    continue;
                }
                // entropy-coded segment runs until the next non-RST marker
                let mut reader = BitReader::new(bytes, p);
                for c in comps.iter_mut() {
                    c.pred = 0;
                }
                let decode_block = |reader: &mut BitReader,
                                    c: &mut Component,
                                    td: usize,
                                    ta: usize,
                                    bx: usize,
                                    by: usize|
                 -> Result<()> {
                    let dct = dc[td]
                        .as_ref()
                        .ok_or_else(|| bad("missing DC Huffman table"))?;
                    let act = ac[ta]
                        .as_ref()
                        .ok_or_else(|| bad("missing AC Huffman table"))?;
                    let at = (by * (c.pw / 8) + bx) * 64;
                    let coef = &mut c.coefs[at..at + 64];
                    coef.fill(0);
                    let tcat = reader.decode(dct)? as u32;
                    if tcat > 11 {
                        return Err(bad("bad DC category"));
                    }
                    let diff = extend(reader.receive(tcat)?, tcat);
                    c.pred = c.pred.wrapping_add(diff);
                    coef[0] = c.pred as i16;
                    let mut k = 1;
                    while k < 64 {
                        let rs = reader.decode(act)?;
                        let (r, s) = ((rs >> 4) as usize, (rs & 15) as u32);
                        if s == 0 {
                            if r == 15 {
                                k += 16;
                                continue;
                            }
                            break;
                        }
                        k += r;
                        if k > 63 {
                            return Err(bad("AC coefficient index out of range"));
                        }
                        coef[ZIGZAG[k]] = extend(reader.receive(s)?, s) as i16;
                        k += 1;
                    }
                    Ok(())
                };
                let mut mcu_count = 0usize;
                let mut maybe_restart =
                    |reader: &mut BitReader, comps: &mut [Component], total: usize| -> Result<()> {
                        mcu_count += 1;
                        if restart > 0 && mcu_count % restart == 0 && mcu_count < total {
                            reader.restart()?;
                            for c in comps.iter_mut() {
                                c.pred = 0;
                            }
                        }
                        Ok(())
                    };
                if ns == 1 {
                    let (ci, td, ta) = scan[0];
                    let (cw, chh) = (
                        (width * comps[ci].h).div_ceil(hmax),
                        (height * comps[ci].v).div_ceil(vmax),
                    );
                    let (bw, bh) = (cw.div_ceil(8), chh.div_ceil(8));
                    for by in 0..bh {
                        for bx in 0..bw {
                            decode_block(&mut reader, &mut comps[ci], td, ta, bx, by)?;
                            maybe_restart(&mut reader, &mut comps, bw * bh)?;
                        }
                    }
                } else {
                    let (mcux, mcuy) = (width.div_ceil(8 * hmax), height.div_ceil(8 * vmax));
                    for my in 0..mcuy {
                        for mx in 0..mcux {
                            for &(ci, td, ta) in &scan {
                                let (h, v) = (comps[ci].h, comps[ci].v);
                                for by in 0..v {
                                    for bx in 0..h {
                                        decode_block(
                                            &mut reader,
                                            &mut comps[ci],
                                            td,
                                            ta,
                                            mx * h + bx,
                                            my * v + by,
                                        )?;
                                    }
                                }
                            }
                            maybe_restart(&mut reader, &mut comps, mcux * mcuy)?;
                        }
                    }
                }
                p = reader.pos;
                decoded_any = true;
            }
            _ => {} // APPn, COM and others are skipped
        }
    }
    if !decoded_any {
        return Err(bad("no image data"));
    }
    for c in &mut comps {
        c.reconstruct(&t);
    }
    let colour = comps.len() == 3;
    let channels = if colour { 3 } else { 1 };
    let rgb = adobe_transform == Some(0);
    let mut data = vec![0.0f32; width * height * channels];
    let task = rows_per_task(width * height, height);
    dsml_core::parallel::par_chunks_mut(&mut data, task * width * channels, |i, out| {
        // one row of every component at full resolution
        let mut full = vec![vec![0.0f32; width]; comps.len()];
        for (r, out) in out.chunks_exact_mut(width * channels).enumerate() {
            let y = i * task + r;
            for (row, c) in full.iter_mut().zip(&comps) {
                let line = &c.plane[(y * c.v / vmax) * c.pw..][..c.pw];
                if c.h == hmax {
                    row.copy_from_slice(&line[..width]);
                } else {
                    for (x, o) in row.iter_mut().enumerate() {
                        *o = line[x * c.h / hmax];
                    }
                }
            }
            if !colour {
                out.iter_mut()
                    .zip(&full[0])
                    .for_each(|(o, v)| *o = v / 255.0);
                continue;
            }
            simd::vectorize(|| {
                let level = |v: f32| (v.clamp(0.0, 255.0) + 0.5).floor() / 255.0;
                let samples = full[0].iter().zip(&full[1]).zip(&full[2]);
                for (o, ((&a, &b), &c)) in out.chunks_exact_mut(3).zip(samples) {
                    let (r, g, bl) = if rgb {
                        (a, b, c)
                    } else {
                        (
                            a + 1.402 * (c - 128.0),
                            a - 0.344_136 * (b - 128.0) - 0.714_136 * (c - 128.0),
                            a + 1.772 * (b - 128.0),
                        )
                    };
                    o[0] = level(r);
                    o[1] = level(g);
                    o[2] = level(bl);
                }
            });
        }
    });
    Image::from_data(width, height, channels, data)
}

// ---------------------------------------------------------------- encoder

const LUMA_Q: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];
const CHROMA_Q: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];
const DC_LUMA_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const DC_CHROMA_BITS: [u8; 16] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];
const DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const AC_LUMA_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d];
const AC_LUMA_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];
const AC_CHROMA_BITS: [u8; 16] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
const AC_CHROMA_VALS: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
];

/// Code table for encoding: (code, length) indexed by symbol.
fn encode_table(bits: &[u8; 16], vals: &[u8]) -> [(u16, u8); 256] {
    let mut t = [(0u16, 0u8); 256];
    let (mut code, mut k) = (0u16, 0usize);
    for len in 1..=16u8 {
        for _ in 0..bits[len as usize - 1] {
            t[vals[k] as usize] = (code, len);
            code += 1;
            k += 1;
        }
        code <<= 1;
    }
    t
}

struct BitWriter {
    out: Vec<u8>,
    /// The lowest `nbits` bits are not written yet.
    buf: u64,
    nbits: u32,
}

impl BitWriter {
    /// Append the lowest `n ≤ 16` bits of `v`.
    #[inline(always)]
    fn put(&mut self, v: u32, n: u32) {
        self.buf = self.buf << n | v as u64;
        self.nbits += n;
        if self.nbits >= 32 {
            self.write_bytes();
        }
    }
    fn write_bytes(&mut self) {
        while self.nbits >= 8 {
            self.nbits -= 8;
            let b = (self.buf >> self.nbits) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0);
            }
        }
    }
    fn flush(&mut self) {
        // fill the last byte with ones
        while self.nbits % 8 != 0 {
            self.put(1, 1);
        }
        self.write_bytes();
    }
}

fn category(v: i32) -> u32 {
    32 - v.unsigned_abs().leading_zeros()
}

fn put_value(w: &mut BitWriter, v: i32, s: u32) {
    let bits = if v < 0 { (v - 1) as u32 } else { v as u32 };
    w.put(bits & ((1 << s) - 1), s);
}

fn scaled_q(base: &[u8; 64], quality: u8) -> [u16; 64] {
    let q = quality.clamp(1, 100) as u32;
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let mut out = [0u16; 64];
    for (k, o) in out.iter_mut().enumerate() {
        *o = ((base[ZIGZAG[k]] as u32 * scale + 50) / 100).clamp(1, 255) as u16;
        // zig-zag order
    }
    out
}

/// Encode an image as a baseline JPEG with `quality` in 1..=100 (higher is better and larger).
pub fn encode_jpeg(img: &Image, quality: u8) -> Result<Vec<u8>> {
    if img.width == 0 || img.height == 0 || img.width > 65535 || img.height > 65535 {
        return Err(DsmlError::invalid("JPEG dimensions must be in 1..=65535"));
    }
    if img.channels == 0 || img.channels > 4 {
        return Err(DsmlError::invalid(format!(
            "JPEG encoder supports 1-4 channels, got {}",
            img.channels
        )));
    }
    let colour = img.channels >= 3;
    let nc = if colour { 3 } else { 1 };
    let (w, h) = (img.width, img.height);
    let qtabs = [scaled_q(&LUMA_Q, quality), scaled_q(&CHROMA_Q, quality)];
    let dc_t = [
        encode_table(&DC_LUMA_BITS, &DC_VALS),
        encode_table(&DC_CHROMA_BITS, &DC_VALS),
    ];
    let ac_t = [
        encode_table(&AC_LUMA_BITS, &AC_LUMA_VALS),
        encode_table(&AC_CHROMA_BITS, &AC_CHROMA_VALS),
    ];

    let mut out = vec![0xFF, 0xD8];
    // JFIF APP0
    out.extend_from_slice(&[
        0xFF, 0xE0, 0, 16, b'J', b'F', b'I', b'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0,
    ]);
    for (id, q) in qtabs.iter().enumerate().take(if colour { 2 } else { 1 }) {
        out.extend_from_slice(&[0xFF, 0xDB, 0, 67, id as u8]);
        out.extend(q.iter().map(|&v| v as u8));
    }
    out.extend_from_slice(&[0xFF, 0xC0, 0, (8 + 3 * nc) as u8, 8]);
    out.extend_from_slice(&(h as u16).to_be_bytes());
    out.extend_from_slice(&(w as u16).to_be_bytes());
    out.push(nc as u8);
    for c in 0..nc {
        out.extend_from_slice(&[c as u8 + 1, 0x11, if c == 0 { 0 } else { 1 }]);
    }
    let tables: [(u8, &[u8; 16], &[u8]); 4] = [
        (0x00, &DC_LUMA_BITS, &DC_VALS),
        (0x10, &AC_LUMA_BITS, &AC_LUMA_VALS),
        (0x01, &DC_CHROMA_BITS, &DC_VALS),
        (0x11, &AC_CHROMA_BITS, &AC_CHROMA_VALS),
    ];
    for (class, bits, vals) in tables.iter().take(if colour { 4 } else { 2 }) {
        out.extend_from_slice(&[0xFF, 0xC4]);
        out.extend_from_slice(&((19 + vals.len()) as u16).to_be_bytes());
        out.push(*class);
        out.extend_from_slice(*bits);
        out.extend_from_slice(vals);
    }
    out.extend_from_slice(&[0xFF, 0xDA, 0, (6 + 2 * nc) as u8, nc as u8]);
    for c in 0..nc {
        out.extend_from_slice(&[c as u8 + 1, if c == 0 { 0x00 } else { 0x11 }]);
    }
    out.extend_from_slice(&[0, 63, 0]);

    let t = cos_table();
    let mut wr = BitWriter {
        out: Vec::new(),
        buf: 0,
        nbits: 0,
    };
    let mut pred = [0i32; 3];
    // quantised coefficients in zig-zag order, nc blocks for every 8×8 square
    let (bw, bh) = (w.div_ceil(8), h.div_ceil(8));
    let mut coefs = vec![0i16; bw * bh * nc * 64];
    let task = rows_per_task(w * h, bh);
    let mut tt = [[0f32; 8]; 8];
    for (x, row) in tt.iter_mut().enumerate() {
        *row = std::array::from_fn(|u| t[u][x]);
    }
    let steps = [0, 1].map(|i| {
        let mut q = [[0f32; 8]; 8];
        for (&z, &step) in ZIGZAG.iter().zip(&qtabs[i]) {
            q[z / 8][z % 8] = step as f32;
        }
        q
    });
    let row_len = bw * nc * 64;
    dsml_core::parallel::par_chunks_mut(&mut coefs, task * row_len, |i, coefs| {
        simd::vectorize(|| {
            let level = |v: f32| (if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }) * 255.0;
            for (r, coefs) in coefs.chunks_exact_mut(row_len).enumerate() {
                let by = i * task + r;
                for (bx, coefs) in coefs.chunks_exact_mut(nc * 64).enumerate() {
                    let mut px = [[[0f32; 8]; 8]; 3];
                    for y in 0..8 {
                        let row = &img.data[(by * 8 + y).min(h - 1) * w * img.channels..];
                        for x in 0..8 {
                            let p = &row[(bx * 8 + x).min(w - 1) * img.channels..];
                            if !colour {
                                px[0][y][x] = level(p[0]) - 128.0;
                                continue;
                            }
                            let (r, g, b) = (level(p[0]), level(p[1]), level(p[2]));
                            px[0][y][x] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0;
                            px[1][y][x] = -0.168_736 * r - 0.331_264 * g + 0.5 * b;
                            px[2][y][x] = 0.5 * r - 0.418_688 * g - 0.081_312 * b;
                        }
                    }
                    for (c, zz) in coefs.chunks_exact_mut(64).enumerate() {
                        let mut d = fdct(&px[c], &t, &tt);
                        for (d, q) in d.iter_mut().zip(&steps[usize::from(c > 0)]) {
                            for (d, q) in d.iter_mut().zip(q) {
                                let v = *d / q;
                                *d = v + 0.5f32.copysign(v);
                            }
                        }
                        for (zz, &z) in zz.iter_mut().zip(&ZIGZAG) {
                            *zz = d[z / 8][z % 8] as i16;
                        }
                    }
                }
            }
        })
    });
    for blocks in coefs.chunks_exact(nc * 64) {
        for (c, (p, zz)) in pred.iter_mut().zip(blocks.chunks_exact(64)).enumerate() {
            let ti = usize::from(c > 0);
            let mut block = [0i32; 64];
            block.iter_mut().zip(zz).for_each(|(b, v)| *b = *v as i32);
            let zz = block;
            let diff = zz[0] - *p;
            *p = zz[0];
            let s = category(diff);
            let (code, len) = dc_t[ti][s as usize];
            wr.put(code as u32, len as u32);
            put_value(&mut wr, diff, s);
            let mut run = 0;
            for &v in &zz[1..] {
                if v == 0 {
                    run += 1;
                    continue;
                }
                while run > 15 {
                    let (code, len) = ac_t[ti][0xF0];
                    wr.put(code as u32, len as u32);
                    run -= 16;
                }
                let s = category(v);
                let (code, len) = ac_t[ti][(run << 4 | s) as usize];
                wr.put(code as u32, len as u32);
                put_value(&mut wr, v, s);
                run = 0;
            }
            if run > 0 {
                let (code, len) = ac_t[ti][0x00];
                wr.put(code as u32, len as u32);
            }
        }
    }
    wr.flush();
    out.extend(wr.out);
    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn psnr(a: &Image, b: &Image) -> f64 {
        let mse = a
            .data
            .iter()
            .zip(&b.data)
            .map(|(x, y)| ((x - y) as f64).powi(2))
            .sum::<f64>()
            / a.data.len() as f64;
        10.0 * (1.0 / mse).log10()
    }

    fn smooth(w: usize, h: usize, c: usize) -> Image {
        Image::from_fn(w, h, c, |x, y, ch| {
            0.5 + 0.4 * ((x as f32 * 0.15 + ch as f32).sin() * (y as f32 * 0.11).cos())
        })
    }

    #[test]
    fn standard_ac_tables_cover_every_symbol() {
        for vals in [&AC_LUMA_VALS, &AC_CHROMA_VALS] {
            let mut seen = std::collections::BTreeSet::new();
            for &v in vals.iter() {
                assert!(seen.insert(v), "duplicate symbol {v:#x}");
            }
            for r in 0..16u8 {
                for s in 1..=10u8 {
                    assert!(seen.contains(&(r << 4 | s)));
                }
            }
            assert!(seen.contains(&0x00) && seen.contains(&0xF0));
        }
    }

    #[test]
    fn colour_and_grey_roundtrip_with_high_psnr() {
        for c in [1, 3] {
            let img = smooth(45, 29, c);
            let back = decode_jpeg(&encode_jpeg(&img, 92).unwrap()).unwrap();
            assert_eq!((back.width, back.height, back.channels), (45, 29, c));
            let p = psnr(&img, &back);
            assert!(p > 35.0, "channels {c}: PSNR {p}");
        }
        // lower quality: smaller file, lower but sane PSNR
        let img = smooth(64, 64, 3);
        let (hi, lo) = (
            encode_jpeg(&img, 95).unwrap(),
            encode_jpeg(&img, 30).unwrap(),
        );
        assert!(lo.len() < hi.len());
        assert!(psnr(&img, &decode_jpeg(&lo).unwrap()) > 25.0);
    }

    #[test]
    fn decodes_pillow_files_with_subsampling_restarts_and_optimised_tables() {
        // fixtures written by Pillow 12 from the same 21x14 sine pattern as `smooth`
        // (see tests/fixtures): 4:2:0 + restart interval, 4:2:2 + optimised Huffman tables, greyscale
        let reference = Image::from_fn(21, 14, 3, |x, y, c| {
            (255.0 * (0.5 + 0.4 * (x as f32 * 0.15 + c as f32).sin() * (y as f32 * 0.11).cos()))
                .floor()
                / 255.0
        });
        for (bytes, min_psnr) in [
            (&include_bytes!("../tests/fixtures/s420_rst.jpg")[..], 28.0),
            (&include_bytes!("../tests/fixtures/s422_opt.jpg")[..], 28.0),
        ] {
            let img = decode_jpeg(bytes).unwrap();
            assert_eq!((img.width, img.height, img.channels), (21, 14, 3));
            let p = psnr(&reference, &img);
            assert!(p > min_psnr, "PSNR {p}");
        }
        let grey = decode_jpeg(include_bytes!("../tests/fixtures/grey.jpg")).unwrap();
        assert_eq!(grey.channels, 1);
        let want = reference.to_grayscale();
        assert!(
            psnr(&want, &grey) > 30.0,
            "grey PSNR {}",
            psnr(&want, &grey)
        );
    }

    #[test]
    fn rejects_truncated_progressive_and_garbage() {
        assert!(
            decode_jpeg(&[0xFF, 0xD8, 0xFF, 0xC2, 0, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]).is_err()
        );
        assert!(decode_jpeg(b"not a jpeg").is_err());
        let mut f = encode_jpeg(&smooth(16, 16, 3), 80).unwrap();
        f.truncate(f.len() / 2);
        // truncated data either errors or decodes to padded garbage, but must not panic
        let _ = decode_jpeg(&f);
    }
}
