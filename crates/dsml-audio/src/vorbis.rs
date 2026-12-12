//! Ogg Vorbis decoder (Vorbis I specification), std-only and safe.
//!
//! * Ogg framing: pages are CRC-32 checked and packets are reassembled across pages; the first
//!   logical bitstream is decoded (chained or multiplexed streams beyond it are ignored).
//! * Identification, comment and setup headers: codebooks (ordered and sparse length coding, VQ
//!   lookup types 1 and 2), floor type 1, residue types 0, 1 and 2, mappings with any number of
//!   submaps and square-polar channel coupling, and modes with short/long blocks.
//! * Audio packets: floor curve synthesis, residue decoding, inverse coupling, an FFT-based
//!   inverse MDCT, the Vorbis power-sine window and overlap-add.
//! * Granule positions trim the start and end, so the output length matches the encoder's.
//!
//! Floor type 0 (LSP floors, not produced by any encoder since libvorbis 1.0 betas) is rejected
//! with an "unsupported" error.
//!
//! All reads are bounds-checked; malformed input yields an error, never a panic. Codebook sizes
//! and decoded sample counts are capped.

use crate::spectral::{fft_in_place, C};
use crate::wav::Audio;
use dsml_core::{DsmlError, Result};

/// Maximum number of decoded samples (all channels) accepted.
pub const MAX_SAMPLES: usize = 1_000_000_000;
/// Maximum number of floats in one codebook's VQ table.
const MAX_VQ_VALUES: usize = 1 << 24;

fn bad(msg: &str) -> DsmlError {
    DsmlError::serialization(format!("invalid Ogg Vorbis: {msg}"))
}

// ----- Ogg framing -----

fn crc32_ogg(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in data {
        crc ^= (b as u32) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04c1_1db7
            } else {
                crc << 1
            };
        }
    }
    crc
}

struct Packet {
    data: Vec<u8>,
    /// Granule position of the page on which this packet ends, when it is the last packet
    /// completed on that page.
    granule: Option<i64>,
}

fn ogg_packets(b: &[u8]) -> Result<Vec<Packet>> {
    let mut p = 0usize;
    let mut serial: Option<u32> = None;
    let mut packets = Vec::new();
    let mut cur: Vec<u8> = Vec::new();
    while p + 27 <= b.len() {
        if &b[p..p + 4] != b"OggS" {
            // Resynchronise on the next capture pattern.
            match b[p + 1..].windows(4).position(|w| w == b"OggS") {
                Some(k) => {
                    p += 1 + k;
                    continue;
                }
                None => break,
            }
        }
        if b[p + 4] != 0 {
            return Err(bad("unsupported Ogg version"));
        }
        let header_type = b[p + 5];
        let granule = i64::from_le_bytes(b[p + 6..p + 14].try_into().unwrap());
        let sn = u32::from_le_bytes(b[p + 14..p + 18].try_into().unwrap());
        let crc = u32::from_le_bytes(b[p + 22..p + 26].try_into().unwrap());
        let nseg = b[p + 26] as usize;
        let seg_end = p + 27 + nseg;
        if seg_end > b.len() {
            break;
        }
        let lacing = &b[p + 27..seg_end];
        let body_len: usize = lacing.iter().map(|&x| x as usize).sum();
        if seg_end + body_len > b.len() {
            break;
        }
        let mut page = b[p..seg_end + body_len].to_vec();
        page[22..26].fill(0);
        if crc32_ogg(&page) != crc {
            return Err(bad("page CRC mismatch"));
        }
        match serial {
            None => serial = Some(sn),
            Some(s) if s != sn => {
                p = seg_end + body_len;
                continue;
            }
            _ => {}
        }
        if header_type & 1 == 0 && !cur.is_empty() {
            // A continued packet was expected but this page does not continue it.
            cur.clear();
        }
        let mut q = seg_end;
        let mut last_complete: Option<usize> = None;
        for &l in lacing {
            cur.extend_from_slice(&b[q..q + l as usize]);
            q += l as usize;
            if l < 255 {
                packets.push(Packet {
                    data: std::mem::take(&mut cur),
                    granule: None,
                });
                last_complete = Some(packets.len() - 1);
            }
        }
        if let Some(i) = last_complete {
            if granule != -1 {
                packets[i].granule = Some(granule);
            }
        }
        p = seg_end + body_len;
        if header_type & 4 != 0 {
            break; // end of stream
        }
    }
    if serial.is_none() {
        return Err(bad("no Ogg pages found"));
    }
    Ok(packets)
}

// ----- bit reader (LSB first) -----

struct Br<'a> {
    d: &'a [u8],
    pos: usize,
}

impl<'a> Br<'a> {
    fn new(d: &'a [u8]) -> Self {
        Br { d, pos: 0 }
    }
    fn read(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if self.pos + n as usize > self.d.len() * 8 {
            self.pos = self.d.len() * 8 + 1;
            return None;
        }
        let mut v = 0u64;
        for i in 0..n as usize {
            let p = self.pos + i;
            v |= (((self.d[p >> 3] >> (p & 7)) & 1) as u64) << i;
        }
        self.pos += n as usize;
        Some(v as u32)
    }
    fn bit(&mut self) -> Option<bool> {
        self.read(1).map(|b| b == 1)
    }
}

fn ilog(x: u32) -> u32 {
    32 - x.leading_zeros()
}

fn float32_unpack(x: u32) -> f32 {
    let mantissa = (x & 0x1f_ffff) as f64;
    let exponent = ((x & 0x7fe0_0000) >> 21) as i32;
    let v = mantissa * 2f64.powi(exponent - 788);
    (if x & 0x8000_0000 != 0 { -v } else { v }) as f32
}

fn lookup1_values(entries: u32, dims: u32) -> u32 {
    if dims == 0 {
        return 0;
    }
    let mut r = (entries as f64).powf(1.0 / dims as f64).floor() as u64;
    let pow = |r: u64| -> u128 { (r as u128).pow(dims) };
    while r > 0 && pow(r) > entries as u128 {
        r -= 1;
    }
    while pow(r + 1) <= entries as u128 {
        r += 1;
    }
    r as u32
}

// ----- codebooks -----

struct Codebook {
    dims: usize,
    /// Huffman tree: `nodes[i] = [child0, child1]`; positive = node index, negative =
    /// `-(entry + 1)`, 0 = no codeword.
    nodes: Vec<[i32; 2]>,
    /// VQ vectors, `entries * dims` values (empty when the book has no lookup).
    vq: Vec<f32>,
}

impl Codebook {
    fn read(r: &mut Br) -> Result<Codebook> {
        let eof = || bad("truncated codebook");
        if r.read(24).ok_or_else(eof)? != 0x564342 {
            return Err(bad("codebook sync pattern"));
        }
        let dims = r.read(16).ok_or_else(eof)? as usize;
        let entries = r.read(24).ok_or_else(eof)? as usize;
        let ordered = r.bit().ok_or_else(eof)?;
        let mut lens = vec![0u8; entries];
        if !ordered {
            let sparse = r.bit().ok_or_else(eof)?;
            for l in lens.iter_mut() {
                if !sparse || r.bit().ok_or_else(eof)? {
                    *l = r.read(5).ok_or_else(eof)? as u8 + 1;
                }
            }
        } else {
            let mut cur = 0usize;
            let mut len = r.read(5).ok_or_else(eof)? + 1;
            while cur < entries {
                let num = r.read(ilog((entries - cur) as u32)).ok_or_else(eof)? as usize;
                if cur + num > entries || len > 32 {
                    return Err(bad("ordered codebook lengths overflow"));
                }
                lens[cur..cur + num].fill(len as u8);
                cur += num;
                len += 1;
            }
        }
        let lookup = r.read(4).ok_or_else(eof)?;
        let mut vq = Vec::new();
        match lookup {
            0 => {}
            1 | 2 => {
                let min = float32_unpack(r.read(32).ok_or_else(eof)?);
                let delta = float32_unpack(r.read(32).ok_or_else(eof)?);
                let value_bits = r.read(4).ok_or_else(eof)? + 1;
                let seq = r.bit().ok_or_else(eof)?;
                let nvals = if lookup == 1 {
                    lookup1_values(entries as u32, dims as u32) as usize
                } else {
                    entries
                        .checked_mul(dims)
                        .ok_or_else(|| bad("codebook too large"))?
                };
                if nvals > MAX_VQ_VALUES || entries.saturating_mul(dims) > MAX_VQ_VALUES {
                    return Err(DsmlError::resource("Ogg Vorbis: codebook too large"));
                }
                let mut mult = Vec::with_capacity(nvals);
                for _ in 0..nvals {
                    mult.push(r.read(value_bits).ok_or_else(eof)? as f32);
                }
                vq = vec![0f32; entries * dims];
                for e in 0..entries {
                    let mut last = 0f32;
                    let mut div = 1usize;
                    for i in 0..dims {
                        let off = if lookup == 1 {
                            if nvals == 0 {
                                return Err(bad("empty VQ lookup"));
                            }
                            let o = (e / div) % nvals;
                            div = div.saturating_mul(nvals);
                            o
                        } else {
                            e * dims + i
                        };
                        let v = mult[off] * delta + min + last;
                        if seq {
                            last = v;
                        }
                        vq[e * dims + i] = v;
                    }
                }
            }
            _ => return Err(bad("codebook lookup type")),
        }
        let nodes = build_tree(&lens)?;
        Ok(Codebook { dims, nodes, vq })
    }

    fn decode(&self, r: &mut Br) -> Option<usize> {
        let mut n = 0usize;
        loop {
            let b = r.read(1)? as usize;
            let next = *self.nodes.get(n)?.get(b)?;
            if next < 0 {
                return Some((-next - 1) as usize);
            }
            if next == 0 {
                return None;
            }
            n = next as usize;
        }
    }

    fn decode_vq(&self, r: &mut Br) -> Option<&[f32]> {
        let e = self.decode(r)?;
        self.vq.get(e * self.dims..(e + 1) * self.dims)
    }
}

/// Assign codewords per the Vorbis I specification (section 3.2.1) and build a decode tree.
fn build_tree(lens: &[u8]) -> Result<Vec<[i32; 2]>> {
    let mut nodes: Vec<[i32; 2]> = vec![[0, 0]];
    let mut insert = |code: u32, len: u8, entry: usize| -> Result<()> {
        let mut n = 0usize;
        for j in 0..len {
            let b = ((code >> (31 - j as u32)) & 1) as usize;
            if j == len - 1 {
                if nodes[n][b] != 0 {
                    return Err(bad("codebook is over-specified"));
                }
                nodes[n][b] = -(entry as i32) - 1;
            } else {
                let next = nodes[n][b];
                if next < 0 {
                    return Err(bad("codebook is over-specified"));
                }
                if next == 0 {
                    nodes.push([0, 0]);
                    let idx = (nodes.len() - 1) as i32;
                    nodes[n][b] = idx;
                    n = idx as usize;
                } else {
                    n = next as usize;
                }
            }
        }
        Ok(())
    };
    let mut available = [0u32; 33];
    let Some(first) = lens.iter().position(|&l| l > 0) else {
        return Ok(nodes);
    };
    let l0 = lens[first];
    insert(0, l0, first)?;
    for i in 1..=l0 as usize {
        available[i] = 1u32.checked_shl(32 - i as u32).unwrap_or(0);
    }
    for (i, &len) in lens.iter().enumerate().skip(first + 1) {
        if len == 0 {
            continue;
        }
        let mut z = len as usize;
        while z > 0 && available[z] == 0 {
            z -= 1;
        }
        if z == 0 {
            return Err(bad("codebook is over-specified"));
        }
        let res = available[z];
        available[z] = 0;
        insert(res, len, i)?;
        if z != len as usize {
            for y in (z + 1..=len as usize).rev() {
                available[y] = res.wrapping_add(1u32.checked_shl(32 - y as u32).unwrap_or(0));
            }
        }
    }
    Ok(nodes)
}

// ----- floors -----

struct Floor1 {
    partition_class: Vec<usize>,
    class_dims: Vec<usize>,
    class_subclasses: Vec<u32>,
    class_masterbook: Vec<usize>,
    subclass_books: Vec<Vec<i32>>,
    multiplier: u32,
    xs: Vec<u32>,
    /// Indices of `xs` in increasing X order.
    sorted: Vec<usize>,
    low: Vec<usize>,
    high: Vec<usize>,
}

impl Floor1 {
    fn read(r: &mut Br, nbooks: usize) -> Result<Floor1> {
        let eof = || bad("truncated floor");
        let partitions = r.read(5).ok_or_else(eof)? as usize;
        let mut partition_class = Vec::with_capacity(partitions);
        for _ in 0..partitions {
            partition_class.push(r.read(4).ok_or_else(eof)? as usize);
        }
        let nclasses = partition_class.iter().max().map(|m| m + 1).unwrap_or(0);
        let mut class_dims = vec![0; nclasses];
        let mut class_subclasses = vec![0; nclasses];
        let mut class_masterbook = vec![0; nclasses];
        let mut subclass_books = vec![Vec::new(); nclasses];
        for c in 0..nclasses {
            class_dims[c] = r.read(3).ok_or_else(eof)? as usize + 1;
            class_subclasses[c] = r.read(2).ok_or_else(eof)?;
            if class_subclasses[c] != 0 {
                class_masterbook[c] = r.read(8).ok_or_else(eof)? as usize;
                if class_masterbook[c] >= nbooks {
                    return Err(bad("floor masterbook index"));
                }
            }
            for _ in 0..(1 << class_subclasses[c]) {
                let b = r.read(8).ok_or_else(eof)? as i32 - 1;
                if b >= nbooks as i32 {
                    return Err(bad("floor subclass book index"));
                }
                subclass_books[c].push(b);
            }
        }
        let multiplier = r.read(2).ok_or_else(eof)? + 1;
        let rangebits = r.read(4).ok_or_else(eof)?;
        let mut xs = vec![0u32, 1u32 << rangebits];
        for &c in &partition_class {
            for _ in 0..class_dims[c] {
                xs.push(r.read(rangebits).ok_or_else(eof)?);
            }
        }
        if xs.len() > 65 {
            return Err(bad("too many floor points"));
        }
        let mut sorted: Vec<usize> = (0..xs.len()).collect();
        sorted.sort_by_key(|&i| xs[i]);
        for w in sorted.windows(2) {
            if xs[w[0]] == xs[w[1]] {
                return Err(bad("duplicate floor X values"));
            }
        }
        let mut low = vec![0; xs.len()];
        let mut high = vec![0; xs.len()];
        for i in 2..xs.len() {
            let (mut lo, mut hi) = (0usize, 1usize);
            let mut lx = 0u32;
            let mut hx = u32::MAX;
            for j in 0..i {
                if xs[j] < xs[i] && xs[j] >= lx {
                    lx = xs[j];
                    lo = j;
                }
                if xs[j] > xs[i] && xs[j] < hx {
                    hx = xs[j];
                    hi = j;
                }
            }
            low[i] = lo;
            high[i] = hi;
        }
        Ok(Floor1 {
            partition_class,
            class_dims,
            class_subclasses,
            class_masterbook,
            subclass_books,
            multiplier,
            xs,
            sorted,
            low,
            high,
        })
    }

    /// Decode the floor's Y values; `None` means "channel unused" (including end of packet).
    fn decode(&self, r: &mut Br, books: &[Codebook]) -> Option<Vec<i32>> {
        if !r.bit()? {
            return None;
        }
        let range = [256u32, 128, 86, 64][self.multiplier as usize - 1];
        let bits = ilog(range - 1);
        let mut y = Vec::with_capacity(self.xs.len());
        y.push(r.read(bits)? as i32);
        y.push(r.read(bits)? as i32);
        for &c in &self.partition_class {
            let cdim = self.class_dims[c];
            let cbits = self.class_subclasses[c];
            let csub = (1u32 << cbits) - 1;
            let mut cval = 0u32;
            if cbits > 0 {
                cval = books[self.class_masterbook[c]].decode(r)? as u32;
            }
            for _ in 0..cdim {
                let book = self.subclass_books[c][(cval & csub) as usize];
                cval >>= cbits;
                y.push(if book >= 0 {
                    books[book as usize].decode(r)? as i32
                } else {
                    0
                });
            }
        }
        Some(y)
    }

    fn render(&self, y: &[i32], n2: usize, out: &mut [f32]) {
        let range = [256i32, 128, 86, 64][self.multiplier as usize - 1];
        let nv = self.xs.len();
        let mut fy = vec![0i32; nv];
        let mut used = vec![false; nv];
        fy[0] = y[0];
        fy[1] = y[1];
        used[0] = true;
        used[1] = true;
        for i in 2..nv {
            let (lo, hi) = (self.low[i], self.high[i]);
            let predicted = render_point(
                self.xs[lo] as i32,
                fy[lo],
                self.xs[hi] as i32,
                fy[hi],
                self.xs[i] as i32,
            );
            let val = y[i];
            let highroom = range - predicted;
            let lowroom = predicted;
            let room = if highroom < lowroom {
                highroom * 2
            } else {
                lowroom * 2
            };
            if val != 0 {
                used[lo] = true;
                used[hi] = true;
                used[i] = true;
                fy[i] = if val >= room {
                    if highroom > lowroom {
                        val - lowroom + predicted
                    } else {
                        predicted - val + highroom - 1
                    }
                } else if val & 1 == 1 {
                    predicted - (val + 1) / 2
                } else {
                    predicted + val / 2
                };
            } else {
                fy[i] = predicted;
            }
        }
        let mult = self.multiplier as i32;
        let mut curve = vec![0i32; n2];
        let mut lx = 0i32;
        let mut ly = fy[self.sorted[0]] * mult;
        let mut hx = 0i32;
        let mut hy = ly;
        for &i in self.sorted.iter().skip(1) {
            if used[i] {
                hy = fy[i] * mult;
                hx = self.xs[i] as i32;
                render_line(lx, ly, hx, hy, &mut curve);
                lx = hx;
                ly = hy;
            }
        }
        if (hx as usize) < n2 {
            for v in curve[hx.max(0) as usize..].iter_mut() {
                *v = hy;
            }
        }
        for (o, c) in out.iter_mut().zip(&curve) {
            *o *= inverse_db(*c);
        }
    }
}

fn render_point(x0: i32, y0: i32, x1: i32, y1: i32, x: i32) -> i32 {
    let dy = y1 - y0;
    let adx = (x1 - x0).max(1);
    let err = dy.abs() * (x - x0);
    let off = err / adx;
    if dy < 0 {
        y0 - off
    } else {
        y0 + off
    }
}

fn render_line(x0: i32, y0: i32, x1: i32, y1: i32, v: &mut [i32]) {
    let dy = y1 - y0;
    let adx = x1 - x0;
    if adx <= 0 {
        return;
    }
    let mut ady = dy.abs();
    let base = dy / adx;
    let sy = if dy < 0 { base - 1 } else { base + 1 };
    let mut y = y0;
    let mut err = 0;
    ady -= base.abs() * adx;
    if let Some(p) = v.get_mut(x0 as usize) {
        *p = y;
    }
    for x in x0 + 1..x1 {
        err += ady;
        if err >= adx {
            err -= adx;
            y += sy;
        } else {
            y += base;
        }
        match v.get_mut(x as usize) {
            Some(p) => *p = y,
            None => break,
        }
    }
}

fn inverse_db(i: i32) -> f32 {
    let i = i.clamp(0, 255);
    10f64.powf((i - 255) as f64 * 0.546_875 / 20.0) as f32
}

// ----- residues -----

struct Residue {
    kind: u32,
    begin: usize,
    end: usize,
    partition_size: usize,
    classifications: usize,
    classbook: usize,
    books: Vec<[i32; 8]>,
}

impl Residue {
    fn read(r: &mut Br, kind: u32, books: &[Codebook]) -> Result<Residue> {
        let eof = || bad("truncated residue");
        let begin = r.read(24).ok_or_else(eof)? as usize;
        let end = r.read(24).ok_or_else(eof)? as usize;
        let partition_size = r.read(24).ok_or_else(eof)? as usize + 1;
        let classifications = r.read(6).ok_or_else(eof)? as usize + 1;
        let classbook = r.read(8).ok_or_else(eof)? as usize;
        if classbook >= books.len() || books[classbook].dims == 0 {
            return Err(bad("residue classbook"));
        }
        let mut cascade = Vec::with_capacity(classifications);
        for _ in 0..classifications {
            let low = r.read(3).ok_or_else(eof)?;
            let high = if r.bit().ok_or_else(eof)? {
                r.read(5).ok_or_else(eof)?
            } else {
                0
            };
            cascade.push(high * 8 + low);
        }
        let mut rb = Vec::with_capacity(classifications);
        for &c in &cascade {
            let mut b = [-1i32; 8];
            for (j, slot) in b.iter_mut().enumerate() {
                if c & (1 << j) != 0 {
                    let k = r.read(8).ok_or_else(eof)? as usize;
                    if k >= books.len() || books[k].vq.is_empty() {
                        return Err(bad("residue book has no VQ lookup"));
                    }
                    *slot = k as i32;
                }
            }
            rb.push(b);
        }
        Ok(Residue {
            kind,
            begin,
            end,
            partition_size,
            classifications,
            classbook,
            books: rb,
        })
    }

    /// Decode into `vecs` (each `n2` long); channels with `skip[j]` are left untouched.
    fn decode(
        &self,
        r: &mut Br,
        books: &[Codebook],
        vecs: &mut [Vec<f32>],
        skip: &[bool],
        n2: usize,
    ) {
        if self.kind == 2 {
            if skip.iter().all(|&s| s) {
                return;
            }
            let ch = vecs.len();
            let mut big = vec![vec![0f32; n2 * ch]];
            self.decode_inner(r, books, &mut big, &[false], n2 * ch, 1);
            for (c, v) in vecs.iter_mut().enumerate() {
                for (i, x) in v.iter_mut().enumerate() {
                    *x = big[0][i * ch + c];
                }
            }
        } else {
            self.decode_inner(r, books, vecs, skip, n2, self.kind);
        }
    }

    fn decode_inner(
        &self,
        r: &mut Br,
        books: &[Codebook],
        vecs: &mut [Vec<f32>],
        skip: &[bool],
        size: usize,
        kind: u32,
    ) {
        let begin = self.begin.min(size);
        let end = self.end.min(size);
        if end <= begin {
            return;
        }
        let psize = self.partition_size;
        let parts = (end - begin) / psize;
        let cb = &books[self.classbook];
        let cpc = cb.dims;
        let nch = vecs.len();
        let mut classes = vec![vec![0usize; parts + cpc]; nch];
        for pass in 0..8 {
            let mut pc = 0usize;
            while pc < parts {
                if pass == 0 {
                    for j in 0..nch {
                        if skip[j] {
                            continue;
                        }
                        let Some(mut temp) = cb.decode(r) else { return };
                        for i in (0..cpc).rev() {
                            classes[j][i + pc] = temp % self.classifications;
                            temp /= self.classifications;
                        }
                    }
                }
                for _ in 0..cpc {
                    if pc >= parts {
                        break;
                    }
                    for j in 0..nch {
                        if skip[j] {
                            continue;
                        }
                        let book = self.books[classes[j][pc]][pass];
                        if book < 0 {
                            continue;
                        }
                        let bk = &books[book as usize];
                        let off = begin + pc * psize;
                        let v = &mut vecs[j];
                        if kind == 0 {
                            let step = psize / bk.dims.max(1);
                            for i in 0..step {
                                let Some(e) = bk.decode_vq(r) else { return };
                                for (k, &x) in e.iter().enumerate() {
                                    if let Some(t) = v.get_mut(off + i + k * step) {
                                        *t += x;
                                    }
                                }
                            }
                        } else {
                            let mut i = 0usize;
                            while i < psize {
                                let Some(e) = bk.decode_vq(r) else { return };
                                for &x in e {
                                    if let Some(t) = v.get_mut(off + i) {
                                        *t += x;
                                    }
                                    i += 1;
                                }
                                if e.is_empty() {
                                    break;
                                }
                            }
                        }
                    }
                    pc += 1;
                }
            }
        }
    }
}

// ----- mappings and modes -----

struct Mapping {
    coupling: Vec<(usize, usize)>,
    mux: Vec<usize>,
    submap_floor: Vec<usize>,
    submap_residue: Vec<usize>,
}

struct Mode {
    blockflag: bool,
    mapping: usize,
}

struct Setup {
    channels: usize,
    rate: u32,
    bs: [usize; 2],
    books: Vec<Codebook>,
    floors: Vec<Floor1>,
    residues: Vec<Residue>,
    mappings: Vec<Mapping>,
    modes: Vec<Mode>,
}

fn read_ident(p: &[u8]) -> Result<(usize, u32, [usize; 2])> {
    if p.len() < 30 || p[0] != 1 || &p[1..7] != b"vorbis" {
        return Err(bad("missing identification header"));
    }
    if u32::from_le_bytes(p[7..11].try_into().unwrap()) != 0 {
        return Err(bad("unsupported Vorbis version"));
    }
    let channels = p[11] as usize;
    let rate = u32::from_le_bytes(p[12..16].try_into().unwrap());
    let bs0 = 1usize << (p[28] & 15);
    let bs1 = 1usize << (p[28] >> 4);
    if channels == 0 || rate == 0 {
        return Err(bad("zero channels or sample rate"));
    }
    if !(64..=8192).contains(&bs0) || !(64..=8192).contains(&bs1) || bs0 > bs1 {
        return Err(bad("block sizes"));
    }
    if p[29] & 1 == 0 {
        return Err(bad("identification framing bit"));
    }
    Ok((channels, rate, [bs0, bs1]))
}

fn read_setup(p: &[u8], channels: usize, rate: u32, bs: [usize; 2]) -> Result<Setup> {
    if p.len() < 7 || p[0] != 5 || &p[1..7] != b"vorbis" {
        return Err(bad("missing setup header"));
    }
    let mut r = Br::new(&p[7..]);
    let eof = || bad("truncated setup header");
    let nbooks = r.read(8).ok_or_else(eof)? as usize + 1;
    let mut books = Vec::with_capacity(nbooks);
    for _ in 0..nbooks {
        books.push(Codebook::read(&mut r)?);
    }
    let ntime = r.read(6).ok_or_else(eof)? + 1;
    for _ in 0..ntime {
        if r.read(16).ok_or_else(eof)? != 0 {
            return Err(bad("time-domain transform type"));
        }
    }
    let nfloors = r.read(6).ok_or_else(eof)? as usize + 1;
    let mut floors = Vec::with_capacity(nfloors);
    for _ in 0..nfloors {
        match r.read(16).ok_or_else(eof)? {
            1 => floors.push(Floor1::read(&mut r, nbooks)?),
            0 => {
                return Err(DsmlError::unsupported(
                    "Ogg Vorbis: floor type 0 (LSP) is not supported",
                ))
            }
            _ => return Err(bad("floor type")),
        }
    }
    let nres = r.read(6).ok_or_else(eof)? as usize + 1;
    let mut residues = Vec::with_capacity(nres);
    for _ in 0..nres {
        let kind = r.read(16).ok_or_else(eof)?;
        if kind > 2 {
            return Err(bad("residue type"));
        }
        residues.push(Residue::read(&mut r, kind, &books)?);
    }
    let nmaps = r.read(6).ok_or_else(eof)? as usize + 1;
    let mut mappings = Vec::with_capacity(nmaps);
    let chbits = ilog(channels as u32 - 1);
    for _ in 0..nmaps {
        if r.read(16).ok_or_else(eof)? != 0 {
            return Err(bad("mapping type"));
        }
        let submaps = if r.bit().ok_or_else(eof)? {
            r.read(4).ok_or_else(eof)? as usize + 1
        } else {
            1
        };
        let mut coupling = Vec::new();
        if r.bit().ok_or_else(eof)? {
            let steps = r.read(8).ok_or_else(eof)? as usize + 1;
            for _ in 0..steps {
                let m = r.read(chbits).ok_or_else(eof)? as usize;
                let a = r.read(chbits).ok_or_else(eof)? as usize;
                if m == a || m >= channels || a >= channels {
                    return Err(bad("channel coupling"));
                }
                coupling.push((m, a));
            }
        }
        if r.read(2).ok_or_else(eof)? != 0 {
            return Err(bad("mapping reserved bits"));
        }
        let mut mux = vec![0usize; channels];
        if submaps > 1 {
            for m in mux.iter_mut() {
                *m = r.read(4).ok_or_else(eof)? as usize;
                if *m >= submaps {
                    return Err(bad("mapping mux"));
                }
            }
        }
        let mut submap_floor = Vec::with_capacity(submaps);
        let mut submap_residue = Vec::with_capacity(submaps);
        for _ in 0..submaps {
            r.read(8).ok_or_else(eof)?;
            let f = r.read(8).ok_or_else(eof)? as usize;
            let rs = r.read(8).ok_or_else(eof)? as usize;
            if f >= floors.len() || rs >= residues.len() {
                return Err(bad("mapping floor/residue index"));
            }
            submap_floor.push(f);
            submap_residue.push(rs);
        }
        mappings.push(Mapping {
            coupling,
            mux,
            submap_floor,
            submap_residue,
        });
    }
    let nmodes = r.read(6).ok_or_else(eof)? as usize + 1;
    let mut modes = Vec::with_capacity(nmodes);
    for _ in 0..nmodes {
        let blockflag = r.bit().ok_or_else(eof)?;
        let wt = r.read(16).ok_or_else(eof)?;
        let tt = r.read(16).ok_or_else(eof)?;
        let mapping = r.read(8).ok_or_else(eof)? as usize;
        if wt != 0 || tt != 0 || mapping >= mappings.len() {
            return Err(bad("mode"));
        }
        modes.push(Mode { blockflag, mapping });
    }
    if !r.bit().ok_or_else(eof)? {
        return Err(bad("setup framing bit"));
    }
    Ok(Setup {
        channels,
        rate,
        bs,
        books,
        floors,
        residues,
        mappings,
        modes,
    })
}

// ----- inverse MDCT -----

/// Inverse MDCT: `x` has n/2 coefficients, returns n samples
/// `y[i] = sum_k x[k] cos(2 pi / n (i + 1/2 + n/4)(k + 1/2))`.
fn imdct(x: &[f32]) -> Vec<f32> {
    let m = x.len(); // n/2
    let n = 2 * m;
    let u = dct4(x);
    let mut y = vec![0f32; n];
    for (i, yi) in y.iter_mut().enumerate() {
        *yi = if i < m / 2 {
            u[i + m / 2]
        } else if i < 3 * m / 2 {
            -u[3 * m / 2 - 1 - i]
        } else {
            -u[i - 3 * m / 2]
        };
    }
    y
}

/// DCT-IV `u[j] = sum_k x[k] cos(pi / m (j + 1/2)(k + 1/2))` via an m/2-point complex FFT.
fn dct4(x: &[f32]) -> Vec<f32> {
    let m = x.len();
    let h = m / 2;
    let pi = std::f64::consts::PI;
    let mut z: Vec<C> = (0..h)
        .map(|t| {
            let a = x[2 * t] as f64;
            let b = x[m - 1 - 2 * t] as f64;
            let ang = -pi * (t as f64 + 0.25) / m as f64;
            let (s, c) = ang.sin_cos();
            C::new(a * c - b * s, a * s + b * c)
        })
        .collect();
    fft_in_place(&mut z, false);
    let mut u = vec![0f32; m];
    for (k, v) in z.iter().enumerate() {
        let ang = -pi * k as f64 / m as f64;
        let (s, c) = ang.sin_cos();
        let re = v.re * c - v.im * s;
        let im = v.re * s + v.im * c;
        u[2 * k] = re as f32;
        u[m - 1 - 2 * k] = -im as f32;
    }
    u
}

fn window_slope(i: usize, len: usize) -> f32 {
    let x = (i as f64 + 0.5) / len as f64 * std::f64::consts::FRAC_PI_2;
    (std::f64::consts::FRAC_PI_2 * x.sin().powi(2)).sin() as f32
}

// ----- decoding -----

/// Decode an Ogg Vorbis file to interleaved `f32` samples.
pub fn read_vorbis(bytes: &[u8]) -> Result<Audio> {
    let packets = ogg_packets(bytes)?;
    if packets.len() < 3 {
        return Err(bad("missing header packets"));
    }
    let (channels, rate, bs) = read_ident(&packets[0].data)?;
    if packets[1].data.len() < 7 || packets[1].data[0] != 3 || &packets[1].data[1..7] != b"vorbis" {
        return Err(bad("missing comment header"));
    }
    let s = read_setup(&packets[2].data, channels, rate, bs)?;
    let mode_bits = ilog(s.modes.len() as u32 - 1);

    let mut out: Vec<f32> = Vec::new();
    let mut prev: Option<Vec<Vec<f32>>> = None; // right half of the previous windowed block
    let mut prev_n = 0usize;
    // (packet granule, total frames decoded through that packet) for the first audio page.
    let mut first_granule: Option<(i64, usize)> = None;
    let mut last_granule: Option<i64> = None;

    for pk in &packets[3..] {
        let mut r = Br::new(&pk.data);
        let decoded = decode_packet(&s, &mut r, mode_bits, &mut prev, &mut prev_n)?;
        if let Some(block) = decoded {
            if out.len() + block.len() > MAX_SAMPLES {
                return Err(DsmlError::resource("Ogg Vorbis: too many samples"));
            }
            out.extend_from_slice(&block);
        }
        if let Some(g) = pk.granule {
            if first_granule.is_none() {
                first_granule = Some((g, out.len() / channels));
            }
            last_granule = Some(g);
        }
    }

    // Trim per the granule positions.
    let mut frames = out.len() / channels;
    let mut start = 0usize;
    if let Some((g, decoded)) = first_granule {
        if g >= 0 && (g as usize) < decoded {
            start = decoded - g as usize;
        }
    }
    if let Some(g) = last_granule {
        if g >= 0 {
            // Total frames since the stream start = last granule (+ any start trim).
            let want = g as usize + start;
            if want < frames {
                frames = want;
            }
        }
    }
    let start = start.min(frames);
    out.truncate(frames * channels);
    out.drain(..start * channels);
    Ok(Audio {
        sample_rate: s.rate,
        channels: s.channels as u16,
        samples: out,
    })
}

/// Decode one audio packet; returns the interleaved finished samples (none for the first).
fn decode_packet(
    s: &Setup,
    r: &mut Br,
    mode_bits: u32,
    prev: &mut Option<Vec<Vec<f32>>>,
    prev_n: &mut usize,
) -> Result<Option<Vec<f32>>> {
    let ch = s.channels;
    match r.bit() {
        Some(false) => {}
        _ => return Ok(None), // not an audio packet (or empty): skip
    }
    let Some(mode_no) = r.read(mode_bits) else {
        return Ok(None);
    };
    let Some(mode) = s.modes.get(mode_no as usize) else {
        return Err(bad("mode number"));
    };
    let n = s.bs[mode.blockflag as usize];
    let (mut prev_flag, mut next_flag) = (false, false);
    if mode.blockflag {
        let (Some(p), Some(q)) = (r.bit(), r.bit()) else {
            return Ok(None);
        };
        prev_flag = p;
        next_flag = q;
    }
    let map = &s.mappings[mode.mapping];
    let n2 = n / 2;

    // Floors.
    let mut floor_y: Vec<Option<Vec<i32>>> = Vec::with_capacity(ch);
    for c in 0..ch {
        let f = &s.floors[map.submap_floor[map.mux[c]]];
        floor_y.push(f.decode(r, &s.books));
    }
    let mut no_residue: Vec<bool> = floor_y.iter().map(|y| y.is_none()).collect();
    for &(m, a) in &map.coupling {
        if !no_residue[m] || !no_residue[a] {
            no_residue[m] = false;
            no_residue[a] = false;
        }
    }

    // Residues per submap.
    let mut spec: Vec<Vec<f32>> = vec![vec![0f32; n2]; ch];
    for (sm, &ri) in map.submap_residue.iter().enumerate() {
        let chans: Vec<usize> = (0..ch).filter(|&c| map.mux[c] == sm).collect();
        if chans.is_empty() {
            continue;
        }
        let mut vecs: Vec<Vec<f32>> = chans.iter().map(|_| vec![0f32; n2]).collect();
        let skip: Vec<bool> = chans.iter().map(|&c| no_residue[c]).collect();
        s.residues[ri].decode(r, &s.books, &mut vecs, &skip, n2);
        for (v, &c) in vecs.into_iter().zip(&chans) {
            spec[c] = v;
        }
    }

    // Inverse coupling.
    for &(m, a) in map.coupling.iter().rev() {
        for i in 0..n2 {
            let mv = spec[m][i];
            let av = spec[a][i];
            let (nm, na) = if mv > 0.0 {
                if av > 0.0 {
                    (mv, mv - av)
                } else {
                    (mv + av, mv)
                }
            } else if av > 0.0 {
                (mv, mv + av)
            } else {
                (mv - av, mv)
            };
            spec[m][i] = nm;
            spec[a][i] = na;
        }
    }

    // Floor curves.
    for c in 0..ch {
        match &floor_y[c] {
            Some(y) => s.floors[map.submap_floor[map.mux[c]]].render(y, n2, &mut spec[c]),
            None => spec[c].fill(0.0),
        }
    }

    // Window shape.
    let bs0 = s.bs[0];
    let (lws, lwe, ln) = if mode.blockflag && !prev_flag {
        (n / 4 - bs0 / 4, n / 4 + bs0 / 4, bs0 / 2)
    } else {
        (0, n2, n2)
    };
    let (rws, rwe, rn) = if mode.blockflag && !next_flag {
        (3 * n / 4 - bs0 / 4, 3 * n / 4 + bs0 / 4, bs0 / 2)
    } else {
        (n2, n, n2)
    };
    let win: Vec<f32> = (0..n)
        .map(|i| {
            if i < lws {
                0.0
            } else if i < lwe {
                window_slope(i - lws, ln)
            } else if i < rws {
                1.0
            } else if i < rwe {
                window_slope(rwe - 1 - i, rn)
            } else {
                0.0
            }
        })
        .collect();

    let blocks: Vec<Vec<f32>> = spec
        .iter()
        .map(|x| {
            let mut y = imdct(x);
            for (v, w) in y.iter_mut().zip(&win) {
                *v *= w;
            }
            y
        })
        .collect();

    let result = prev.as_ref().map(|p| {
        let pn = *prev_n;
        let len = pn / 4 + n / 4;
        let mut res = vec![0f32; len * ch];
        for c in 0..ch {
            for (i, &v) in p[c].iter().enumerate().take(len) {
                res[i * ch + c] += v;
            }
            let shift = pn as isize / 4 - n as isize / 4;
            for (j, &v) in blocks[c][..n2].iter().enumerate() {
                let t = j as isize + shift;
                if t >= 0 && (t as usize) < len {
                    res[t as usize * ch + c] += v;
                }
            }
        }
        res
    });
    *prev = Some(blocks.into_iter().map(|b| b[n2..].to_vec()).collect());
    *prev_n = n;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imdct_matches_definition() {
        for m in [32usize, 64, 128, 1024] {
            let x: Vec<f32> = (0..m)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
                .collect();
            let fast = imdct(&x);
            let n = 2 * m;
            for (i, &f) in fast.iter().enumerate() {
                let mut acc = 0f64;
                for (k, &xk) in x.iter().enumerate() {
                    acc += xk as f64
                        * (2.0 * std::f64::consts::PI / n as f64
                            * (i as f64 + 0.5 + n as f64 / 4.0)
                            * (k as f64 + 0.5))
                            .cos();
                }
                assert!(
                    (acc - f as f64).abs() < 1e-3 * (1.0 + acc.abs()),
                    "m={m} i={i}: {acc} vs {f}"
                );
            }
        }
    }

    #[test]
    fn helpers() {
        assert_eq!(ilog(0), 0);
        assert_eq!(ilog(1), 1);
        assert_eq!(ilog(7), 3);
        assert_eq!(ilog(8), 4);
        assert_eq!(lookup1_values(256, 2), 16);
        assert_eq!(lookup1_values(255, 2), 15);
        assert_eq!(lookup1_values(81, 4), 3);
        assert!((inverse_db(0) - 1.064_986_3e-7).abs() < 1e-11);
        assert!((inverse_db(255) - 1.0).abs() < 1e-6);
        // Codeword assignment example from the specification (section 3.2.1).
        let t = build_tree(&[2, 4, 4, 4, 4, 2, 3, 3]).unwrap();
        let decode = |bits: &str| {
            let mut n = 0usize;
            for ch in bits.chars() {
                let b = (ch == '1') as usize;
                let next = t[n][b];
                if next < 0 {
                    return (-next - 1) as usize;
                }
                n = next as usize;
            }
            usize::MAX
        };
        assert_eq!(decode("00"), 0);
        assert_eq!(decode("0100"), 1);
        assert_eq!(decode("0101"), 2);
        assert_eq!(decode("0110"), 3);
        assert_eq!(decode("0111"), 4);
        assert_eq!(decode("10"), 5);
        assert_eq!(decode("110"), 6);
        assert_eq!(decode("111"), 7);
        assert!(build_tree(&[1, 1, 1]).is_err());
    }

    #[test]
    fn rejects_garbage() {
        assert!(read_vorbis(b"").is_err());
        assert!(read_vorbis(b"OggS").is_err());
        let mut x = 7u32;
        let noise: Vec<u8> = (0..5000)
            .map(|_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
                (x >> 16) as u8
            })
            .collect();
        assert!(read_vorbis(&noise).is_err());
    }
}
