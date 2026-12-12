//! Apache ORC reader for flat tables, std-only.
//!
//! * Types: BOOLEAN, BYTE, SHORT, INT, LONG, FLOAT, DOUBLE, DATE (days since the epoch),
//!   TIMESTAMP (seconds since the epoch, with nanoseconds), DECIMAL, STRING, VARCHAR, CHAR and
//!   BINARY (lowercase hex). Nested types (LIST, MAP, STRUCT, UNION) are rejected with an
//!   `Unsupported` error.
//! * Encodings: DIRECT and DICTIONARY (v1 and v2), integer RLE v1 and v2 (short repeat, direct,
//!   patched base, delta), byte RLE and boolean bit streams, PRESENT (null) streams.
//! * Compression: NONE, ZLIB, SNAPPY, LZ4 and ZSTD, with ORC's chunk framing.
//! * Any number of stripes.
//!
//! Numeric columns become [`Column::Numeric`] (nulls → NaN) and string-like columns become
//! [`Column::Categorical`]. There is no ORC writer. All lengths and offsets are checked against
//! the file, and decompressed sizes are capped by the compression block size.

use crate::frame::{Column, DataFrame};
use dsml_core::compress::{inflate_raw, lz4_block_decompress, snappy_decompress, zstd_decompress};
use dsml_core::{DsmlError, Result};

fn bad(msg: impl std::fmt::Display) -> DsmlError {
    DsmlError::serialization(format!("invalid ORC file: {msg}"))
}

const MAX_SECTION: usize = 1 << 30;

// ---------------------------------------------------------------- protobuf

#[derive(Clone, Debug)]
enum Pb<'a> {
    Int(u64),
    Bytes(&'a [u8]),
}

struct Msg<'a> {
    fields: Vec<(u32, Pb<'a>)>,
}

fn varint(d: &[u8], p: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let b = *d.get(*p).ok_or_else(|| bad("truncated varint"))?;
        *p += 1;
        v |= ((b & 0x7F) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err(bad("varint too long"))
}

impl<'a> Msg<'a> {
    fn parse(d: &'a [u8]) -> Result<Msg<'a>> {
        let mut p = 0;
        let mut fields = vec![];
        while p < d.len() {
            let key = varint(d, &mut p)?;
            let (field, wt) = ((key >> 3) as u32, key & 7);
            let v = match wt {
                0 => Pb::Int(varint(d, &mut p)?),
                1 => {
                    let b = d.get(p..p + 8).ok_or_else(|| bad("truncated fixed64"))?;
                    p += 8;
                    Pb::Int(u64::from_le_bytes(b.try_into().expect("8")))
                }
                2 => {
                    let n = varint(d, &mut p)? as usize;
                    let b = d
                        .get(p..p.saturating_add(n))
                        .ok_or_else(|| bad("truncated length-delimited field"))?;
                    p += n;
                    Pb::Bytes(b)
                }
                5 => {
                    let b = d.get(p..p + 4).ok_or_else(|| bad("truncated fixed32"))?;
                    p += 4;
                    Pb::Int(u32::from_le_bytes(b.try_into().expect("4")) as u64)
                }
                _ => return Err(bad(format!("unsupported protobuf wire type {wt}"))),
            };
            fields.push((field, v));
        }
        Ok(Msg { fields })
    }
    fn int(&self, f: u32) -> Option<u64> {
        self.fields.iter().rev().find_map(|(k, v)| match v {
            Pb::Int(x) if *k == f => Some(*x),
            _ => None,
        })
    }
    fn bytes(&self, f: u32) -> Vec<&'a [u8]> {
        self.fields
            .iter()
            .filter_map(|(k, v)| match v {
                Pb::Bytes(b) if *k == f => Some(*b),
                _ => None,
            })
            .collect()
    }
    fn msgs(&self, f: u32) -> Result<Vec<Msg<'a>>> {
        self.bytes(f).into_iter().map(Msg::parse).collect()
    }
    /// Repeated integer field, packed or not.
    fn ints(&self, f: u32) -> Result<Vec<u64>> {
        let mut out = vec![];
        for (k, v) in &self.fields {
            if *k != f {
                continue;
            }
            match v {
                Pb::Int(x) => out.push(*x),
                Pb::Bytes(b) => {
                    let mut p = 0;
                    while p < b.len() {
                        out.push(varint(b, &mut p)?);
                    }
                }
            }
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------- compression

#[derive(Clone, Copy, PartialEq, Eq)]
enum Codec {
    None,
    Zlib,
    Snappy,
    Lz4,
    Zstd,
}

fn decompress(codec: Codec, block: usize, d: &[u8]) -> Result<Vec<u8>> {
    if codec == Codec::None {
        return Ok(d.to_vec());
    }
    let mut out = vec![];
    let mut p = 0;
    while p < d.len() {
        let h = d
            .get(p..p + 3)
            .ok_or_else(|| bad("truncated chunk header"))?;
        let v = h[0] as usize | (h[1] as usize) << 8 | (h[2] as usize) << 16;
        p += 3;
        let (original, len) = (v & 1 == 1, v >> 1);
        let c = d
            .get(p..p.saturating_add(len))
            .ok_or_else(|| bad("truncated compressed chunk"))?;
        p += len;
        if out.len() + block > MAX_SECTION {
            return Err(DsmlError::resource("ORC stream too large"));
        }
        if original {
            out.extend_from_slice(c);
            continue;
        }
        let chunk = match codec {
            Codec::Zlib => inflate_raw(c, block)?.0,
            Codec::Snappy => snappy_decompress(c, block)?,
            Codec::Lz4 => lz4_block_decompress(c, block)?,
            Codec::Zstd => zstd_decompress(c, block)?,
            Codec::None => unreachable!(),
        };
        out.extend(chunk);
    }
    Ok(out)
}

// ---------------------------------------------------------------- run-length encodings

/// Byte RLE: runs of 3–130 copies or 1–128 literals.
fn byte_rle(d: &[u8], n: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(n);
    let mut p = 0;
    while out.len() < n {
        let c = *d.get(p).ok_or_else(|| bad("truncated byte RLE"))? as i8;
        p += 1;
        if c >= 0 {
            let b = *d.get(p).ok_or_else(|| bad("truncated byte RLE"))?;
            p += 1;
            out.extend(std::iter::repeat(b).take(c as usize + 3));
        } else {
            let k = (-(c as i32)) as usize;
            out.extend_from_slice(d.get(p..p + k).ok_or_else(|| bad("truncated byte RLE"))?);
            p += k;
        }
    }
    out.truncate(n);
    Ok(out)
}

fn bools(d: &[u8], n: usize) -> Result<Vec<bool>> {
    let bytes = byte_rle(d, n.div_ceil(8))?;
    Ok((0..n)
        .map(|i| bytes[i / 8] & (0x80 >> (i % 8)) != 0)
        .collect())
}

fn unzigzag(v: u64) -> i64 {
    (v >> 1) as i64 ^ -((v & 1) as i64)
}

fn rle_v1(d: &[u8], n: usize, signed: bool) -> Result<Vec<i64>> {
    let mut out = Vec::with_capacity(n);
    let mut p = 0;
    let read = |p: &mut usize| -> Result<i64> {
        let v = varint(d, p)?;
        Ok(if signed { unzigzag(v) } else { v as i64 })
    };
    while out.len() < n {
        let c = *d.get(p).ok_or_else(|| bad("truncated RLE v1"))? as i8;
        p += 1;
        if c >= 0 {
            let delta = *d.get(p).ok_or_else(|| bad("truncated RLE v1"))? as i8 as i64;
            p += 1;
            let base = read(&mut p)?;
            for i in 0..c as i64 + 3 {
                out.push(base.wrapping_add(i * delta));
            }
        } else {
            for _ in 0..-(c as i32) {
                out.push(read(&mut p)?);
            }
        }
    }
    out.truncate(n);
    Ok(out)
}

fn decode_width(code: u8) -> u32 {
    match code {
        0..=23 => code as u32 + 1,
        24 => 26,
        25 => 28,
        26 => 30,
        27 => 32,
        28 => 40,
        29 => 48,
        30 => 56,
        _ => 64,
    }
}
fn closest_fixed(n: u32) -> u32 {
    match n {
        0 => 1,
        1..=24 => n,
        25..=26 => 26,
        27..=28 => 28,
        29..=30 => 30,
        31..=32 => 32,
        33..=40 => 40,
        41..=48 => 48,
        49..=56 => 56,
        _ => 64,
    }
}

/// Big-endian bit unpacking of `n` values of `w` bits starting at byte `*p`.
fn unpack(d: &[u8], p: &mut usize, n: usize, w: u32) -> Result<Vec<u64>> {
    let bits = n * w as usize;
    let bytes = d
        .get(*p..*p + bits.div_ceil(8))
        .ok_or_else(|| bad("truncated bit-packed values"))?;
    *p += bits.div_ceil(8);
    let mut out = Vec::with_capacity(n);
    let mut bit = 0usize;
    for _ in 0..n {
        let mut v = 0u64;
        for _ in 0..w {
            v = (v << 1) | ((bytes[bit / 8] >> (7 - bit % 8)) & 1) as u64;
            bit += 1;
        }
        out.push(v);
    }
    Ok(out)
}

fn be_int(d: &[u8], p: &mut usize, k: usize) -> Result<u64> {
    let b = d
        .get(*p..*p + k)
        .ok_or_else(|| bad("truncated RLE v2 value"))?;
    *p += k;
    Ok(b.iter().fold(0u64, |a, &x| (a << 8) | x as u64))
}

fn rle_v2(d: &[u8], n: usize, signed: bool) -> Result<Vec<i64>> {
    let mut out: Vec<i64> = Vec::with_capacity(n);
    let mut p = 0;
    let sign = |v: u64| if signed { unzigzag(v) } else { v as i64 };
    while out.len() < n {
        let h = *d.get(p).ok_or_else(|| bad("truncated RLE v2"))?;
        p += 1;
        match h >> 6 {
            0 => {
                let w = ((h >> 3) & 7) as usize + 1;
                let count = (h & 7) as usize + 3;
                let v = sign(be_int(d, &mut p, w)?);
                out.extend(std::iter::repeat(v).take(count));
            }
            1 => {
                let w = decode_width((h >> 1) & 0x1F);
                let len =
                    (((h & 1) as usize) << 8 | *d.get(p).ok_or_else(|| bad("trunc"))? as usize) + 1;
                p += 1;
                out.extend(unpack(d, &mut p, len, w)?.into_iter().map(sign));
            }
            2 => {
                let w = decode_width((h >> 1) & 0x1F);
                let b = d
                    .get(p..p + 3)
                    .ok_or_else(|| bad("truncated patched base"))?;
                let len = (((h & 1) as usize) << 8 | b[0] as usize) + 1;
                let bw = ((b[1] >> 5) & 7) as usize + 1;
                let pw = decode_width(b[1] & 0x1F);
                let pgw = ((b[2] >> 5) & 7) as u32 + 1;
                let pll = (b[2] & 0x1F) as usize;
                p += 3;
                let raw_base = be_int(d, &mut p, bw)?;
                let msb = 1u64 << (bw * 8 - 1);
                let base = if raw_base & msb != 0 {
                    -((raw_base & !msb) as i64)
                } else {
                    raw_base as i64
                };
                let mut vals = unpack(d, &mut p, len, w)?;
                let patches = unpack(d, &mut p, pll, closest_fixed(pgw + pw))?;
                let mut idx = 0usize;
                let mask = if pw >= 64 { u64::MAX } else { (1u64 << pw) - 1 };
                for e in patches {
                    idx += e.checked_shr(pw).unwrap_or(0) as usize;
                    let patch = e & mask;
                    if patch != 0 {
                        let v = vals
                            .get_mut(idx)
                            .ok_or_else(|| bad("patch index out of range"))?;
                        *v |= patch.checked_shl(w).unwrap_or(0);
                    }
                }
                out.extend(vals.into_iter().map(|v| base.wrapping_add(v as i64)));
            }
            _ => {
                let code = (h >> 1) & 0x1F;
                let w = if code == 0 { 0 } else { decode_width(code) };
                let len =
                    (((h & 1) as usize) << 8 | *d.get(p).ok_or_else(|| bad("trunc"))? as usize) + 1;
                p += 1;
                let base = sign(varint(d, &mut p)?);
                let delta = unzigzag(varint(d, &mut p)?);
                out.push(base);
                if len > 1 {
                    out.push(base.wrapping_add(delta));
                }
                if len > 2 {
                    if w == 0 {
                        for _ in 2..len {
                            let last = *out.last().expect("non-empty");
                            out.push(last.wrapping_add(delta));
                        }
                    } else {
                        for v in unpack(d, &mut p, len - 2, w)? {
                            let last = *out.last().expect("non-empty");
                            out.push(if delta < 0 {
                                last.wrapping_sub(v as i64)
                            } else {
                                last.wrapping_add(v as i64)
                            });
                        }
                    }
                }
            }
        }
    }
    out.truncate(n);
    Ok(out)
}

fn ints(d: &[u8], n: usize, signed: bool, v2: bool) -> Result<Vec<i64>> {
    if v2 {
        rle_v2(d, n, signed)
    } else {
        rle_v1(d, n, signed)
    }
}

// ---------------------------------------------------------------- reader

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Boolean,
    Byte,
    Short,
    Int,
    Long,
    Float,
    Double,
    String,
    Binary,
    Timestamp,
    Decimal,
    Date,
}

impl Kind {
    fn from(k: u64, name: &str) -> Result<Kind> {
        Ok(match k {
            0 => Kind::Boolean,
            1 => Kind::Byte,
            2 => Kind::Short,
            3 => Kind::Int,
            4 => Kind::Long,
            5 => Kind::Float,
            6 => Kind::Double,
            7 | 16 | 17 => Kind::String,
            8 => Kind::Binary,
            9 | 18 => Kind::Timestamp,
            14 => Kind::Decimal,
            15 => Kind::Date,
            10..=13 => {
                return Err(DsmlError::unsupported(format!(
                    "nested ORC column `{name}` (list, map, struct or union) is not supported"
                )))
            }
            k => return Err(bad(format!("unknown type kind {k}"))),
        })
    }
}

/// Seconds between the Unix epoch and ORC's timestamp base, 2015-01-01 00:00:00 UTC.
const ORC_EPOCH: i64 = 1_420_070_400;

/// Read an ORC file into a [`DataFrame`].
pub fn read_orc(file: &[u8]) -> Result<DataFrame> {
    if file.len() < 4 || &file[..3] != b"ORC" {
        return Err(bad("missing ORC magic"));
    }
    let ps_len = *file.last().expect("non-empty") as usize;
    let ps_start = file
        .len()
        .checked_sub(1 + ps_len)
        .ok_or_else(|| bad("postscript length out of range"))?;
    let ps = Msg::parse(&file[ps_start..file.len() - 1])?;
    let footer_len = ps.int(1).ok_or_else(|| bad("missing footer length"))? as usize;
    let codec = match ps.int(2).unwrap_or(0) {
        0 => Codec::None,
        1 => Codec::Zlib,
        2 => Codec::Snappy,
        4 => Codec::Lz4,
        5 => Codec::Zstd,
        3 => {
            return Err(DsmlError::unsupported(
                "ORC LZO compression is not supported",
            ))
        }
        c => return Err(bad(format!("unknown compression kind {c}"))),
    };
    let block = ps.int(3).unwrap_or(256 * 1024) as usize;
    if block == 0 || block > MAX_SECTION {
        return Err(bad("compression block size out of range"));
    }
    let meta_len = ps.int(5).unwrap_or(0) as usize;
    let footer_start = ps_start
        .checked_sub(footer_len)
        .filter(|&s| s >= meta_len)
        .ok_or_else(|| bad("footer outside the file"))?;
    let footer_bytes = decompress(codec, block, &file[footer_start..ps_start])?;
    let footer = Msg::parse(&footer_bytes)?;
    let types = footer.msgs(4)?;
    let root = types.first().ok_or_else(|| bad("no types"))?;
    if root.int(1) != Some(12) {
        return Err(DsmlError::unsupported(
            "ORC files whose root is not a struct",
        ));
    }
    let children: Vec<usize> = root.ints(2)?.into_iter().map(|c| c as usize).collect();
    let names: Vec<String> = root
        .bytes(3)
        .into_iter()
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .collect();
    if names.len() != children.len() {
        return Err(bad("field names do not match the root's children"));
    }
    let mut kinds = vec![];
    for (&c, name) in children.iter().zip(&names) {
        let t = types.get(c).ok_or_else(|| bad("type id out of range"))?;
        kinds.push(Kind::from(t.int(1).unwrap_or(u64::MAX), name)?);
    }
    let mut cols: Vec<Column> = kinds
        .iter()
        .map(|k| match k {
            Kind::String | Kind::Binary => Column::Categorical(vec![]),
            _ => Column::Numeric(vec![]),
        })
        .collect();
    for stripe in footer.msgs(3)? {
        let off = stripe.int(1).unwrap_or(0) as usize;
        let index_len = stripe.int(2).unwrap_or(0) as usize;
        let data_len = stripe.int(3).unwrap_or(0) as usize;
        let sf_len = stripe.int(4).unwrap_or(0) as usize;
        let rows = stripe.int(5).unwrap_or(0) as usize;
        let sf_start = off + index_len + data_len;
        let sf_raw = file
            .get(sf_start..sf_start.saturating_add(sf_len))
            .ok_or_else(|| bad("stripe footer outside the file"))?;
        let sf_bytes = decompress(codec, block, sf_raw)?;
        let sf = Msg::parse(&sf_bytes)?;
        let encodings = sf.msgs(2)?;
        // Locate every stream: (kind, column) → bytes.
        let mut streams: std::collections::BTreeMap<(u64, u64), &[u8]> = Default::default();
        let mut pos = off;
        for s in sf.msgs(1)? {
            let len = s.int(3).unwrap_or(0) as usize;
            let b = file
                .get(pos..pos.saturating_add(len))
                .ok_or_else(|| bad("stream outside the file"))?;
            streams.insert((s.int(1).unwrap_or(0), s.int(2).unwrap_or(0)), b);
            pos += len;
        }
        let get = |kind: u64, col: usize| -> Result<Option<Vec<u8>>> {
            streams
                .get(&(kind, col as u64))
                .map(|b| decompress(codec, block, b))
                .transpose()
        };
        for (i, (&cid, kind)) in children.iter().zip(&kinds).enumerate() {
            let enc = encodings
                .get(cid)
                .ok_or_else(|| bad("missing column encoding"))?;
            let ek = enc.int(1).unwrap_or(0);
            let v2 = ek >= 2;
            let dictionary = ek == 1 || ek == 3;
            let present = match get(0, cid)? {
                Some(b) => bools(&b, rows)?,
                None => vec![true; rows],
            };
            let n = present.iter().filter(|&&p| p).count();
            let data = get(1, cid)?.unwrap_or_default();
            let need = |o: Option<Vec<u8>>, what: &str| {
                o.ok_or_else(|| bad(format!("column `{}` lacks its {what} stream", names[i])))
            };
            let mut nums: Vec<f64> = vec![];
            let mut strs: Vec<String> = vec![];
            match kind {
                Kind::Boolean => nums = bools(&data, n)?.into_iter().map(f64::from).collect(),
                Kind::Byte => {
                    nums = byte_rle(&data, n)?
                        .into_iter()
                        .map(|b| b as i8 as f64)
                        .collect()
                }
                Kind::Short | Kind::Int | Kind::Long | Kind::Date => {
                    nums = ints(&data, n, true, v2)?
                        .into_iter()
                        .map(|v| v as f64)
                        .collect()
                }
                Kind::Float => {
                    if data.len() < 4 * n {
                        return Err(bad("truncated float stream"));
                    }
                    nums = data
                        .chunks_exact(4)
                        .take(n)
                        .map(|c| f32::from_le_bytes(c.try_into().expect("4")) as f64)
                        .collect()
                }
                Kind::Double => {
                    if data.len() < 8 * n {
                        return Err(bad("truncated double stream"));
                    }
                    nums = data
                        .chunks_exact(8)
                        .take(n)
                        .map(|c| f64::from_le_bytes(c.try_into().expect("8")))
                        .collect()
                }
                Kind::Timestamp => {
                    let secs = ints(&data, n, true, v2)?;
                    let nanos = ints(&need(get(5, cid)?, "SECONDARY")?, n, false, v2)?;
                    nums = secs
                        .iter()
                        .zip(nanos)
                        .map(|(&s, z)| {
                            let zeros = (z & 7) as u32;
                            let mut ns = z >> 3;
                            if zeros != 0 {
                                ns *= 10i64.pow(zeros + 1);
                            }
                            (s + ORC_EPOCH) as f64 + ns as f64 / 1e9
                        })
                        .collect()
                }
                Kind::Decimal => {
                    let scales = ints(&need(get(5, cid)?, "SECONDARY")?, n, true, v2)?;
                    let mut p = 0;
                    for s in scales {
                        let mut v: i128 = 0;
                        let mut shift = 0;
                        loop {
                            let b = *data.get(p).ok_or_else(|| bad("truncated decimal"))?;
                            p += 1;
                            if shift < 127 {
                                v |= ((b & 0x7F) as i128) << shift;
                            }
                            shift += 7;
                            if b & 0x80 == 0 {
                                break;
                            }
                        }
                        let v = (v >> 1) ^ -(v & 1);
                        nums.push(v as f64 / 10f64.powi(s as i32));
                    }
                }
                Kind::String | Kind::Binary => {
                    let lens_raw = need(get(2, cid)?, "LENGTH")?;
                    let to_s = |b: &[u8]| {
                        if *kind == Kind::Binary {
                            b.iter().map(|x| format!("{x:02x}")).collect()
                        } else {
                            String::from_utf8_lossy(b).into_owned()
                        }
                    };
                    if dictionary {
                        let size = enc.int(2).unwrap_or(0) as usize;
                        let dict_bytes = get(3, cid)?.unwrap_or_default();
                        let lens = ints(&lens_raw, size, false, v2)?;
                        let mut dict = Vec::with_capacity(size);
                        let mut p = 0usize;
                        for l in lens {
                            let l = usize::try_from(l).map_err(|_| bad("negative length"))?;
                            let b = dict_bytes
                                .get(p..p.saturating_add(l))
                                .ok_or_else(|| bad("truncated dictionary"))?;
                            dict.push(to_s(b));
                            p += l;
                        }
                        for ix in ints(&data, n, false, v2)? {
                            strs.push(
                                dict.get(ix as usize)
                                    .cloned()
                                    .ok_or_else(|| bad("dictionary index out of range"))?,
                            );
                        }
                    } else {
                        let mut p = 0usize;
                        for l in ints(&lens_raw, n, false, v2)? {
                            let l = usize::try_from(l).map_err(|_| bad("negative length"))?;
                            let b = data
                                .get(p..p.saturating_add(l))
                                .ok_or_else(|| bad("truncated string data"))?;
                            strs.push(to_s(b));
                            p += l;
                        }
                    }
                }
            }
            match &mut cols[i] {
                Column::Numeric(c) => {
                    if nums.len() != n {
                        return Err(bad(format!("column `{}` has too few values", names[i])));
                    }
                    let mut it = nums.into_iter();
                    c.extend(present.iter().map(|&p| {
                        if p {
                            it.next().unwrap_or(f64::NAN)
                        } else {
                            f64::NAN
                        }
                    }));
                }
                Column::Categorical(c) => {
                    if strs.len() != n {
                        return Err(bad(format!("column `{}` has too few values", names[i])));
                    }
                    let mut it = strs.into_iter();
                    c.extend(present.iter().map(|&p| if p { it.next() } else { None }));
                }
            }
        }
    }
    DataFrame::from_columns(names.into_iter().zip(cols).collect())
}

/// Read an ORC file from disk.
pub fn read_orc_file(path: impl AsRef<std::path::Path>) -> Result<DataFrame> {
    read_orc(&std::fs::read(path)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rle_v2_spec_examples() {
        // Examples from the ORC specification.
        assert_eq!(
            rle_v2(&[0x0a, 0x27, 0x10], 5, false).unwrap(),
            vec![10000; 5]
        );
        assert_eq!(
            rle_v2(
                &[0x5e, 0x03, 0x5c, 0xa1, 0xab, 0x1e, 0xde, 0xad, 0xbe, 0xef],
                4,
                false
            )
            .unwrap(),
            vec![23713, 43806, 57005, 48879]
        );
        assert_eq!(
            rle_v2(&[0xc6, 0x09, 0x02, 0x02, 0x22, 0x42, 0x42, 0x46], 10, false).unwrap(),
            vec![2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
        );
        let patched = [
            0x8e, 0x13, 0x2b, 0x21, 0x07, 0xd0, 0x1e, 0x00, 0x14, 0x70, 0x28, 0x32, 0x3c, 0x46,
            0x50, 0x5a, 0x64, 0x6e, 0x78, 0x82, 0x8c, 0x96, 0xa0, 0xaa, 0xb4, 0xbe, 0xfc, 0xe8,
        ];
        let want = vec![
            2030, 2000, 2020, 1000000, 2040, 2050, 2060, 2070, 2080, 2090, 2100, 2110, 2120, 2130,
            2140, 2150, 2160, 2170, 2180, 2190,
        ];
        assert_eq!(rle_v2(&patched, 20, false).unwrap(), want);
    }

    #[test]
    fn byte_rle_and_v1() {
        assert_eq!(byte_rle(&[0x61, 0x00], 100).unwrap(), vec![0; 100]);
        assert_eq!(byte_rle(&[0xfe, 0x44, 0x45], 2).unwrap(), vec![0x44, 0x45]);
        assert_eq!(
            rle_v1(&[0x61, 0x00, 0x07], 100, false).unwrap(),
            vec![7; 100]
        );
        assert_eq!(
            rle_v1(&[0x61, 0xff, 0x64], 100, false).unwrap(),
            (1..=100).rev().collect::<Vec<i64>>()
        );
    }

    #[test]
    fn rejects_garbage() {
        assert!(read_orc(b"ORC").is_err());
        assert!(read_orc(b"not an orc file").is_err());
    }
}
