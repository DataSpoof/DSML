//! Apache Parquet reading and writing, std-only.
//!
//! **Reader:**
//! * physical types BOOLEAN, INT32, INT64, INT96 (timestamps, read as seconds since the epoch),
//!   FLOAT, DOUBLE, BYTE_ARRAY (UTF-8 strings) and FIXED_LEN_BYTE_ARRAY (read as lowercase hex);
//! * REQUIRED, OPTIONAL and REPEATED fields: structs are flattened to dotted column names and
//!   lists (one level of repetition) become JSON-style list strings;
//! * data pages v1 and v2 and dictionary pages;
//! * PLAIN, PLAIN_DICTIONARY / RLE_DICTIONARY, RLE (booleans), DELTA_BINARY_PACKED,
//!   DELTA_LENGTH_BYTE_ARRAY, DELTA_BYTE_ARRAY and BYTE_STREAM_SPLIT encodings;
//! * UNCOMPRESSED, SNAPPY, GZIP, BROTLI, LZ4 (Hadoop framing), LZ4_RAW and ZSTD codecs;
//! * multiple row groups.
//!
//! Lists of lists, LZO and the deprecated BIT_PACKED level encoding are rejected with an
//! `Unsupported` error rather than misread.
//!
//! **Writer:** numeric columns are written as OPTIONAL DOUBLE (NaN becomes null) with PLAIN
//! encoding. Categorical columns are written as OPTIONAL BYTE_ARRAY (UTF-8) with a dictionary
//! page and RLE_DICTIONARY indices, as Arrow writes by default. One row group, codec of your
//! choice (ZSTD output uses stored blocks, so it is valid but not smaller).
//!
//! The footer is parsed with a bounded Thrift compact-protocol decoder that has nesting and size
//! limits. All offsets are checked against the file before use.

use crate::frame::{Column, DataFrame};
use dsml_core::compress::{
    brotli_decompress, gzip_compress, gzip_decompress, lz4_block_compress, lz4_block_decompress,
    lz4_frame_decompress, snappy_compress, snappy_decompress, zstd_compress, zstd_decompress,
};
use dsml_core::{DsmlError, Result};
use std::collections::BTreeMap;

const MAGIC: &[u8; 4] = b"PAR1";
/// Largest page or footer the reader will allocate.
pub const MAX_SECTION_BYTES: usize = 1 << 30;
/// Largest count, size or offset accepted from a header (values per page, rows, byte lengths).
const MAX_COUNT: usize = 1 << 28;

fn bad(msg: impl std::fmt::Display) -> DsmlError {
    DsmlError::serialization(format!("invalid Parquet file: {msg}"))
}

// ---------------------------------------------------------------- Thrift compact protocol

/// A decoded Thrift value. Doubles and maps are parsed (so unknown fields can be skipped) but
/// not otherwise used by the Parquet reader.
#[derive(Clone, Debug)]
#[allow(dead_code)]
enum TValue {
    Bool(bool),
    Int(i64),
    Double(f64),
    Binary(Vec<u8>),
    List(Vec<TValue>),
    Map(Vec<(TValue, TValue)>),
    Struct(BTreeMap<i16, TValue>),
}

impl TValue {
    fn field(&self, id: i16) -> Option<&TValue> {
        match self {
            TValue::Struct(m) => m.get(&id),
            _ => None,
        }
    }
    fn int(&self, id: i16) -> Option<i64> {
        match self.field(id)? {
            TValue::Int(v) => Some(*v),
            _ => None,
        }
    }
    fn req_int(&self, id: i16, what: &str) -> Result<i64> {
        self.int(id).ok_or_else(|| bad(format!("missing {what}")))
    }
    /// A required count, size or offset: rejects negative values and values above
    /// [`MAX_COUNT`], so a corrupt header cannot drive a huge allocation.
    fn req_len(&self, id: i16, what: &str) -> Result<usize> {
        let v = self.req_int(id, what)?;
        usize::try_from(v)
            .ok()
            .filter(|&n| n <= MAX_COUNT)
            .ok_or_else(|| bad(format!("{what} {v} is out of range")))
    }
    fn string(&self, id: i16) -> Option<String> {
        match self.field(id)? {
            TValue::Binary(b) => Some(String::from_utf8_lossy(b).into_owned()),
            _ => None,
        }
    }
    fn list(&self, id: i16) -> &[TValue] {
        match self.field(id) {
            Some(TValue::List(v)) => v,
            _ => &[],
        }
    }
}

struct TReader<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> TReader<'a> {
    fn byte(&mut self) -> Result<u8> {
        let b = *self
            .d
            .get(self.p)
            .ok_or_else(|| bad("truncated Thrift data"))?;
        self.p += 1;
        Ok(b)
    }
    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..70).step_by(7) {
            let b = self.byte()?;
            if shift == 63 && b > 1 {
                return Err(bad("varint overflow"));
            }
            v |= ((b & 0x7F) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(bad("varint too long"))
    }
    fn zigzag(&mut self) -> Result<i64> {
        let v = self.varint()?;
        Ok((v >> 1) as i64 ^ -((v & 1) as i64))
    }
    fn value(&mut self, ty: u8, depth: usize) -> Result<TValue> {
        if depth > 32 {
            return Err(bad("Thrift nesting too deep"));
        }
        Ok(match ty {
            1 => TValue::Bool(true),
            2 => TValue::Bool(false),
            3 => TValue::Int(self.byte()? as i8 as i64),
            4..=6 => TValue::Int(self.zigzag()?),
            7 => {
                let b = self
                    .d
                    .get(self.p..self.p + 8)
                    .ok_or_else(|| bad("truncated double"))?;
                self.p += 8;
                TValue::Double(f64::from_le_bytes(b.try_into().expect("8")))
            }
            8 => {
                let n = self.varint()? as usize;
                let b = self
                    .d
                    .get(self.p..self.p.saturating_add(n))
                    .ok_or_else(|| bad("truncated binary"))?;
                self.p += n;
                TValue::Binary(b.to_vec())
            }
            9 | 10 => {
                let h = self.byte()?;
                let mut n = (h >> 4) as usize;
                if n == 15 {
                    n = self.varint()? as usize;
                }
                let et = h & 15;
                if n > self.d.len() - self.p.min(self.d.len()) + 1 {
                    return Err(bad("list longer than the data"));
                }
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(if et == 1 || et == 2 {
                        TValue::Bool(self.byte()? == 1)
                    } else {
                        self.value(et, depth + 1)?
                    });
                }
                TValue::List(v)
            }
            11 => {
                let n = self.varint()? as usize;
                if n > self.d.len() {
                    return Err(bad("map larger than the data"));
                }
                let mut v = Vec::with_capacity(n);
                if n > 0 {
                    let kv = self.byte()?;
                    for _ in 0..n {
                        let k = self.value(kv >> 4, depth + 1)?;
                        let val = self.value(kv & 15, depth + 1)?;
                        v.push((k, val));
                    }
                }
                TValue::Map(v)
            }
            12 => {
                let mut m = BTreeMap::new();
                let mut last = 0i16;
                loop {
                    let h = self.byte()?;
                    if h == 0 {
                        break;
                    }
                    let (delta, ft) = (h >> 4, h & 15);
                    let id = if delta == 0 {
                        self.zigzag()? as i16
                    } else {
                        last + delta as i16
                    };
                    last = id;
                    m.insert(id, self.value(ft, depth + 1)?);
                }
                TValue::Struct(m)
            }
            _ => return Err(bad(format!("unknown Thrift type {ty}"))),
        })
    }
    fn read_struct(&mut self) -> Result<TValue> {
        self.value(12, 0)
    }
}

/// Minimal compact-protocol writer.
struct TWriter {
    out: Vec<u8>,
    last: Vec<i16>,
}

impl TWriter {
    fn new() -> Self {
        TWriter {
            out: vec![],
            last: vec![0],
        }
    }
    fn varint(&mut self, mut v: u64) {
        while v >= 0x80 {
            self.out.push((v as u8) | 0x80);
            v >>= 7;
        }
        self.out.push(v as u8);
    }
    fn zigzag(&mut self, v: i64) {
        self.varint(((v << 1) ^ (v >> 63)) as u64);
    }
    fn header(&mut self, id: i16, ty: u8) {
        let last = *self.last.last().expect("struct stack");
        let delta = id - last;
        if (1..=15).contains(&delta) {
            self.out.push(((delta as u8) << 4) | ty);
        } else {
            self.out.push(ty);
            let v = id as i64;
            self.varint(((v << 1) ^ (v >> 63)) as u64);
        }
        *self.last.last_mut().expect("struct stack") = id;
    }
    fn i32(&mut self, id: i16, v: i32) {
        self.header(id, 5);
        self.zigzag(v as i64);
    }
    fn i64(&mut self, id: i16, v: i64) {
        self.header(id, 6);
        self.zigzag(v);
    }
    fn binary(&mut self, id: i16, b: &[u8]) {
        self.header(id, 8);
        self.varint(b.len() as u64);
        self.out.extend_from_slice(b);
    }
    fn begin_struct(&mut self, id: i16) {
        self.header(id, 12);
        self.last.push(0);
    }
    fn begin_list_elem_struct(&mut self) {
        self.last.push(0);
    }
    fn end_struct(&mut self) {
        self.out.push(0);
        self.last.pop();
    }
    fn list_header(&mut self, id: i16, n: usize, elem_ty: u8) {
        self.header(id, 9);
        if n < 15 {
            self.out.push(((n as u8) << 4) | elem_ty);
        } else {
            self.out.push(0xF0 | elem_ty);
            self.varint(n as u64);
        }
    }
}

// ---------------------------------------------------------------- RLE / bit-packed hybrid

fn bit_width(max: u64) -> u32 {
    64 - max.leading_zeros()
}

/// Decode `n` values of the RLE/bit-packing hybrid encoding.
fn rle_decode(d: &[u8], bw: u32, n: usize) -> Result<Vec<u32>> {
    if bw > 32 {
        return Err(bad("bit width too large"));
    }
    let mut out = Vec::with_capacity(n);
    let mut r = TReader { d, p: 0 };
    let vb = bw.div_ceil(8) as usize;
    while out.len() < n {
        let h = r.varint()?;
        if h & 1 == 1 {
            let groups = (h >> 1) as usize;
            let nbytes = groups * bw as usize; // 8 values per group × bw bits / 8
            let bytes = d
                .get(r.p..r.p.saturating_add(nbytes))
                .ok_or_else(|| bad("truncated bit-packed run"))?;
            r.p += nbytes;
            let mut bit = 0usize;
            for _ in 0..groups * 8 {
                let mut v = 0u64;
                for k in 0..bw as usize {
                    let b = bit + k;
                    v |= (((bytes[b / 8] >> (b % 8)) & 1) as u64) << k;
                }
                bit += bw as usize;
                if out.len() < n {
                    out.push(v as u32);
                }
            }
        } else {
            let count = (h >> 1) as usize;
            let b = d
                .get(r.p..r.p + vb)
                .ok_or_else(|| bad("truncated RLE run"))?;
            r.p += vb;
            let v = b.iter().rev().fold(0u32, |a, &x| (a << 8) | x as u32);
            let take = count.min(n - out.len());
            out.extend(std::iter::repeat(v).take(take));
            if count == 0 {
                return Err(bad("empty RLE run"));
            }
        }
    }
    Ok(out)
}

/// Encode with RLE runs for repeats of 8+ and bit-packed groups otherwise.
fn rle_encode(vals: &[u32], bw: u32) -> Vec<u8> {
    let mut w = TWriter::new();
    let vb = bw.div_ceil(8) as usize;
    let mut i = 0;
    let mut pending: Vec<u32> = vec![];
    let flush_packed = |w: &mut TWriter, pending: &mut Vec<u32>| {
        if pending.is_empty() {
            return;
        }
        let groups = pending.len().div_ceil(8);
        pending.resize(groups * 8, 0);
        w.varint(((groups as u64) << 1) | 1);
        let mut bytes = vec![0u8; groups * bw as usize];
        for (j, &v) in pending.iter().enumerate() {
            for k in 0..bw as usize {
                if (v >> k) & 1 == 1 {
                    let b = j * bw as usize + k;
                    bytes[b / 8] |= 1 << (b % 8);
                }
            }
        }
        w.out.extend(bytes);
        pending.clear();
    };
    while i < vals.len() {
        let mut run = 1;
        while i + run < vals.len() && vals[i + run] == vals[i] {
            run += 1;
        }
        if run >= 8 && pending.len() % 8 == 0 {
            flush_packed(&mut w, &mut pending);
            w.varint((run as u64) << 1);
            w.out.extend_from_slice(&vals[i].to_le_bytes()[..vb]);
            i += run;
        } else {
            pending.push(vals[i]);
            i += 1;
        }
    }
    flush_packed(&mut w, &mut pending);
    w.out
}

// ---------------------------------------------------------------- reader

#[derive(Clone, Copy, Debug, PartialEq)]
enum Phys {
    Boolean,
    Int32,
    Int64,
    Int96,
    Float,
    Double,
    ByteArray,
    Fixed(usize),
}

impl Phys {
    fn width(self) -> Option<usize> {
        match self {
            Phys::Int32 | Phys::Float => Some(4),
            Phys::Int64 | Phys::Double => Some(8),
            Phys::Int96 => Some(12),
            Phys::Fixed(k) => Some(k),
            _ => None,
        }
    }
}

enum Values {
    Num(Vec<f64>),
    Str(Vec<String>),
}

impl Values {
    fn len(&self) -> usize {
        match self {
            Values::Num(v) => v.len(),
            Values::Str(v) => v.len(),
        }
    }
}

const CODEC_NAMES: [&str; 8] = [
    "UNCOMPRESSED",
    "SNAPPY",
    "GZIP",
    "LZO",
    "BROTLI",
    "LZ4",
    "ZSTD",
    "LZ4_RAW",
];

/// Legacy Parquet `LZ4` (codec 5): Hadoop framing (big-endian sizes around raw LZ4 blocks),
/// or a bare block / frame as some writers produced.
fn hadoop_lz4(data: &[u8], size: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(size);
    let mut p = 0;
    let be = |p: usize| -> Option<usize> {
        data.get(p..p + 4)
            .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize)
    };
    let mut ok = true;
    while p < data.len() && ok {
        match (be(p), be(p + 4)) {
            (Some(raw), Some(comp)) if p + 8 + comp <= data.len() && out.len() + raw <= size => {
                match lz4_block_decompress(&data[p + 8..p + 8 + comp], raw) {
                    Ok(b) if b.len() == raw => out.extend(b),
                    _ => ok = false,
                }
                p += 8 + comp;
            }
            _ => ok = false,
        }
    }
    if ok && out.len() == size {
        return Ok(out);
    }
    lz4_frame_decompress(data, size).or_else(|_| lz4_block_decompress(data, size))
}

fn decompress(codec: i64, data: &[u8], size: usize) -> Result<Vec<u8>> {
    if size > MAX_SECTION_BYTES {
        return Err(DsmlError::resource("Parquet page too large"));
    }
    let out = match codec {
        0 => data.to_vec(),
        1 => snappy_decompress(data, size)?,
        2 => gzip_decompress(data, size)?,
        4 => brotli_decompress(data, size)?,
        5 => hadoop_lz4(data, size)?,
        6 => zstd_decompress(data, size)?,
        7 => lz4_block_decompress(data, size)?,
        c => {
            let name = CODEC_NAMES.get(c as usize).copied().unwrap_or("unknown");
            return Err(DsmlError::unsupported(format!(
                "Parquet codec {name} is not supported"
            )));
        }
    };
    if out.len() != size {
        return Err(bad("decompressed page has the wrong size"));
    }
    Ok(out)
}

/// Seconds since the Unix epoch from an INT96 (nanoseconds of day, Julian day) timestamp.
fn int96_seconds(b: &[u8]) -> f64 {
    let nanos = i64::from_le_bytes(b[..8].try_into().expect("8"));
    let day = u32::from_le_bytes(b[8..12].try_into().expect("4")) as i64;
    (day - 2_440_588) as f64 * 86_400.0 + nanos as f64 / 1e9
}

fn decode_fixed(phys: Phys, c: &[u8]) -> f64 {
    match phys {
        Phys::Int32 => i32::from_le_bytes(c.try_into().expect("4")) as f64,
        Phys::Int64 => i64::from_le_bytes(c.try_into().expect("8")) as f64,
        Phys::Float => f32::from_le_bytes(c.try_into().expect("4")) as f64,
        Phys::Double => f64::from_le_bytes(c.try_into().expect("8")),
        Phys::Int96 => int96_seconds(c),
        _ => f64::NAN,
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn plain(d: &[u8], phys: Phys, n: usize) -> Result<Values> {
    match phys {
        Phys::Boolean => {
            if d.len() < n.div_ceil(8) {
                return Err(bad("truncated booleans"));
            }
            Ok(Values::Num(
                (0..n).map(|i| ((d[i / 8] >> (i % 8)) & 1) as f64).collect(),
            ))
        }
        Phys::ByteArray => {
            let mut v = Vec::with_capacity(n.min(d.len() / 4 + 1));
            let mut p = 0usize;
            for _ in 0..n {
                let l = d.get(p..p + 4).ok_or_else(|| bad("truncated byte array"))?;
                let len = u32::from_le_bytes(l.try_into().expect("4")) as usize;
                let s = d
                    .get(p + 4..(p + 4).saturating_add(len))
                    .ok_or_else(|| bad("truncated byte array"))?;
                v.push(String::from_utf8_lossy(s).into_owned());
                p += 4 + len;
            }
            Ok(Values::Str(v))
        }
        Phys::Fixed(k) => {
            if d.len() < n.saturating_mul(k) {
                return Err(bad("truncated fixed-length values"));
            }
            Ok(Values::Str(
                (0..n).map(|i| hex(&d[i * k..(i + 1) * k])).collect(),
            ))
        }
        _ => {
            let k = phys.width().expect("fixed width");
            if d.len() < n.saturating_mul(k) {
                return Err(bad("truncated PLAIN values"));
            }
            Ok(Values::Num(
                d.chunks_exact(k)
                    .take(n)
                    .map(|c| decode_fixed(phys, c))
                    .collect(),
            ))
        }
    }
}

/// BYTE_STREAM_SPLIT: byte `j` of value `i` is stored at `j·n + i`.
fn byte_stream_split(d: &[u8], phys: Phys, n: usize) -> Result<Values> {
    let k = phys
        .width()
        .ok_or_else(|| bad("BYTE_STREAM_SPLIT on a variable-width column"))?;
    if d.len() < n.saturating_mul(k) {
        return Err(bad("truncated BYTE_STREAM_SPLIT values"));
    }
    let mut buf = vec![0u8; k];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        for (j, b) in buf.iter_mut().enumerate() {
            *b = d[j * n + i];
        }
        out.push(buf.clone());
    }
    Ok(match phys {
        Phys::Fixed(_) => Values::Str(out.iter().map(|b| hex(b)).collect()),
        _ => Values::Num(out.iter().map(|b| decode_fixed(phys, b)).collect()),
    })
}

/// DELTA_BINARY_PACKED: decodes `want` values and returns them with the bytes consumed.
fn delta_binary_packed(d: &[u8], want: usize) -> Result<(Vec<i64>, usize)> {
    let mut r = TReader { d, p: 0 };
    let block = r.varint()? as usize;
    let minis = r.varint()? as usize;
    let total = r.varint()? as usize;
    let first = r.zigzag()?;
    if minis == 0 || block == 0 || block % 128 != 0 || block % minis != 0 {
        return Err(bad("invalid DELTA_BINARY_PACKED header"));
    }
    let per_mini = block / minis;
    if per_mini % 32 != 0 {
        return Err(bad("invalid DELTA_BINARY_PACKED miniblock size"));
    }
    if want > total {
        return Err(bad("DELTA_BINARY_PACKED stream has too few values"));
    }
    let mut out = Vec::with_capacity(want);
    if want > 0 {
        out.push(first);
    }
    let mut last = first;
    while out.len() < want {
        let min_delta = r.zigzag()?;
        let widths = d
            .get(r.p..r.p + minis)
            .ok_or_else(|| bad("truncated miniblock widths"))?
            .to_vec();
        r.p += minis;
        for &w in &widths {
            if out.len() >= want {
                break;
            }
            if w > 64 {
                return Err(bad("miniblock bit width too large"));
            }
            let w = w as usize;
            let nbytes = per_mini * w / 8;
            let bytes = d
                .get(r.p..r.p + nbytes)
                .ok_or_else(|| bad("truncated miniblock"))?;
            r.p += nbytes;
            for i in 0..per_mini {
                if out.len() >= want {
                    break;
                }
                let mut v = 0u64;
                for k in 0..w {
                    let b = i * w + k;
                    v |= (((bytes[b / 8] >> (b % 8)) & 1) as u64) << k;
                }
                last = last.wrapping_add(min_delta).wrapping_add(v as i64);
                out.push(last);
            }
        }
    }
    out.truncate(want);
    Ok((out, r.p))
}

fn delta_length_byte_array(d: &[u8], n: usize) -> Result<(Vec<String>, usize)> {
    let (lens, mut p) = delta_binary_packed(d, n)?;
    let mut out = Vec::with_capacity(n);
    for l in lens {
        let l = usize::try_from(l).map_err(|_| bad("negative byte-array length"))?;
        let s = d
            .get(p..p.saturating_add(l))
            .ok_or_else(|| bad("truncated DELTA_LENGTH_BYTE_ARRAY data"))?;
        out.push(String::from_utf8_lossy(s).into_owned());
        p += l;
    }
    Ok((out, p))
}

fn delta_byte_array(d: &[u8], n: usize) -> Result<Vec<String>> {
    let (prefix, p) = delta_binary_packed(d, n)?;
    let (suffix, _) = delta_length_byte_array(&d[p..], n)?;
    let mut out: Vec<String> = Vec::with_capacity(n);
    let mut prev: Vec<u8> = vec![];
    for (pl, s) in prefix.into_iter().zip(suffix) {
        let pl = usize::try_from(pl)
            .ok()
            .filter(|&x| x <= prev.len())
            .ok_or_else(|| bad("DELTA_BYTE_ARRAY prefix longer than the previous value"))?;
        let mut v = prev[..pl].to_vec();
        v.extend_from_slice(s.as_bytes());
        out.push(String::from_utf8_lossy(&v).into_owned());
        prev = v;
    }
    Ok(out)
}

/// One leaf column of the (possibly nested) schema.
struct ColumnSpec {
    name: String,
    phys: Phys,
    max_def: u16,
    max_rep: u16,
    /// Definition level at which an element of the innermost repeated field exists.
    rep_def: u16,
}

/// Levels and present values accumulated across row groups for one leaf.
struct Leaf {
    defs: Vec<u16>,
    reps: Vec<u16>,
    vals: Values,
}

fn levels(d: &[u8], max: u16, n: usize) -> Result<Vec<u16>> {
    if max == 0 {
        return Ok(vec![0; n]);
    }
    Ok(rle_decode(d, bit_width(max as u64), n)?
        .into_iter()
        .map(|v| v as u16)
        .collect())
}

/// Absolute byte range `(start, end)` of a column chunk in the file.
fn chunk_range(meta: &TValue) -> Result<(usize, usize)> {
    let start = meta
        .int(11)
        .filter(|&o| o > 0)
        .unwrap_or(meta.req_int(9, "data_page_offset")?);
    let start = usize::try_from(start).map_err(|_| bad("negative column chunk offset"))?;
    let total = usize::try_from(meta.req_int(7, "total_compressed_size")?)
        .map_err(|_| bad("negative column chunk size"))?;
    let end = start
        .checked_add(total)
        .ok_or_else(|| bad("column chunk outside the file"))?;
    Ok((start, end))
}

/// Read one column chunk. `file` holds the file's bytes starting at absolute offset `base`
/// (0 for a whole file; a row group's window when streaming).
fn read_chunk(
    file: &[u8],
    base: usize,
    meta: &TValue,
    spec: &ColumnSpec,
    leaf: &mut Leaf,
) -> Result<()> {
    let codec = meta.req_int(4, "codec")?;
    let num_values = meta.req_len(5, "num_values")?;
    let (start, end) = chunk_range(meta)?;
    let start = start
        .checked_sub(base)
        .ok_or_else(|| bad("column chunk outside its row group"))?;
    let total = end - base - start;
    let end = start
        .checked_add(total)
        .filter(|&e| e <= file.len())
        .ok_or_else(|| bad("column chunk outside the file"))?;
    let mut p = start;
    let mut dict: Option<Values> = None;
    let mut seen = 0usize;
    while seen < num_values && p < end {
        let mut r = TReader { d: &file[..end], p };
        let ph = r.read_struct()?;
        p = r.p;
        let ptype = ph.req_int(1, "page type")?;
        let usize_ = ph.req_len(2, "uncompressed size")?;
        let csize = ph.req_len(3, "compressed size")?;
        let body = file
            .get(p..p.saturating_add(csize))
            .filter(|_| p + csize <= end)
            .ok_or_else(|| bad("page outside the column chunk"))?;
        p += csize;
        match ptype {
            2 => {
                let dh = ph
                    .field(7)
                    .ok_or_else(|| bad("missing dictionary page header"))?;
                let n = dh.req_len(1, "dictionary size")?;
                dict = Some(plain(&decompress(codec, body, usize_)?, spec.phys, n)?);
            }
            0 | 3 => {
                let v2 = ptype == 3;
                let h = ph
                    .field(if v2 { 8 } else { 5 })
                    .ok_or_else(|| bad("missing data page header"))?;
                let n = h.req_len(1, "num_values")?;
                if n > num_values - seen {
                    return Err(bad("data page holds more values than its column chunk"));
                }
                let enc = h.req_int(if v2 { 4 } else { 2 }, "encoding")?;
                let (reps, defs, values_bytes): (Vec<u16>, Vec<u16>, Vec<u8>) = if v2 {
                    let dl = h.req_len(5, "definition_levels_byte_length")?;
                    let rl = h.req_len(6, "repetition_levels_byte_length")?;
                    let lv = body
                        .get(..rl.saturating_add(dl))
                        .ok_or_else(|| bad("truncated levels"))?;
                    let compressed = !matches!(h.field(7), Some(TValue::Bool(false)));
                    let rest = &body[rl + dl..];
                    let vals = if compressed {
                        decompress(codec, rest, usize_.saturating_sub(rl + dl))?
                    } else {
                        rest.to_vec()
                    };
                    (
                        levels(&lv[..rl], spec.max_rep, n)?,
                        levels(&lv[rl..], spec.max_def, n)?,
                        vals,
                    )
                } else {
                    let page = decompress(codec, body, usize_)?;
                    let mut q = 0usize;
                    let mut take = |max: u16| -> Result<Vec<u16>> {
                        if max == 0 {
                            return Ok(vec![0; n]);
                        }
                        let l = page.get(q..q + 4).ok_or_else(|| bad("truncated levels"))?;
                        let len = u32::from_le_bytes(l.try_into().expect("4")) as usize;
                        let lv = page
                            .get(q + 4..(q + 4).saturating_add(len))
                            .ok_or_else(|| bad("truncated levels"))?;
                        q += 4 + len;
                        levels(lv, max, n)
                    };
                    let reps = take(spec.max_rep)?;
                    let defs = take(spec.max_def)?;
                    (reps, defs, page[q..].to_vec())
                };
                let present = defs.iter().filter(|&&d| d == spec.max_def).count();
                let vals = match enc {
                    0 => plain(&values_bytes, spec.phys, present)?,
                    2 | 8 => {
                        let dict = dict
                            .as_ref()
                            .ok_or_else(|| bad("dictionary-encoded page without a dictionary"))?;
                        let bw = *values_bytes.first().unwrap_or(&0) as u32;
                        let idx = if present == 0 {
                            vec![]
                        } else {
                            rle_decode(&values_bytes[1..], bw, present)?
                        };
                        let pick = |i: u32| -> Result<usize> {
                            Some(i as usize)
                                .filter(|&i| i < dict.len())
                                .ok_or_else(|| bad("dictionary index out of range"))
                        };
                        match dict {
                            Values::Num(d) => Values::Num(
                                idx.iter()
                                    .map(|&i| pick(i).map(|i| d[i]))
                                    .collect::<Result<_>>()?,
                            ),
                            Values::Str(d) => Values::Str(
                                idx.iter()
                                    .map(|&i| pick(i).map(|i| d[i].clone()))
                                    .collect::<Result<_>>()?,
                            ),
                        }
                    }
                    3 if spec.phys == Phys::Boolean => {
                        // RLE values always carry a 4-byte length prefix (v1 and v2 pages).
                        let d = values_bytes
                            .get(4..)
                            .ok_or_else(|| bad("truncated RLE booleans"))?;
                        Values::Num(
                            rle_decode(d, 1, present)?
                                .into_iter()
                                .map(|v| v as f64)
                                .collect(),
                        )
                    }
                    5 if matches!(spec.phys, Phys::Int32 | Phys::Int64) => Values::Num(
                        delta_binary_packed(&values_bytes, present)?
                            .0
                            .into_iter()
                            .map(|v| {
                                if spec.phys == Phys::Int32 {
                                    v as i32 as f64
                                } else {
                                    v as f64
                                }
                            })
                            .collect(),
                    ),
                    6 if spec.phys == Phys::ByteArray => {
                        Values::Str(delta_length_byte_array(&values_bytes, present)?.0)
                    }
                    7 if matches!(spec.phys, Phys::ByteArray | Phys::Fixed(_)) => {
                        let v = delta_byte_array(&values_bytes, present)?;
                        if let Phys::Fixed(_) = spec.phys {
                            Values::Str(v.iter().map(|s| hex(s.as_bytes())).collect())
                        } else {
                            Values::Str(v)
                        }
                    }
                    9 => byte_stream_split(&values_bytes, spec.phys, present)?,
                    e => {
                        return Err(DsmlError::unsupported(format!(
                            "Parquet encoding {e} is not supported for column `{}`",
                            spec.name
                        )))
                    }
                };
                if vals.len() != present {
                    return Err(bad("too few values in page"));
                }
                match (&mut leaf.vals, vals) {
                    (Values::Num(a), Values::Num(b)) => a.extend(b),
                    (Values::Str(a), Values::Str(b)) => a.extend(b),
                    _ => return Err(bad("value type does not match the column")),
                }
                leaf.defs.extend(defs);
                leaf.reps.extend(reps);
                seen += n;
            }
            _ => {} // index pages are skipped
        }
    }
    if seen != num_values {
        return Err(bad(format!(
            "column `{}` has {seen} values, metadata says {num_values}",
            spec.name
        )));
    }
    Ok(())
}

fn json_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// Turn a leaf's levels and values into a DataFrame column.
fn finish_leaf(spec: &ColumnSpec, leaf: Leaf) -> Result<Column> {
    let Leaf { defs, reps, vals } = leaf;
    if spec.max_rep == 0 {
        return Ok(match vals {
            Values::Num(v) => {
                let mut it = v.into_iter();
                Column::Numeric(
                    defs.iter()
                        .map(|&d| {
                            if d == spec.max_def {
                                it.next().unwrap_or(f64::NAN)
                            } else {
                                f64::NAN
                            }
                        })
                        .collect(),
                )
            }
            Values::Str(v) => {
                let mut it = v.into_iter();
                Column::Categorical(
                    defs.iter()
                        .map(|&d| if d == spec.max_def { it.next() } else { None })
                        .collect(),
                )
            }
        });
    }
    if spec.max_rep > 1 {
        return Err(DsmlError::unsupported(format!(
            "column `{}` is nested more than one list deep",
            spec.name
        )));
    }
    // One level of repetition: each row becomes a JSON-style list string.
    let fmt: Box<dyn Fn(usize) -> String> = match &vals {
        Values::Num(v) => Box::new(move |i| {
            let x = v[i];
            if x.fract() == 0.0 && x.abs() < 1e15 {
                format!("{x:.1}")
            } else {
                format!("{x}")
            }
        }),
        Values::Str(v) => Box::new(move |i| json_str(&v[i])),
    };
    let mut rows: Vec<Option<String>> = vec![];
    let mut cur: Option<Vec<String>> = None;
    let mut vi = 0usize;
    let flush = |rows: &mut Vec<Option<String>>, cur: Option<Vec<String>>| {
        rows.push(cur.map(|items| format!("[{}]", items.join(", "))));
    };
    for (k, (&d, &r)) in defs.iter().zip(&reps).enumerate() {
        if r == 0 {
            if k > 0 {
                flush(&mut rows, cur.take());
            }
            cur = if d + 1 < spec.rep_def {
                None
            } else {
                Some(vec![])
            };
        }
        if d >= spec.rep_def {
            let item = if d == spec.max_def {
                vi += 1;
                fmt(vi - 1)
            } else {
                "null".to_string()
            };
            cur.get_or_insert_with(Vec::new).push(item);
        }
    }
    if !defs.is_empty() {
        flush(&mut rows, cur);
    }
    Ok(Column::Categorical(rows))
}

struct SchemaNode {
    name: String,
    rep: i64,
    children: usize,
    el: usize,
}

/// Walk the flattened schema depth-first, producing one spec per leaf.
fn leaves(schema: &[TValue]) -> Result<Vec<ColumnSpec>> {
    let nodes: Vec<SchemaNode> = schema
        .iter()
        .enumerate()
        .map(|(i, el)| {
            Ok(SchemaNode {
                name: el
                    .string(4)
                    .ok_or_else(|| bad("schema element without a name"))?,
                rep: el.int(3).unwrap_or(0),
                children: el.int(5).unwrap_or(0).max(0) as usize,
                el: i,
            })
        })
        .collect::<Result<_>>()?;
    let mut out = vec![];
    // stack entries: (node index, path, def, rep, rep_def, repeated-node path length, children left)
    fn walk(
        nodes: &[SchemaNode],
        schema: &[TValue],
        i: &mut usize,
        path: &mut Vec<String>,
        st: (u16, u16, u16, Option<usize>),
        out: &mut Vec<(ColumnSpec, Option<usize>, Vec<String>)>,
        depth: usize,
    ) -> Result<()> {
        if depth > 32 {
            return Err(bad("schema nested too deeply"));
        }
        let node = nodes
            .get(*i)
            .ok_or_else(|| bad("schema child count too large"))?;
        *i += 1;
        let (mut def, mut rep, mut rep_def, mut rep_at) = st;
        if node.rep >= 1 {
            def += 1;
        }
        if node.rep == 2 {
            rep += 1;
            rep_def = def;
            rep_at = Some(path.len());
        }
        path.push(node.name.clone());
        if node.children == 0 {
            let el = &schema[node.el];
            let phys = match el.req_int(1, "physical type")? {
                0 => Phys::Boolean,
                1 => Phys::Int32,
                2 => Phys::Int64,
                3 => Phys::Int96,
                4 => Phys::Float,
                5 => Phys::Double,
                6 => Phys::ByteArray,
                7 => Phys::Fixed(el.req_int(2, "type_length")?.max(0) as usize),
                t => return Err(bad(format!("unknown physical type {t}"))),
            };
            out.push((
                ColumnSpec {
                    name: path.join("."),
                    phys,
                    max_def: def,
                    max_rep: rep,
                    rep_def,
                },
                rep_at,
                path.clone(),
            ));
        } else {
            for _ in 0..node.children {
                walk(
                    nodes,
                    schema,
                    i,
                    path,
                    (def, rep, rep_def, rep_at),
                    out,
                    depth + 1,
                )?;
            }
        }
        path.pop();
        Ok(())
    }
    let root = nodes.first().ok_or_else(|| bad("empty schema"))?;
    let mut i = 1usize;
    let mut raw = vec![];
    for _ in 0..root.children {
        walk(
            &nodes,
            schema,
            &mut i,
            &mut vec![],
            (0, 0, 0, None),
            &mut raw,
            0,
        )?;
    }
    if i != nodes.len() {
        return Err(bad("schema child counts do not cover every element"));
    }
    // Name list columns after the field that holds the list, not its internal groups.
    let mut under_rep: BTreeMap<Vec<String>, usize> = BTreeMap::new();
    for (_, at, path) in &raw {
        if let Some(a) = at {
            *under_rep.entry(path[..=*a].to_vec()).or_default() += 1;
        }
    }
    for (mut spec, at, path) in raw {
        if let Some(a) = at {
            let holder = if a == 0 { &path[..1] } else { &path[..a] };
            let mut name = holder.join(".");
            if under_rep[&path[..=a].to_vec()] > 1 {
                name = format!("{name}.{}", path[a + 1..].join("."));
            }
            spec.name = name;
        }
        out.push(spec);
    }
    Ok(out)
}

/// Read a Parquet file into a [`DataFrame`].
///
/// Integer, float, boolean and INT96-timestamp (seconds since the epoch) columns become
/// numeric, with nulls as NaN; string and fixed-length columns become categorical. Struct
/// fields are flattened to dotted names (`point.x`). A column with one level of repetition
/// (a list) becomes a categorical column of JSON-style list strings such as `[1.0, 2.0]`;
/// a null list is `None`.
pub fn read_parquet(file: &[u8]) -> Result<DataFrame> {
    if file.len() < 12 || &file[..4] != MAGIC || &file[file.len() - 4..] != MAGIC {
        return Err(bad("missing PAR1 magic"));
    }
    let flen =
        u32::from_le_bytes(file[file.len() - 8..file.len() - 4].try_into().expect("4")) as usize;
    if flen > MAX_SECTION_BYTES || flen + 12 > file.len() {
        return Err(bad("footer length out of range"));
    }
    let footer = &file[file.len() - 8 - flen..file.len() - 8];
    let meta = TReader { d: footer, p: 0 }.read_struct()?;
    let specs = leaves(meta.list(2))?;
    let groups = meta.list(4);
    for rg in groups {
        let chunks = rg.list(1);
        if chunks.len() != specs.len() {
            return Err(bad("row group column count does not match the schema"));
        }
        if chunks.iter().any(|c| c.string(1).is_some()) {
            return Err(DsmlError::unsupported(
                "Parquet column chunks in external files are not supported",
            ));
        }
    }
    let n_rows = meta.req_len(3, "num_rows")?;
    // columns are independent: decode each one (across all row groups) in parallel
    let threads = if file.len() > 1 << 20 {
        dsml_core::parallel::default_threads()
    } else {
        1
    };
    let decoded = dsml_core::parallel::par_range(specs.len(), threads, |j| -> Result<Column> {
        let spec = &specs[j];
        let mut leaf = Leaf {
            defs: vec![],
            reps: vec![],
            vals: if matches!(spec.phys, Phys::ByteArray | Phys::Fixed(_)) {
                Values::Str(vec![])
            } else {
                Values::Num(vec![])
            },
        };
        for rg in groups {
            let cm = rg.list(1)[j]
                .field(3)
                .ok_or_else(|| bad("column chunk without metadata"))?;
            read_chunk(file, 0, cm, spec, &mut leaf)?;
        }
        finish_leaf(spec, leaf)
    });
    let mut cols = vec![];
    for (spec, c) in specs.iter().zip(decoded) {
        let c = c?;
        if c.len() != n_rows {
            return Err(bad(format!(
                "column `{}` has {} rows, metadata says {n_rows}",
                spec.name,
                c.len()
            )));
        }
        cols.push((spec.name.clone(), c));
    }
    DataFrame::from_columns(cols)
}

/// Streams a Parquet file one row group at a time: only the footer and the current row
/// group's column chunks are held in memory, so files larger than RAM can be processed.
pub struct ParquetRowGroups {
    file: std::fs::File,
    specs: Vec<ColumnSpec>,
    groups: Vec<TValue>,
    next: usize,
}

impl ParquetRowGroups {
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = std::fs::File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len < 12 {
            return Err(bad("file too small for Parquet"));
        }
        let mut tail = [0u8; 8];
        file.seek(SeekFrom::Start((len - 8) as u64))?;
        file.read_exact(&mut tail)?;
        if &tail[4..] != MAGIC {
            return Err(bad("missing PAR1 magic"));
        }
        let flen = u32::from_le_bytes(tail[..4].try_into().expect("4")) as usize;
        if flen > MAX_SECTION_BYTES || flen + 12 > len {
            return Err(bad("footer length out of range"));
        }
        let mut footer = vec![0u8; flen];
        file.seek(SeekFrom::Start((len - 8 - flen) as u64))?;
        file.read_exact(&mut footer)?;
        let meta = TReader { d: &footer, p: 0 }.read_struct()?;
        let specs = leaves(meta.list(2))?;
        let groups = meta.list(4).to_vec();
        Ok(ParquetRowGroups {
            file,
            specs,
            groups,
            next: 0,
        })
    }

    /// Number of row groups.
    pub fn len(&self) -> usize {
        self.groups.len()
    }

    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    fn read_group(&mut self, rg: &TValue) -> Result<DataFrame> {
        use std::io::{Read, Seek, SeekFrom};
        let chunks = rg.list(1);
        if chunks.len() != self.specs.len() {
            return Err(bad("row group column count does not match the schema"));
        }
        let mut metas = vec![];
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for chunk in chunks {
            if chunk.string(1).is_some() {
                return Err(DsmlError::unsupported(
                    "Parquet column chunks in external files are not supported",
                ));
            }
            let cm = chunk
                .field(3)
                .ok_or_else(|| bad("column chunk without metadata"))?;
            let (a, b) = chunk_range(cm)?;
            lo = lo.min(a);
            hi = hi.max(b);
            metas.push(cm);
        }
        let flen = self.file.metadata()?.len() as usize;
        if metas.is_empty() || hi > flen || hi - lo > MAX_SECTION_BYTES {
            return Err(bad("row group outside the file"));
        }
        let mut window = vec![0u8; hi - lo];
        self.file.seek(SeekFrom::Start(lo as u64))?;
        self.file.read_exact(&mut window)?;
        let mut cols = vec![];
        for (cm, spec) in metas.into_iter().zip(&self.specs) {
            let mut leaf = Leaf {
                defs: vec![],
                reps: vec![],
                vals: if matches!(spec.phys, Phys::ByteArray | Phys::Fixed(_)) {
                    Values::Str(vec![])
                } else {
                    Values::Num(vec![])
                },
            };
            read_chunk(&window, lo, cm, spec, &mut leaf)?;
            cols.push((spec.name.clone(), finish_leaf(spec, leaf)?));
        }
        DataFrame::from_columns(cols)
    }
}

impl Iterator for ParquetRowGroups {
    type Item = Result<DataFrame>;
    fn next(&mut self) -> Option<Self::Item> {
        let rg = self.groups.get(self.next)?.clone();
        self.next += 1;
        Some(self.read_group(&rg))
    }
}

/// Read a Parquet file from disk.
pub fn read_parquet_file(path: impl AsRef<std::path::Path>) -> Result<DataFrame> {
    read_parquet(&std::fs::read(path)?)
}

// ---------------------------------------------------------------- writer

/// Compression codec for [`write_parquet`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParquetCodec {
    Uncompressed,
    Snappy,
    Gzip,
    /// LZ4_RAW (codec 7).
    Lz4Raw,
    /// ZSTD frames made of stored blocks: readable everywhere, no size reduction.
    Zstd,
}

impl ParquetCodec {
    fn id(self) -> i32 {
        match self {
            ParquetCodec::Uncompressed => 0,
            ParquetCodec::Snappy => 1,
            ParquetCodec::Gzip => 2,
            ParquetCodec::Lz4Raw => 7,
            ParquetCodec::Zstd => 6,
        }
    }
    fn apply(self, d: &[u8]) -> Vec<u8> {
        match self {
            ParquetCodec::Uncompressed => d.to_vec(),
            ParquetCodec::Snappy => snappy_compress(d),
            ParquetCodec::Gzip => gzip_compress(d),
            ParquetCodec::Lz4Raw => lz4_block_compress(d),
            ParquetCodec::Zstd => zstd_compress(d),
        }
    }
}

fn page_header(ptype: i32, raw: usize, comp: usize, f: impl FnOnce(&mut TWriter)) -> Vec<u8> {
    let mut w = TWriter::new();
    w.i32(1, ptype);
    w.i32(2, raw as i32);
    w.i32(3, comp as i32);
    f(&mut w);
    w.out.push(0);
    w.out
}

/// Write a [`DataFrame`] as a Parquet file (one row group).
pub fn write_parquet(df: &DataFrame, codec: ParquetCodec) -> Result<Vec<u8>> {
    write_parquet_grouped(df, codec, df.nrows().max(1))
}

/// Like [`write_parquet`], splitting the rows into row groups of at most `rows_per_group`
/// (readers such as [`ParquetRowGroups`] can then stream the file group by group).
pub fn write_parquet_grouped(
    df_all: &DataFrame,
    codec: ParquetCodec,
    rows_per_group: usize,
) -> Result<Vec<u8>> {
    let rows_per_group = rows_per_group.max(1);
    let total = df_all.nrows();
    let mut file = MAGIC.to_vec();
    struct ChunkMeta {
        name: String,
        phys: i32,
        encodings: Vec<i32>,
        offset: usize,
        dict_offset: Option<usize>,
        raw: usize,
        comp: usize,
    }
    let mut groups = vec![];
    let mut g0 = 0;
    loop {
        let g1 = (g0 + rows_per_group).min(total);
        let df = &df_all.select_rows(&(g0..g1).collect::<Vec<_>>());
        let n = df.nrows();
        let mut metas = vec![];
        for (name, col) in df.names().iter().zip(df.columns()) {
            let defs: Vec<u32> = match col {
                Column::Numeric(v) => v.iter().map(|x| u32::from(!x.is_nan())).collect(),
                Column::Categorical(v) => v.iter().map(|x| u32::from(x.is_some())).collect(),
            };
            let lv = rle_encode(&defs, 1);
            let mut page = (lv.len() as u32).to_le_bytes().to_vec();
            page.extend(lv);
            let chunk_start = file.len();
            let (mut raw_total, mut comp_total) = (0usize, 0usize);
            let mut dict_offset = None;
            let (phys, encodings) = match col {
                Column::Numeric(v) => {
                    for x in v.iter().filter(|x| !x.is_nan()) {
                        page.extend_from_slice(&x.to_le_bytes());
                    }
                    (5, vec![0, 3])
                }
                Column::Categorical(v) => {
                    let mut dict: Vec<&str> = vec![];
                    let mut index: BTreeMap<&str, u32> = BTreeMap::new();
                    let idx: Vec<u32> = v
                        .iter()
                        .flatten()
                        .map(|s| {
                            *index.entry(s.as_str()).or_insert_with(|| {
                                dict.push(s.as_str());
                                dict.len() as u32 - 1
                            })
                        })
                        .collect();
                    let mut dpage = vec![];
                    for s in &dict {
                        dpage.extend_from_slice(&(s.len() as u32).to_le_bytes());
                        dpage.extend_from_slice(s.as_bytes());
                    }
                    let dcomp = codec.apply(&dpage);
                    let dh = page_header(2, dpage.len(), dcomp.len(), |w| {
                        w.begin_struct(7);
                        w.i32(1, dict.len() as i32);
                        w.i32(2, 0); // PLAIN
                        w.end_struct();
                    });
                    dict_offset = Some(file.len());
                    raw_total += dh.len() + dpage.len();
                    comp_total += dh.len() + dcomp.len();
                    file.extend(dh);
                    file.extend(dcomp);
                    let bw = bit_width(dict.len().saturating_sub(1) as u64).max(1);
                    page.push(bw as u8);
                    page.extend(rle_encode(&idx, bw));
                    (6, vec![0, 3, 8])
                }
            };
            let offset = file.len();
            let comp = codec.apply(&page);
            let enc = if phys == 6 { 8 } else { 0 };
            let h = page_header(0, page.len(), comp.len(), |w| {
                w.begin_struct(5);
                w.i32(1, n as i32);
                w.i32(2, enc);
                w.i32(3, 3); // RLE definition levels
                w.i32(4, 3);
                w.end_struct();
            });
            raw_total += h.len() + page.len();
            comp_total += h.len() + comp.len();
            file.extend(h);
            file.extend(comp);
            debug_assert_eq!(file.len() - chunk_start, comp_total);
            metas.push(ChunkMeta {
                name: name.clone(),
                phys,
                encodings,
                offset,
                dict_offset,
                raw: raw_total,
                comp: comp_total,
            });
        }
        groups.push((n, metas));
        g0 = g1;
        if g0 >= total {
            break;
        }
    }
    let metas = &groups[0].1;
    // FileMetaData
    let mut w = TWriter::new();
    w.i32(1, 1);
    w.list_header(2, metas.len() + 1, 12);
    w.begin_list_elem_struct();
    w.binary(4, b"schema");
    w.i32(5, metas.len() as i32);
    w.end_struct();
    for m in metas {
        w.begin_list_elem_struct();
        w.i32(1, m.phys);
        w.i32(3, 1); // OPTIONAL
        w.binary(4, m.name.as_bytes());
        if m.phys == 6 {
            w.i32(6, 0); // converted type UTF8
            w.begin_struct(10); // logicalType
            w.begin_struct(1); // STRING
            w.end_struct();
            w.end_struct();
        }
        w.end_struct();
    }
    w.i64(3, total as i64);
    w.list_header(4, groups.len(), 12);
    for (n, metas) in &groups {
        let n = *n;
        w.begin_list_elem_struct();
        w.list_header(1, metas.len(), 12);
        for m in metas {
            w.begin_list_elem_struct();
            w.i64(2, m.offset as i64);
            w.begin_struct(3);
            w.i32(1, m.phys);
            w.list_header(2, m.encodings.len(), 5);
            for &e in &m.encodings {
                w.zigzag(e as i64);
            }
            w.list_header(3, 1, 8);
            w.varint(m.name.len() as u64);
            w.out.extend_from_slice(m.name.as_bytes());
            w.i32(4, codec.id());
            w.i64(5, n as i64);
            w.i64(6, m.raw as i64);
            w.i64(7, m.comp as i64);
            w.i64(9, m.offset as i64);
            if let Some(d) = m.dict_offset {
                w.i64(11, d as i64);
            }
            w.end_struct();
            w.end_struct();
        }
        w.i64(2, metas.iter().map(|m| m.raw as i64).sum());
        w.i64(3, n as i64);
        w.end_struct();
    }
    w.binary(6, b"dsml parquet writer");
    w.out.push(0);
    let footer = w.out;
    file.extend_from_slice(&footer);
    file.extend_from_slice(&(footer.len() as u32).to_le_bytes());
    file.extend_from_slice(MAGIC);
    Ok(file)
}

/// Write a [`DataFrame`] to a Parquet file on disk.
pub fn write_parquet_file(
    df: &DataFrame,
    path: impl AsRef<std::path::Path>,
    codec: ParquetCodec,
) -> Result<()> {
    std::fs::write(path, write_parquet(df, codec)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(n: usize) -> DataFrame {
        let num: Vec<f64> = (0..n)
            .map(|i| {
                if i % 7 == 3 {
                    f64::NAN
                } else {
                    i as f64 * 0.5 - 3.0
                }
            })
            .collect();
        let cat: Vec<Option<String>> = (0..n)
            .map(|i| {
                if i % 11 == 5 {
                    None
                } else {
                    Some(["red", "green", "blue", "ünïcode"][i % 4].to_string())
                }
            })
            .collect();
        let runs: Vec<Option<String>> = (0..n)
            .map(|i| {
                Some(if i < n / 2 {
                    "a".to_string()
                } else {
                    "b".to_string()
                })
            })
            .collect();
        DataFrame::from_columns(vec![
            ("x".into(), Column::Numeric(num)),
            ("colour".into(), Column::Categorical(cat)),
            ("half".into(), Column::Categorical(runs)),
        ])
        .unwrap()
    }

    fn same(a: &DataFrame, b: &DataFrame) {
        assert_eq!(a.names(), b.names());
        for (ca, cb) in a.columns().iter().zip(b.columns()) {
            match (ca, cb) {
                (Column::Numeric(x), Column::Numeric(y)) => {
                    assert_eq!(x.len(), y.len());
                    assert!(x
                        .iter()
                        .zip(y)
                        .all(|(p, q)| p == q || (p.is_nan() && q.is_nan())));
                }
                (Column::Categorical(x), Column::Categorical(y)) => assert_eq!(x, y),
                _ => panic!("column kinds differ"),
            }
        }
    }

    #[test]
    fn roundtrips_with_every_codec() {
        for n in [0, 1, 9, 1000] {
            let df = frame(n);
            for codec in [
                ParquetCodec::Uncompressed,
                ParquetCodec::Snappy,
                ParquetCodec::Gzip,
                ParquetCodec::Lz4Raw,
                ParquetCodec::Zstd,
            ] {
                let bytes = write_parquet(&df, codec).unwrap();
                same(&df, &read_parquet(&bytes).unwrap());
            }
        }
    }

    #[test]
    fn rle_hybrid_roundtrips() {
        let mut r = dsml_core::Rng::new(1);
        for bw in [1u32, 3, 8, 13] {
            let vals: Vec<u32> = (0..500)
                .map(|i| {
                    if i % 50 < 20 {
                        1
                    } else {
                        r.gen_range(1 << bw) as u32
                    }
                })
                .collect();
            assert_eq!(
                rle_decode(&rle_encode(&vals, bw), bw, vals.len()).unwrap(),
                vals
            );
        }
    }

    #[test]
    fn rejects_corrupt_files() {
        let mut bytes = write_parquet(&frame(50), ParquetCodec::Snappy).unwrap();
        assert!(read_parquet(&bytes[..bytes.len() - 1]).is_err());
        let n = bytes.len();
        bytes[n - 8] = 0xFF; // footer length out of range
        assert!(read_parquet(&bytes).is_err());
        let mut b2 = write_parquet(&frame(50), ParquetCodec::Uncompressed).unwrap();
        for i in 4..40 {
            b2[i] ^= 0x5A; // scramble the first page
        }
        assert!(read_parquet(&b2).is_err());
    }

    #[test]
    fn row_groups_stream_one_at_a_time() {
        let df = frame(1000);
        let bytes = write_parquet_grouped(&df, ParquetCodec::Snappy, 300).unwrap();
        assert_eq!(
            format!("{:?}", read_parquet(&bytes).unwrap()),
            format!("{df:?}")
        );
        let path = std::env::temp_dir().join(format!("dsml-rg-{}.parquet", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let it = ParquetRowGroups::open(&path).unwrap();
        assert_eq!(it.len(), 4);
        let parts: Vec<DataFrame> = it.map(|g| g.unwrap()).collect();
        assert_eq!(
            parts.iter().map(|p| p.nrows()).collect::<Vec<_>>(),
            vec![300, 300, 300, 100]
        );
        assert_eq!(
            format!("{:?}", parts[3]),
            format!("{:?}", df.select_rows(&(900..1000).collect::<Vec<_>>()))
        );
        let _ = std::fs::remove_file(path);
    }
}
