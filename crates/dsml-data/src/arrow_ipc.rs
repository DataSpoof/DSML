//! Apache Arrow IPC (Feather v2 / `.arrow`) reading and writing for flat tables, std-only.
//!
//! Both the *file* format (`ARROW1` magic + footer) and the *streaming* format are supported.
//! The FlatBuffers metadata is decoded with a bounds-checked reader written for this module, and
//! every offset is validated before use.
//!
//! **Reader:** Int8/16/32/64, UInt8/16/32/64, Float16/32/64, Bool, Utf8 and LargeUtf8 columns,
//! with or without validity bitmaps, across any number of record batches. Struct columns are
//! flattened to dotted names (`point.x`); List / LargeList columns of primitive values become
//! JSON-style list strings (`[1.0, 2.0]`). LZ4-frame and ZSTD body compression is supported.
//! Dictionary-encoded columns, lists of nested values, Map, Union and temporal types are
//! rejected with an `Unsupported` error.
//!
//! **Writer:** numeric columns are written as nullable Float64 (NaN becomes null) and categorical
//! columns as nullable Utf8, in a single record batch.

use crate::frame::{Column, DataFrame};
use dsml_core::compress::{lz4_frame_decompress, zstd_decompress};
use dsml_core::{DsmlError, Result};

const FILE_MAGIC: &[u8; 6] = b"ARROW1";
const CONT: u32 = 0xFFFF_FFFF;

fn bad(msg: impl std::fmt::Display) -> DsmlError {
    DsmlError::serialization(format!("invalid Arrow IPC data: {msg}"))
}

// ---------------------------------------------------------------- FlatBuffers reader

#[derive(Clone, Copy)]
struct Fb<'a> {
    b: &'a [u8],
}

impl<'a> Fb<'a> {
    fn bytes<const N: usize>(&self, p: usize) -> Result<[u8; N]> {
        self.b
            .get(p..p.checked_add(N).ok_or_else(|| bad("offset overflow"))?)
            .map(|s| s.try_into().expect("N"))
            .ok_or_else(|| bad("flatbuffer offset out of range"))
    }
    fn u8(&self, p: usize) -> Result<u8> {
        Ok(self.bytes::<1>(p)?[0])
    }
    fn u16(&self, p: usize) -> Result<u16> {
        Ok(u16::from_le_bytes(self.bytes(p)?))
    }
    fn i16(&self, p: usize) -> Result<i16> {
        Ok(i16::from_le_bytes(self.bytes(p)?))
    }
    fn u32(&self, p: usize) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(p)?))
    }
    fn i32(&self, p: usize) -> Result<i32> {
        Ok(i32::from_le_bytes(self.bytes(p)?))
    }
    fn i64(&self, p: usize) -> Result<i64> {
        Ok(i64::from_le_bytes(self.bytes(p)?))
    }
    fn deref(&self, p: usize) -> Result<usize> {
        p.checked_add(self.u32(p)? as usize)
            .filter(|&q| q < self.b.len())
            .ok_or_else(|| bad("flatbuffer reference out of range"))
    }
    fn root(&self) -> Result<usize> {
        self.deref(0)
    }
    /// Absolute position of field `id` of the table at `t`, if present.
    fn field(&self, t: usize, id: usize) -> Result<Option<usize>> {
        let vt = t as i64 - self.i32(t)? as i64;
        if vt < 0 {
            return Err(bad("vtable out of range"));
        }
        let vt = vt as usize;
        let vsize = self.u16(vt)? as usize;
        if 4 + 2 * id + 2 > vsize {
            return Ok(None);
        }
        let off = self.u16(vt + 4 + 2 * id)? as usize;
        Ok(if off == 0 { None } else { Some(t + off) })
    }
    fn table(&self, t: usize, id: usize) -> Result<Option<usize>> {
        self.field(t, id)?.map(|p| self.deref(p)).transpose()
    }
    fn scalar_u8(&self, t: usize, id: usize, default: u8) -> Result<u8> {
        self.field(t, id)?.map_or(Ok(default), |p| self.u8(p))
    }
    fn scalar_i64(&self, t: usize, id: usize) -> Result<i64> {
        self.field(t, id)?.map_or(Ok(0), |p| self.i64(p))
    }
    /// (start, len) of a vector field with elements of `elem` bytes.
    fn vector(&self, t: usize, id: usize, elem: usize) -> Result<(usize, usize)> {
        let Some(p) = self.field(t, id)? else {
            return Ok((0, 0));
        };
        let v = self.deref(p)?;
        let n = self.u32(v)? as usize;
        let start = v + 4;
        if n.checked_mul(elem)
            .and_then(|x| x.checked_add(start))
            .map_or(true, |e| e > self.b.len())
        {
            return Err(bad("flatbuffer vector out of range"));
        }
        Ok((start, n))
    }
    fn string(&self, t: usize, id: usize) -> Result<String> {
        let (s, n) = self.vector(t, id, 1)?;
        Ok(String::from_utf8_lossy(&self.b[s..s + n]).into_owned())
    }
}

// ---------------------------------------------------------------- FlatBuffers builder (front-to-back)

enum Val {
    U8(u8),
    I16(i16),
    I64(i64),
    Obj(Box<Obj>),
}

enum Obj {
    Table(Vec<(usize, Val)>),
    Str(String),
    Tables(Vec<Obj>),
    /// Vector of fixed-size structs, already serialised (8-byte aligned elements).
    Structs(Vec<u8>, usize),
}

fn align(buf: &mut Vec<u8>, to: usize, offset: usize) {
    while (buf.len() + offset) % to != 0 {
        buf.push(0);
    }
}

fn patch(buf: &mut [u8], at: usize, target: usize) {
    buf[at..at + 4].copy_from_slice(&((target - at) as u32).to_le_bytes());
}

/// Serialise `o`, returning its position (the position a uoffset should point at).
fn write_obj(buf: &mut Vec<u8>, o: &Obj) -> usize {
    match o {
        Obj::Str(s) => {
            align(buf, 4, 0);
            let p = buf.len();
            buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
            buf.push(0);
            p
        }
        Obj::Structs(bytes, n) => {
            align(buf, 8, 4); // elements must be 8-aligned
            let p = buf.len();
            buf.extend_from_slice(&(*n as u32).to_le_bytes());
            buf.extend_from_slice(bytes);
            p
        }
        Obj::Tables(items) => {
            align(buf, 4, 0);
            let p = buf.len();
            buf.extend_from_slice(&(items.len() as u32).to_le_bytes());
            let slots: Vec<usize> = items
                .iter()
                .map(|_| {
                    buf.extend_from_slice(&[0; 4]);
                    buf.len() - 4
                })
                .collect();
            for (slot, item) in slots.into_iter().zip(items) {
                let q = write_obj(buf, item);
                patch(buf, slot, q);
            }
            p
        }
        Obj::Table(fields) => {
            let n_ids = fields.iter().map(|(id, _)| id + 1).max().unwrap_or(0);
            // layout: 8-byte fields first, then 4, 2, 1 (offsets count as 4)
            let size = |v: &Val| match v {
                Val::U8(_) => 1,
                Val::I16(_) => 2,
                Val::Obj(_) => 4,
                Val::I64(_) => 8,
            };
            let mut order: Vec<usize> = (0..fields.len()).collect();
            order.sort_by_key(|&i| std::cmp::Reverse(size(&fields[i].1)));
            let mut rel = vec![0usize; fields.len()];
            // The table starts at an address ≡ 4 (mod 8), so the field at `rel` sits at an
            // address ≡ rel − 4 (mod 8). Align `rel − 4` to the field size; flatbuffers
            // verifiers (pyarrow's included) reject misaligned scalars.
            let mut cur = 4usize; // after the soffset
            for &i in &order {
                let s = size(&fields[i].1);
                cur = 4 + (cur - 4).div_ceil(s) * s;
                rel[i] = cur;
                cur += s;
            }
            let tsize = cur.div_ceil(4) * 4;
            // vtable
            align(buf, 2, 0);
            let vt = buf.len();
            buf.extend_from_slice(&((4 + 2 * n_ids) as u16).to_le_bytes());
            buf.extend_from_slice(&(tsize as u16).to_le_bytes());
            let mut offs = vec![0u16; n_ids];
            for (i, (id, _)) in fields.iter().enumerate() {
                offs[*id] = rel[i] as u16;
            }
            for o in offs {
                buf.extend_from_slice(&o.to_le_bytes());
            }
            align(buf, 8, 4);
            let t = buf.len();
            buf.extend_from_slice(&((t - vt) as i32).to_le_bytes());
            buf.resize(t + tsize, 0);
            let mut pending = vec![];
            for (i, (_, v)) in fields.iter().enumerate() {
                let at = t + rel[i];
                match v {
                    Val::U8(x) => buf[at] = *x,
                    Val::I16(x) => buf[at..at + 2].copy_from_slice(&x.to_le_bytes()),
                    Val::I64(x) => buf[at..at + 8].copy_from_slice(&x.to_le_bytes()),
                    Val::Obj(o) => pending.push((at, o)),
                }
            }
            for (at, o) in pending {
                let q = write_obj(buf, o);
                patch(buf, at, q);
            }
            t
        }
    }
}

fn finish_fb(root: &Obj) -> Vec<u8> {
    let mut buf = vec![0u8; 4];
    let p = write_obj(&mut buf, root);
    patch(&mut buf, 0, p);
    align(&mut buf, 8, 0);
    buf
}

fn obj(o: Obj) -> Val {
    Val::Obj(Box::new(o))
}

// ---------------------------------------------------------------- schema

#[derive(Clone, Copy, Debug, PartialEq)]
enum AType {
    Int { bits: u32, signed: bool },
    Float(u32),
    Bool,
    Utf8 { large: bool },
}

#[derive(Clone, Debug)]
enum ANode {
    Prim(AType),
    Struct(Vec<AField>),
    List { large: bool, child: Box<AField> },
}

#[derive(Clone, Debug)]
struct AField {
    name: String,
    node: ANode,
}

const TYPE_NAMES: [&str; 22] = [
    "NONE",
    "Null",
    "Int",
    "FloatingPoint",
    "Binary",
    "Utf8",
    "Bool",
    "Decimal",
    "Date",
    "Time",
    "Timestamp",
    "Interval",
    "List",
    "Struct",
    "Union",
    "FixedSizeBinary",
    "FixedSizeList",
    "Map",
    "Duration",
    "LargeBinary",
    "LargeUtf8",
    "LargeList",
];

fn parse_field(fb: Fb, f: usize, depth: usize) -> Result<AField> {
    if depth > 16 {
        return Err(bad("schema nested too deeply"));
    }
    let name = fb.string(f, 0)?;
    if fb.field(f, 4)?.is_some() {
        return Err(DsmlError::unsupported(format!(
            "dictionary-encoded Arrow column `{name}` is not supported"
        )));
    }
    let tt = fb.scalar_u8(f, 2, 0)?;
    let tt_table = fb.table(f, 3)?;
    let children = || -> Result<Vec<AField>> {
        let (start, n) = fb.vector(f, 5, 4)?;
        (0..n)
            .map(|i| parse_field(fb, fb.deref(start + 4 * i)?, depth + 1))
            .collect()
    };
    let node = match tt {
        2 => {
            let t = tt_table.ok_or_else(|| bad("Int without parameters"))?;
            let bits = fb.field(t, 0)?.map_or(Ok(0), |p| fb.i32(p))? as u32;
            if ![8, 16, 32, 64].contains(&bits) {
                return Err(bad("bad integer width"));
            }
            ANode::Prim(AType::Int {
                bits,
                signed: fb.scalar_u8(t, 1, 0)? != 0,
            })
        }
        3 => {
            let t = tt_table.ok_or_else(|| bad("FloatingPoint without parameters"))?;
            ANode::Prim(AType::Float(
                match fb.field(t, 0)?.map_or(Ok(0), |p| fb.i16(p))? {
                    0 => 16,
                    1 => 32,
                    2 => 64,
                    _ => return Err(bad("bad float precision")),
                },
            ))
        }
        5 => ANode::Prim(AType::Utf8 { large: false }),
        20 => ANode::Prim(AType::Utf8 { large: true }),
        6 => ANode::Prim(AType::Bool),
        13 => ANode::Struct(children()?),
        12 | 21 => {
            let mut c = children()?;
            if c.len() != 1 {
                return Err(bad("list type without exactly one child"));
            }
            if !matches!(c[0].node, ANode::Prim(_)) {
                return Err(DsmlError::unsupported(format!(
                    "Arrow column `{name}`: lists of nested values are not supported"
                )));
            }
            ANode::List {
                large: tt == 21,
                child: Box::new(c.remove(0)),
            }
        }
        other => {
            let n = TYPE_NAMES.get(other as usize).copied().unwrap_or("unknown");
            return Err(DsmlError::unsupported(format!(
                "Arrow type {n} (column `{name}`) is not supported"
            )));
        }
    };
    Ok(AField { name, node })
}

fn parse_schema(fb: Fb, schema: usize) -> Result<Vec<AField>> {
    let (start, n) = fb.vector(schema, 1, 4)?;
    (0..n)
        .map(|i| parse_field(fb, fb.deref(start + 4 * i)?, 0))
        .collect()
}

/// Output columns of a field: structs flatten to dotted names, lists become strings.
fn out_columns(f: &AField, prefix: &str, out: &mut Vec<(String, bool)>) {
    let name = if prefix.is_empty() {
        f.name.clone()
    } else {
        format!("{prefix}.{}", f.name)
    };
    match &f.node {
        ANode::Prim(t) => out.push((name, matches!(t, AType::Utf8 { .. }))),
        ANode::List { .. } => out.push((name, true)),
        ANode::Struct(ch) => {
            for c in ch {
                out_columns(c, &name, out);
            }
        }
    }
}

fn f16_to_f64(h: u16) -> f64 {
    let (s, e, m) = ((h >> 15) as i32, ((h >> 10) & 31) as i32, (h & 1023) as f64);
    let v = match e {
        0 => m * 2f64.powi(-24),
        31 => {
            if m == 0.0 {
                f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => (1.0 + m / 1024.0) * 2f64.powi(e - 15),
    };
    if s == 1 {
        -v
    } else {
        v
    }
}

enum Prim {
    Num(Vec<f64>),
    Str(Vec<Option<String>>),
}

/// Walks field nodes and buffers of one record batch in schema (pre-)order.
struct BatchReader<'a> {
    fb: Fb<'a>,
    ns: usize,
    nn: usize,
    node: usize,
    bufs: Vec<std::borrow::Cow<'a, [u8]>>,
    buf: usize,
    /// Upper bound on any field's length: every supported type stores at least one bit
    /// per row (data, offsets or bitmap), so a longer field is corrupt. Checked before
    /// any per-row allocation.
    max_rows: usize,
}

impl<'a> BatchReader<'a> {
    fn next_node(&mut self) -> Result<(usize, i64)> {
        if self.node >= self.nn {
            return Err(bad("too few field nodes"));
        }
        let len = self.fb.i64(self.ns + 16 * self.node)?;
        let nulls = self.fb.i64(self.ns + 16 * self.node + 8)?;
        self.node += 1;
        if len < 0 {
            return Err(bad("negative field length"));
        }
        let len = len as usize;
        if len > self.max_rows {
            return Err(bad(format!(
                "field length {len} is larger than its buffers can hold"
            )));
        }
        Ok((len, nulls))
    }
    fn next_buf(&mut self) -> Result<&[u8]> {
        let b = self
            .bufs
            .get(self.buf)
            .ok_or_else(|| bad("missing buffer"))?;
        self.buf += 1;
        Ok(b)
    }
    fn validity(&mut self, len: usize, nulls: i64) -> Result<Vec<bool>> {
        let v = self.next_buf()?;
        if nulls == 0 || v.is_empty() {
            return Ok(vec![true; len]);
        }
        if v.len() < len.div_ceil(8) {
            return Err(bad("validity bitmap too short"));
        }
        Ok((0..len).map(|i| (v[i / 8] >> (i % 8)) & 1 == 1).collect())
    }

    fn prim(&mut self, ty: AType) -> Result<(Prim, Vec<bool>)> {
        let (len, nulls) = self.next_node()?;
        let valid = self.validity(len, nulls)?;
        if let AType::Utf8 { large } = ty {
            let offs = self.next_buf()?.to_vec();
            let data = self.next_buf()?;
            let w = if large { 8 } else { 4 };
            if offs.len() < (len + 1) * w && len > 0 {
                return Err(bad("offsets buffer too short"));
            }
            let at = |i: usize| -> i64 {
                if large {
                    i64::from_le_bytes(offs[8 * i..8 * i + 8].try_into().expect("8"))
                } else {
                    i32::from_le_bytes(offs[4 * i..4 * i + 4].try_into().expect("4")) as i64
                }
            };
            let mut out = Vec::with_capacity(len);
            for (i, &ok) in valid.iter().enumerate() {
                if !ok {
                    out.push(None);
                    continue;
                }
                let (a, b) = (at(i), at(i + 1));
                if a < 0 || b < a || b as usize > data.len() {
                    return Err(bad("string offsets out of range"));
                }
                out.push(Some(
                    String::from_utf8_lossy(&data[a as usize..b as usize]).into_owned(),
                ));
            }
            return Ok((Prim::Str(out), valid));
        }
        let data = self.next_buf()?;
        let width = match ty {
            AType::Int { bits, .. } => bits as usize / 8,
            AType::Float(b) => b as usize / 8,
            _ => 0,
        };
        if width > 0 && data.len() < len * width
            || ty == AType::Bool && data.len() < len.div_ceil(8)
        {
            return Err(bad("data buffer too short"));
        }
        let mut out = Vec::with_capacity(len);
        for (i, &ok) in valid.iter().enumerate() {
            if !ok {
                out.push(f64::NAN);
                continue;
            }
            let s = &data[i * width..(i + 1) * width];
            out.push(match ty {
                AType::Bool => ((data[i / 8] >> (i % 8)) & 1) as f64,
                AType::Int { bits: 8, signed } => {
                    if signed {
                        s[0] as i8 as f64
                    } else {
                        s[0] as f64
                    }
                }
                AType::Int { bits: 16, signed } => {
                    let v = u16::from_le_bytes([s[0], s[1]]);
                    if signed {
                        v as i16 as f64
                    } else {
                        v as f64
                    }
                }
                AType::Int { bits: 32, signed } => {
                    let v = u32::from_le_bytes(s.try_into().expect("4"));
                    if signed {
                        v as i32 as f64
                    } else {
                        v as f64
                    }
                }
                AType::Int { signed, .. } => {
                    let v = u64::from_le_bytes(s.try_into().expect("8"));
                    if signed {
                        v as i64 as f64
                    } else {
                        v as f64
                    }
                }
                AType::Float(16) => f16_to_f64(u16::from_le_bytes([s[0], s[1]])),
                AType::Float(32) => f32::from_le_bytes(s.try_into().expect("4")) as f64,
                _ => f64::from_le_bytes(s.try_into().expect("8")),
            });
        }
        Ok((Prim::Num(out), valid))
    }

    /// Decode `f`, appending its output columns (in [`out_columns`] order) to `cols`.
    fn field(
        &mut self,
        f: &AField,
        parent: Option<&[bool]>,
        cols: &mut std::slice::IterMut<'_, Column>,
    ) -> Result<usize> {
        match &f.node {
            ANode::Prim(ty) => {
                let (vals, _) = self.prim(*ty)?;
                let col = cols.next().ok_or_else(|| bad("column count mismatch"))?;
                let n = match (vals, col) {
                    (Prim::Num(v), Column::Numeric(c)) => {
                        let n = v.len();
                        c.extend(v.into_iter().enumerate().map(|(i, x)| {
                            if parent.is_some_and(|p| !p[i]) {
                                f64::NAN
                            } else {
                                x
                            }
                        }));
                        n
                    }
                    (Prim::Str(v), Column::Categorical(c)) => {
                        let n = v.len();
                        c.extend(v.into_iter().enumerate().map(|(i, x)| {
                            if parent.is_some_and(|p| !p[i]) {
                                None
                            } else {
                                x
                            }
                        }));
                        n
                    }
                    _ => return Err(bad("column kind mismatch")),
                };
                Ok(n)
            }
            ANode::Struct(children) => {
                let (len, nulls) = self.next_node()?;
                let mut valid = self.validity(len, nulls)?;
                if let Some(p) = parent {
                    for (v, &pv) in valid.iter_mut().zip(p) {
                        *v &= pv;
                    }
                }
                for c in children {
                    if self.field(c, Some(&valid), cols)? != len {
                        return Err(bad("struct child length differs from the struct"));
                    }
                }
                Ok(len)
            }
            ANode::List { large, child } => {
                let (len, nulls) = self.next_node()?;
                let valid = self.validity(len, nulls)?;
                let offs = self.next_buf()?.to_vec();
                let w = if *large { 8 } else { 4 };
                if len > 0 && offs.len() < (len + 1) * w {
                    return Err(bad("list offsets too short"));
                }
                let at = |i: usize| -> i64 {
                    if *large {
                        i64::from_le_bytes(offs[8 * i..8 * i + 8].try_into().expect("8"))
                    } else {
                        i32::from_le_bytes(offs[4 * i..4 * i + 4].try_into().expect("4")) as i64
                    }
                };
                let ANode::Prim(ty) = child.node else {
                    return Err(bad("nested list child"));
                };
                let (items, item_valid) = self.prim(ty)?;
                let fmt = |i: usize| -> String {
                    if !item_valid[i] {
                        return "null".into();
                    }
                    match &items {
                        Prim::Num(v) => {
                            let x = v[i];
                            if matches!(ty, AType::Int { .. }) {
                                format!("{}", x as i64)
                            } else if x.fract() == 0.0 && x.abs() < 1e15 {
                                format!("{x:.1}")
                            } else {
                                format!("{x}")
                            }
                        }
                        Prim::Str(v) => json_quote(v[i].as_deref().unwrap_or("")),
                    }
                };
                let col = cols.next().ok_or_else(|| bad("column count mismatch"))?;
                let Column::Categorical(c) = col else {
                    return Err(bad("column kind mismatch"));
                };
                let n_items = item_valid.len() as i64;
                for (i, &ok) in valid.iter().enumerate() {
                    if !ok || parent.is_some_and(|p| !p[i]) {
                        c.push(None);
                        continue;
                    }
                    let (a, b) = (at(i), at(i + 1));
                    if a < 0 || b < a || b > n_items {
                        return Err(bad("list offsets out of range"));
                    }
                    let parts: Vec<String> = (a as usize..b as usize).map(fmt).collect();
                    c.push(Some(format!("[{}]", parts.join(", "))));
                }
                Ok(len)
            }
        }
    }
}

fn json_quote(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for ch in s.chars() {
        match ch {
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

/// Largest decompressed buffer accepted from a compressed record batch.
const MAX_BUFFER: usize = 1 << 31;

fn read_batch(
    fb: Fb,
    rb: usize,
    body: &[u8],
    fields: &[AField],
    cols: &mut [Column],
) -> Result<()> {
    let codec = match fb.table(rb, 3)? {
        Some(c) => {
            if fb.scalar_u8(c, 1, 0)? != 0 {
                return Err(DsmlError::unsupported("Arrow body compression method"));
            }
            Some(fb.scalar_u8(c, 0, 0)?)
        }
        None => None,
    };
    let len = fb.scalar_i64(rb, 0)?;
    if len < 0 {
        return Err(bad("negative batch length"));
    }
    let len = len as usize;
    let (ns, nn) = fb.vector(rb, 1, 16)?;
    let (bs, nb) = fb.vector(rb, 2, 16)?;
    let mut bufs = Vec::with_capacity(nb);
    for i in 0..nb {
        let (off, l) = (fb.i64(bs + 16 * i)?, fb.i64(bs + 16 * i + 8)?);
        if off < 0 || l < 0 {
            return Err(bad("negative buffer offset"));
        }
        let raw = body
            .get(off as usize..(off as usize).saturating_add(l as usize))
            .ok_or_else(|| bad("buffer outside the message body"))?;
        bufs.push(match codec {
            Some(c) if !raw.is_empty() => {
                let n = i64::from_le_bytes(
                    raw.get(..8)
                        .ok_or_else(|| bad("compressed buffer without a length"))?
                        .try_into()
                        .expect("8"),
                );
                let rest = &raw[8..];
                if n == -1 {
                    std::borrow::Cow::Borrowed(rest)
                } else {
                    let n = usize::try_from(n)
                        .ok()
                        .filter(|&n| n <= MAX_BUFFER)
                        .ok_or_else(|| bad("compressed buffer length out of range"))?;
                    let out = match c {
                        0 => lz4_frame_decompress(rest, n)?,
                        1 => zstd_decompress(rest, n)?,
                        c => return Err(bad(format!("unknown compression codec {c}"))),
                    };
                    if out.len() != n {
                        return Err(bad("decompressed buffer has the wrong size"));
                    }
                    std::borrow::Cow::Owned(out)
                }
            }
            _ => std::borrow::Cow::Borrowed(raw),
        });
    }
    let max_rows = bufs
        .iter()
        .map(|b| b.len())
        .sum::<usize>()
        .saturating_mul(8)
        .saturating_add(8);
    let mut r = BatchReader {
        fb,
        ns,
        nn,
        node: 0,
        bufs,
        buf: 0,
        max_rows,
    };
    let mut it = cols.iter_mut();
    for f in fields {
        if r.field(f, None, &mut it)? != len {
            return Err(bad("field length differs from batch length"));
        }
    }
    if r.node != nn {
        return Err(bad("field node count does not match the schema"));
    }
    Ok(())
}

/// Read Arrow IPC data (file or streaming format) into a [`DataFrame`].
pub fn read_arrow_ipc(data: &[u8]) -> Result<DataFrame> {
    let mut p = 0usize;
    if data.len() >= 8 && &data[..6] == FILE_MAGIC {
        p = 8;
    }
    let mut names: Option<Vec<String>> = None;
    let mut fields: Vec<AField> = vec![];
    let mut cols: Vec<Column> = vec![];
    while p + 4 <= data.len() {
        let mut len = u32::from_le_bytes(data[p..p + 4].try_into().expect("4"));
        p += 4;
        if len == CONT {
            len = u32::from_le_bytes(
                data.get(p..p + 4)
                    .ok_or_else(|| bad("truncated message length"))?
                    .try_into()
                    .expect("4"),
            );
            p += 4;
        }
        if len == 0 {
            break; // end-of-stream
        }
        let meta = data
            .get(p..p + len as usize)
            .ok_or_else(|| bad("truncated message metadata"))?;
        p += len as usize;
        let fb = Fb { b: meta };
        let msg = fb.root()?;
        let htype = fb.scalar_u8(msg, 1, 0)?;
        let header = fb
            .table(msg, 2)?
            .ok_or_else(|| bad("message without header"))?;
        let body_len = fb.scalar_i64(msg, 3)?;
        if body_len < 0 {
            return Err(bad("negative body length"));
        }
        let body = data
            .get(p..p + body_len as usize)
            .ok_or_else(|| bad("truncated message body"))?;
        p += body_len as usize;
        match htype {
            1 => {
                fields = parse_schema(fb, header)?;
                let mut spec = vec![];
                for f in &fields {
                    out_columns(f, "", &mut spec);
                }
                cols = spec
                    .iter()
                    .map(|(_, s)| {
                        if *s {
                            Column::Categorical(vec![])
                        } else {
                            Column::Numeric(vec![])
                        }
                    })
                    .collect();
                names = Some(spec.into_iter().map(|(n, _)| n).collect());
            }
            3 => {
                if names.is_none() {
                    return Err(bad("record batch before schema"));
                }
                read_batch(fb, header, body, &fields, &mut cols)?;
            }
            2 => {
                return Err(DsmlError::unsupported(
                    "Arrow dictionary batches are not supported",
                ))
            }
            _ => {
                return Err(DsmlError::unsupported(format!(
                    "Arrow message type {htype} is not supported"
                )))
            }
        }
    }
    let names = names.ok_or_else(|| bad("no schema message"))?;
    DataFrame::from_columns(names.into_iter().zip(cols).collect())
}

/// Read an Arrow IPC file from disk.
pub fn read_arrow_file(path: impl AsRef<std::path::Path>) -> Result<DataFrame> {
    read_arrow_ipc(&std::fs::read(path)?)
}

// ---------------------------------------------------------------- writer

fn schema_obj(df: &DataFrame) -> Obj {
    let fields = df
        .names()
        .iter()
        .zip(df.columns())
        .map(|(name, col)| {
            let (tt, ty) = match col {
                Column::Numeric(_) => (3u8, Obj::Table(vec![(0, Val::I16(2))])),
                Column::Categorical(_) => (5u8, Obj::Table(vec![])),
            };
            Obj::Table(vec![
                (0, obj(Obj::Str(name.clone()))),
                (1, Val::U8(1)),
                (2, Val::U8(tt)),
                (3, obj(ty)),
                (5, obj(Obj::Tables(vec![]))),
            ])
        })
        .collect();
    Obj::Table(vec![(0, Val::I16(0)), (1, obj(Obj::Tables(fields)))])
}

fn message(htype: u8, header: Obj, body_len: usize) -> Vec<u8> {
    // MetadataVersion V5 = 4
    finish_fb(&Obj::Table(vec![
        (0, Val::I16(4)),
        (1, Val::U8(htype)),
        (2, obj(header)),
        (3, Val::I64(body_len as i64)),
    ]))
}

fn frame_message(out: &mut Vec<u8>, meta: &[u8], body: &[u8]) -> (usize, usize) {
    let start = out.len();
    out.extend_from_slice(&CONT.to_le_bytes());
    out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
    out.extend_from_slice(meta);
    out.extend_from_slice(body);
    (start, 8 + meta.len())
}

fn batch_message(df: &DataFrame) -> (Vec<u8>, Vec<u8>) {
    let n = df.nrows();
    let mut body = vec![];
    let mut nodes = vec![];
    let mut bufs = vec![];
    let push_buf = |body: &mut Vec<u8>, bytes: &[u8], bufs: &mut Vec<u8>| {
        let off = body.len();
        body.extend_from_slice(bytes);
        while body.len() % 8 != 0 {
            body.push(0);
        }
        bufs.extend_from_slice(&(off as i64).to_le_bytes());
        bufs.extend_from_slice(&(bytes.len() as i64).to_le_bytes());
    };
    let mut nbufs = 0;
    for col in df.columns() {
        let valid: Vec<bool> = match col {
            Column::Numeric(v) => v.iter().map(|x| !x.is_nan()).collect(),
            Column::Categorical(v) => v.iter().map(Option::is_some).collect(),
        };
        let nulls = valid.iter().filter(|v| !**v).count();
        nodes.extend_from_slice(&(n as i64).to_le_bytes());
        nodes.extend_from_slice(&(nulls as i64).to_le_bytes());
        let mut bitmap = vec![0u8; n.div_ceil(8)];
        for (i, &v) in valid.iter().enumerate() {
            if v {
                bitmap[i / 8] |= 1 << (i % 8);
            }
        }
        push_buf(&mut body, if nulls == 0 { &[] } else { &bitmap }, &mut bufs);
        match col {
            Column::Numeric(v) => {
                let bytes: Vec<u8> = v
                    .iter()
                    .flat_map(|x| (if x.is_nan() { 0.0 } else { *x }).to_le_bytes())
                    .collect();
                push_buf(&mut body, &bytes, &mut bufs);
                nbufs += 2;
            }
            Column::Categorical(v) => {
                let mut offs = vec![0i32];
                let mut data = vec![];
                for s in v {
                    if let Some(s) = s {
                        data.extend_from_slice(s.as_bytes());
                    }
                    offs.push(data.len() as i32);
                }
                let ob: Vec<u8> = offs.iter().flat_map(|o| o.to_le_bytes()).collect();
                push_buf(&mut body, &ob, &mut bufs);
                push_buf(&mut body, &data, &mut bufs);
                nbufs += 3;
            }
        }
    }
    let header = Obj::Table(vec![
        (0, Val::I64(n as i64)),
        (1, obj(Obj::Structs(nodes, df.ncols()))),
        (2, obj(Obj::Structs(bufs, nbufs))),
    ]);
    (message(3, header, body.len()), body)
}

/// Arrow IPC container format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArrowFormat {
    /// Random-access file format (`.arrow` / Feather v2).
    File,
    /// Streaming format.
    Stream,
}

/// Serialise a [`DataFrame`] as Arrow IPC (one record batch).
pub fn write_arrow_ipc(df: &DataFrame, format: ArrowFormat) -> Result<Vec<u8>> {
    if df.nrows() > i32::MAX as usize {
        return Err(DsmlError::invalid("too many rows for a single Arrow batch"));
    }
    let mut out = vec![];
    if format == ArrowFormat::File {
        out.extend_from_slice(FILE_MAGIC);
        out.extend_from_slice(&[0, 0]);
    }
    let schema_meta = message(1, schema_obj(df), 0);
    frame_message(&mut out, &schema_meta, &[]);
    let (bmeta, body) = batch_message(df);
    let (boff, blen) = frame_message(&mut out, &bmeta, &body);
    out.extend_from_slice(&CONT.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    if format == ArrowFormat::File {
        let mut block = vec![];
        block.extend_from_slice(&(boff as i64).to_le_bytes());
        block.extend_from_slice(&(blen as i32).to_le_bytes());
        block.extend_from_slice(&[0; 4]);
        block.extend_from_slice(&(body.len() as i64).to_le_bytes());
        let footer = finish_fb(&Obj::Table(vec![
            (0, Val::I16(4)),
            (1, obj(schema_obj(df))),
            (2, obj(Obj::Structs(vec![], 0))),
            (3, obj(Obj::Structs(block, 1))),
        ]));
        out.extend_from_slice(&footer);
        out.extend_from_slice(&(footer.len() as i32).to_le_bytes());
        out.extend_from_slice(FILE_MAGIC);
    }
    Ok(out)
}

/// Write a [`DataFrame`] to an Arrow IPC file on disk (file format).
pub fn write_arrow_file(df: &DataFrame, path: impl AsRef<std::path::Path>) -> Result<()> {
    std::fs::write(path, write_arrow_ipc(df, ArrowFormat::File)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huge_field_length_is_an_error_not_an_allocation() {
        // A batch claiming 2^40 rows with tiny buffers used to try to allocate ~1 TB and
        // abort the process (found by tests/fuzz_smoke.rs). It must be a clean error.
        let df = DataFrame::from_columns(vec![(
            "x".to_string(),
            Column::Numeric(vec![1.0, 2.0, 3.0]),
        )])
        .unwrap();
        let bytes = write_arrow_ipc(&df, ArrowFormat::Stream).unwrap();
        let mut hits = 0;
        // overwrite each 8-byte-aligned value equal to the row count (3) with 2^40
        for at in (0..bytes.len() - 8).step_by(8) {
            if bytes[at..at + 8] == 3i64.to_le_bytes() {
                let mut bad = bytes.clone();
                bad[at..at + 8].copy_from_slice(&(1i64 << 40).to_le_bytes());
                hits += 1;
                assert!(read_arrow_ipc(&bad).is_err());
            }
        }
        assert!(hits > 0, "row count not found in the encoded batch");
    }

    fn frame(n: usize) -> DataFrame {
        let num: Vec<f64> = (0..n)
            .map(|i| {
                if i % 5 == 2 {
                    f64::NAN
                } else {
                    i as f64 * 1.25
                }
            })
            .collect();
        let dense: Vec<f64> = (0..n).map(|i| -(i as f64)).collect();
        let cat: Vec<Option<String>> = (0..n)
            .map(|i| {
                if i % 4 == 1 {
                    None
                } else {
                    Some(format!("s{}", i % 3))
                }
            })
            .collect();
        DataFrame::from_columns(vec![
            ("a".into(), Column::Numeric(num)),
            ("b".into(), Column::Numeric(dense)),
            ("c".into(), Column::Categorical(cat)),
        ])
        .unwrap()
    }

    #[test]
    fn roundtrips_file_and_stream() {
        for n in [0, 1, 17, 500] {
            let df = frame(n);
            for f in [ArrowFormat::File, ArrowFormat::Stream] {
                let back = read_arrow_ipc(&write_arrow_ipc(&df, f).unwrap()).unwrap();
                assert_eq!(back.names(), df.names());
                for (x, y) in df.columns().iter().zip(back.columns()) {
                    match (x, y) {
                        (Column::Numeric(p), Column::Numeric(q)) => assert!(p
                            .iter()
                            .zip(q)
                            .all(|(a, b)| a == b || (a.is_nan() && b.is_nan()))),
                        (Column::Categorical(p), Column::Categorical(q)) => assert_eq!(p, q),
                        _ => panic!("kind"),
                    }
                }
            }
        }
    }

    #[test]
    fn file_footer_is_well_formed() {
        let bytes = write_arrow_ipc(&frame(10), ArrowFormat::File).unwrap();
        let n = bytes.len();
        assert_eq!(&bytes[n - 6..], FILE_MAGIC);
        let flen = i32::from_le_bytes(bytes[n - 10..n - 6].try_into().unwrap()) as usize;
        let fb = Fb {
            b: &bytes[n - 10 - flen..n - 10],
        };
        let footer = fb.root().unwrap();
        let schema = fb.table(footer, 1).unwrap().unwrap();
        assert_eq!(parse_schema(fb, schema).unwrap().len(), 3);
        let (blocks, nblocks) = fb.vector(footer, 3, 24).unwrap();
        assert_eq!(nblocks, 1);
        let off = fb.i64(blocks).unwrap() as usize;
        assert_eq!(&bytes[off..off + 4], &CONT.to_le_bytes());
    }

    #[test]
    fn decodes_half_floats_and_rejects_garbage() {
        assert_eq!(f16_to_f64(0x3C00), 1.0);
        assert_eq!(f16_to_f64(0xC000), -2.0);
        assert!(read_arrow_ipc(b"ARROW1\0\0\xff\xff\xff\xff\x10\0\0\0garbagegarbage").is_err());
        let mut b = write_arrow_ipc(&frame(20), ArrowFormat::Stream).unwrap();
        b.truncate(b.len() - 30);
        assert!(read_arrow_ipc(&b).is_err());
    }
}
