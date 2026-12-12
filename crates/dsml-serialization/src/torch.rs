//! Safe reading of PyTorch checkpoints (`torch.save` zip format, `.pt` / `.pth` / `.bin`).
//!
//! A PyTorch checkpoint is a zip archive holding a pickle (`data.pkl`) and one file per tensor
//! storage. Unpickling with Python's `pickle` can run arbitrary code, because a pickle can name
//! any importable callable. This reader never imports or calls anything. It interprets the pickle
//! opcodes with a small stack machine and allows only these globals:
//!
//! * `torch._utils._rebuild_tensor_v2` / `_rebuild_tensor`, which build a strided tensor view;
//! * `torch._utils._rebuild_parameter`, which unwraps to its tensor;
//! * `collections.OrderedDict`;
//! * the `torch.*Storage` dtype markers.
//!
//! Any other global (for example `os.system` or `builtins.eval`) makes loading fail with a
//! `Security` error. Tensors are returned as `f32` in row-major order (strided views are
//! gathered), keyed by their dotted path in the (possibly nested) dictionary.
//!
//! Formats: the zip format (PyTorch >= 1.6, including zip64 archives over 4 GiB) and the legacy
//! format written by PyTorch 0.4–1.5 or with `_use_new_zipfile_serialization=False` (a magic
//! number, protocol and system-info pickles, the object pickle, the storage-key list, then the
//! raw storages). Storage views (`view_metadata`) in legacy files are honoured.
//!
//! Limitations: the pre-0.4 tar format and quantized or sparse tensors are rejected.

use crate::safetensors::Tensor;
use dsml_core::compress::inflate_raw;
use dsml_core::dtype::{bf16_to_f32, f16_to_f32};
use dsml_core::{DsmlError, Result};
use std::collections::BTreeMap;

fn bad(msg: impl std::fmt::Display) -> DsmlError {
    DsmlError::serialization(format!("invalid PyTorch checkpoint: {msg}"))
}

/// Largest single zip entry the reader will inflate.
pub const MAX_ENTRY_BYTES: usize = 1 << 32;

// ---------------------------------------------------------------- zip

fn le16(b: &[u8], p: usize) -> Result<usize> {
    b.get(p..p + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]) as usize)
        .ok_or_else(|| bad("truncated zip"))
}
fn le64(b: &[u8], p: usize) -> Result<usize> {
    b.get(p..p + 8)
        .map(|s| u64::from_le_bytes(s.try_into().expect("8")))
        .ok_or_else(|| bad("truncated zip"))
        .and_then(|v| usize::try_from(v).map_err(|_| bad("zip64 value too large")))
}
fn le32(b: &[u8], p: usize) -> Result<usize> {
    b.get(p..p + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
        .ok_or_else(|| bad("truncated zip"))
}

/// Read a zip archive's directory: name -> (compression, data offset, compressed size, size).
fn zip_entries(z: &[u8]) -> Result<BTreeMap<String, (usize, usize, usize, usize)>> {
    let min = z.len().saturating_sub(22 + 65535);
    let eocd = (min..z.len().saturating_sub(21))
        .rev()
        .find(|&p| z[p..p + 4] == [0x50, 0x4B, 0x05, 0x06])
        .ok_or_else(|| bad("not a zip archive"))?;
    let mut n = le16(z, eocd + 10)?;
    let mut p = le32(z, eocd + 16)?;
    // zip64: an end-of-central-directory locator sits just before the classic record.
    if eocd >= 20 && le32(z, eocd - 20)? == 0x0706_4B50 {
        let rec = le64(z, eocd - 20 + 8)?;
        if le32(z, rec)? != 0x0606_4B50 {
            return Err(bad("bad zip64 end of central directory"));
        }
        n = le64(z, rec + 32)?;
        p = le64(z, rec + 48)?;
    } else if p == 0xFFFF_FFFF || n == 0xFFFF {
        return Err(bad("zip64 values without a zip64 end of central directory"));
    }
    if n > z.len() / 46 {
        return Err(bad("too many zip entries for the archive size"));
    }
    let mut out = BTreeMap::new();
    for _ in 0..n {
        if le32(z, p)? != 0x0201_4B50 {
            return Err(bad("bad central directory entry"));
        }
        let method = le16(z, p + 10)?;
        let mut csize = le32(z, p + 20)?;
        let mut size = le32(z, p + 24)?;
        let (nl, el, cl) = (le16(z, p + 28)?, le16(z, p + 30)?, le16(z, p + 32)?);
        let mut local = le32(z, p + 42)?;
        if size == 0xFFFF_FFFF || csize == 0xFFFF_FFFF || local == 0xFFFF_FFFF {
            // zip64 extended information extra field (header id 1): the 64-bit values in the
            // order size, compressed size, local header offset, for the fields that overflowed.
            let mut q = p + 46 + nl;
            let end = q + el;
            let mut found = false;
            while q + 4 <= end {
                let (id, len) = (le16(z, q)?, le16(z, q + 2)?);
                if id == 1 {
                    let mut f = q + 4;
                    for v in [&mut size, &mut csize, &mut local] {
                        if *v == 0xFFFF_FFFF {
                            if f + 8 > q + 4 + len {
                                return Err(bad("short zip64 extra field"));
                            }
                            *v = le64(z, f)?;
                            f += 8;
                        }
                    }
                    found = true;
                    break;
                }
                q += 4 + len;
            }
            if !found {
                return Err(bad("zip64 sizes without a zip64 extra field"));
            }
        }
        let name = String::from_utf8_lossy(
            z.get(p + 46..p + 46 + nl)
                .ok_or_else(|| bad("truncated name"))?,
        )
        .into_owned();
        if le32(z, local)? != 0x0403_4B50 {
            return Err(bad("bad local header"));
        }
        let data = local + 30 + le16(z, local + 26)? + le16(z, local + 28)?;
        if data.checked_add(csize).map_or(true, |e| e > z.len()) || size > MAX_ENTRY_BYTES {
            return Err(bad(format!("entry `{name}` lies outside the archive")));
        }
        out.insert(name, (method, data, csize, size));
        p += 46 + nl + el + cl;
    }
    Ok(out)
}

fn zip_read(z: &[u8], e: &(usize, usize, usize, usize)) -> Result<Vec<u8>> {
    let (method, off, csize, size) = *e;
    let raw = &z[off..off + csize];
    match method {
        0 => Ok(raw.to_vec()),
        8 => {
            let (v, _) = inflate_raw(raw, size)?;
            if v.len() != size {
                return Err(bad("inflated size mismatch"));
            }
            Ok(v)
        }
        m => Err(DsmlError::unsupported(format!(
            "zip compression method {m}"
        ))),
    }
}

// ---------------------------------------------------------------- restricted pickle VM

/// A pickle value. Scalars are decoded faithfully even where the loader does not use them.
#[derive(Clone, Debug)]
#[allow(dead_code)]
enum PVal {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Tuple(Vec<PVal>),
    List(Vec<PVal>),
    Dict(Vec<(PVal, PVal)>),
    Global(String),
    /// An integer too large for `i64` (little-endian two's-complement bytes).
    BigInt(Vec<u8>),
    Storage {
        dtype: String,
        key: String,
        /// Element offset into the root storage (legacy `view_metadata`).
        base: usize,
    },
    Tensor {
        dtype: String,
        key: String,
        offset: usize,
        shape: Vec<usize>,
        stride: Vec<usize>,
    },
    Mark,
}

const ALLOWED: &[&str] = &[
    "torch._utils._rebuild_tensor_v2",
    "torch._utils._rebuild_tensor",
    "torch._utils._rebuild_parameter",
    "collections.OrderedDict",
];

fn as_usizes(v: &PVal) -> Result<Vec<usize>> {
    match v {
        PVal::Tuple(t) | PVal::List(t) => t
            .iter()
            .map(|x| {
                if let PVal::Int(i) = x {
                    usize::try_from(*i).map_err(|_| bad("negative size"))
                } else {
                    Err(bad("size must be an int"))
                }
            })
            .collect(),
        _ => Err(bad("expected a tuple of ints")),
    }
}

fn unpickle(data: &[u8]) -> Result<PVal> {
    unpickle_at(data, &mut 0)
}

/// Run one pickle starting at `*start`; on success `*start` points just past its STOP opcode.
fn unpickle_at(data: &[u8], start: &mut usize) -> Result<PVal> {
    let mut stack: Vec<PVal> = vec![];
    let mut memo: BTreeMap<usize, PVal> = BTreeMap::new();
    let mut p = *start;
    let take = |p: &mut usize, n: usize| -> Result<&[u8]> {
        let s = data
            .get(*p..p.saturating_add(n))
            .ok_or_else(|| bad("truncated pickle"))?;
        *p += n;
        Ok(s)
    };
    let pop = |s: &mut Vec<PVal>| s.pop().ok_or_else(|| bad("pickle stack underflow"));
    let pop_mark = |s: &mut Vec<PVal>| -> Result<Vec<PVal>> {
        let m = s
            .iter()
            .rposition(|v| matches!(v, PVal::Mark))
            .ok_or_else(|| bad("missing MARK"))?;
        let items = s.split_off(m + 1);
        s.pop();
        Ok(items)
    };
    loop {
        if stack.len() > 1_000_000 {
            return Err(DsmlError::resource("pickle stack too large"));
        }
        let op = take(&mut p, 1)?[0];
        match op {
            0x80 => {
                take(&mut p, 1)?;
            }
            0x95 => {
                take(&mut p, 8)?;
            }
            b'.' => {
                *start = p;
                return pop(&mut stack);
            }
            b'(' => stack.push(PVal::Mark),
            b'}' => stack.push(PVal::Dict(vec![])),
            b']' => stack.push(PVal::List(vec![])),
            b')' => stack.push(PVal::Tuple(vec![])),
            b'N' => stack.push(PVal::None),
            0x88 => stack.push(PVal::Bool(true)),
            0x89 => stack.push(PVal::Bool(false)),
            b'J' => stack.push(PVal::Int(
                i32::from_le_bytes(take(&mut p, 4)?.try_into().expect("4")) as i64,
            )),
            b'K' => stack.push(PVal::Int(take(&mut p, 1)?[0] as i64)),
            b'M' => stack.push(PVal::Int(
                u16::from_le_bytes(take(&mut p, 2)?.try_into().expect("2")) as i64,
            )),
            0x8a => {
                let n = take(&mut p, 1)?[0] as usize;
                let b = take(&mut p, n)?;
                if n > 8 {
                    stack.push(PVal::BigInt(b.to_vec()));
                    continue;
                }
                let mut v: i64 = 0;
                for (i, &x) in b.iter().enumerate() {
                    v |= (x as i64) << (8 * i);
                }
                if n > 0 && n < 8 && b[n - 1] & 0x80 != 0 {
                    v -= 1i64 << (8 * n);
                }
                stack.push(PVal::Int(v));
            }
            b'G' => stack.push(PVal::Float(f64::from_be_bytes(
                take(&mut p, 8)?.try_into().expect("8"),
            ))),
            b'X' | 0x8c | 0x8d | b'C' | b'B' | 0x8e => {
                let n = match op {
                    0x8c | b'C' => take(&mut p, 1)?[0] as usize,
                    0x8d | 0x8e => {
                        u64::from_le_bytes(take(&mut p, 8)?.try_into().expect("8")) as usize
                    }
                    _ => u32::from_le_bytes(take(&mut p, 4)?.try_into().expect("4")) as usize,
                };
                let b = take(&mut p, n)?;
                stack.push(if matches!(op, b'C' | b'B' | 0x8e) {
                    PVal::Bytes(b.to_vec())
                } else {
                    PVal::Str(String::from_utf8_lossy(b).into_owned())
                });
            }
            b't' => {
                let items = pop_mark(&mut stack)?;
                stack.push(PVal::Tuple(items));
            }
            0x85..=0x87 => {
                let n = (op - 0x84) as usize;
                if stack.len() < n {
                    return Err(bad("pickle stack underflow"));
                }
                let items = stack.split_off(stack.len() - n);
                stack.push(PVal::Tuple(items));
            }
            b'l' => {
                let items = pop_mark(&mut stack)?;
                stack.push(PVal::List(items));
            }
            b'd' => {
                let items = pop_mark(&mut stack)?;
                stack.push(PVal::Dict(
                    items
                        .chunks(2)
                        .filter(|c| c.len() == 2)
                        .map(|c| (c[0].clone(), c[1].clone()))
                        .collect(),
                ));
            }
            b'q' => {
                let k = take(&mut p, 1)?[0] as usize;
                memo.insert(
                    k,
                    stack
                        .last()
                        .cloned()
                        .ok_or_else(|| bad("memo of empty stack"))?,
                );
            }
            b'r' => {
                let k = u32::from_le_bytes(take(&mut p, 4)?.try_into().expect("4")) as usize;
                memo.insert(
                    k,
                    stack
                        .last()
                        .cloned()
                        .ok_or_else(|| bad("memo of empty stack"))?,
                );
            }
            0x94 => {
                let k = memo.len();
                memo.insert(
                    k,
                    stack
                        .last()
                        .cloned()
                        .ok_or_else(|| bad("memo of empty stack"))?,
                );
            }
            b'h' | b'j' => {
                let k = if op == b'h' {
                    take(&mut p, 1)?[0] as usize
                } else {
                    u32::from_le_bytes(take(&mut p, 4)?.try_into().expect("4")) as usize
                };
                stack.push(
                    memo.get(&k)
                        .cloned()
                        .ok_or_else(|| bad("unknown memo key"))?,
                );
            }
            b'c' => {
                let mut line = || -> Result<String> {
                    let e = data[p..]
                        .iter()
                        .position(|&b| b == b'\n')
                        .ok_or_else(|| bad("unterminated GLOBAL"))?;
                    let s = String::from_utf8_lossy(&data[p..p + e]).into_owned();
                    p += e + 1;
                    Ok(s)
                };
                let (m, n) = (line()?, line()?);
                stack.push(PVal::Global(format!("{m}.{n}")));
            }
            0x93 => {
                let n = pop(&mut stack)?;
                let m = pop(&mut stack)?;
                match (m, n) {
                    (PVal::Str(m), PVal::Str(n)) => stack.push(PVal::Global(format!("{m}.{n}"))),
                    _ => return Err(bad("STACK_GLOBAL needs two strings")),
                }
            }
            b'Q' => {
                let pid = pop(&mut stack)?;
                let PVal::Tuple(t) = pid else {
                    return Err(bad("persistent id must be a tuple"));
                };
                match (t.first(), t.get(1), t.get(2)) {
                    (Some(PVal::Str(tag)), Some(PVal::Global(ty)), Some(PVal::Str(key)))
                        if tag == "storage" =>
                    {
                        let dtype = ty.rsplit('.').next().unwrap_or("").to_string();
                        // Legacy format: (..., location, size, view_metadata) where
                        // view_metadata is None or (view_key, offset, view_size).
                        let (key, base) = match t.get(5) {
                            Some(PVal::Tuple(v)) => match (v.first(), v.get(1)) {
                                (Some(PVal::Str(_)), Some(PVal::Int(off))) if *off >= 0 => {
                                    (key.clone(), *off as usize)
                                }
                                _ => return Err(bad("bad storage view metadata")),
                            },
                            _ => (key.clone(), 0),
                        };
                        stack.push(PVal::Storage { dtype, key, base });
                    }
                    _ => return Err(bad("unsupported persistent id")),
                }
            }
            b'R' | 0x81 => {
                let args = pop(&mut stack)?;
                let f = pop(&mut stack)?;
                let PVal::Global(name) = f else {
                    return Err(bad("call of a non-global"));
                };
                if !ALLOWED.contains(&name.as_str()) {
                    return Err(DsmlError::security(format!("checkpoint pickle references `{name}`, which is not on the safe allow-list; refusing to load")));
                }
                let PVal::Tuple(a) = args else {
                    return Err(bad("call arguments must be a tuple"));
                };
                stack.push(match name.as_str() {
                    "collections.OrderedDict" => PVal::Dict(vec![]),
                    "torch._utils._rebuild_parameter" => a
                        .into_iter()
                        .next()
                        .ok_or_else(|| bad("_rebuild_parameter without data"))?,
                    _ => {
                        let (Some(PVal::Storage { dtype, key, base }), Some(PVal::Int(off))) =
                            (a.first(), a.get(1))
                        else {
                            return Err(bad("bad _rebuild_tensor arguments"));
                        };
                        let shape = as_usizes(a.get(2).ok_or_else(|| bad("missing size"))?)?;
                        let stride = as_usizes(a.get(3).ok_or_else(|| bad("missing stride"))?)?;
                        if shape.len() != stride.len() || *off < 0 {
                            return Err(bad("size/stride mismatch"));
                        }
                        PVal::Tensor {
                            dtype: dtype.clone(),
                            key: key.clone(),
                            offset: *base + *off as usize,
                            shape,
                            stride,
                        }
                    }
                });
            }
            b'b' => {
                pop(&mut stack)?; // BUILD state (tensor hooks, dict attributes): ignored
            }
            b's' | b'u' => {
                let items = if op == b's' {
                    let v = pop(&mut stack)?;
                    let k = pop(&mut stack)?;
                    vec![k, v]
                } else {
                    pop_mark(&mut stack)?
                };
                match stack.last_mut() {
                    Some(PVal::Dict(d)) => d.extend(
                        items
                            .chunks(2)
                            .filter(|c| c.len() == 2)
                            .map(|c| (c[0].clone(), c[1].clone())),
                    ),
                    _ => return Err(bad("SETITEM on a non-dict")),
                }
            }
            b'a' | b'e' => {
                let items = if op == b'a' {
                    vec![pop(&mut stack)?]
                } else {
                    pop_mark(&mut stack)?
                };
                match stack.last_mut() {
                    Some(PVal::List(l)) => l.extend(items),
                    _ => return Err(bad("APPEND on a non-list")),
                }
            }
            other => {
                return Err(DsmlError::unsupported(format!(
                    "pickle opcode 0x{other:02x} is not supported by the safe loader"
                )))
            }
        }
    }
}

fn storage_width(dtype: &str) -> Result<usize> {
    Ok(match dtype {
        "DoubleStorage" | "LongStorage" => 8,
        "FloatStorage" | "IntStorage" => 4,
        "HalfStorage" | "BFloat16Storage" | "ShortStorage" => 2,
        "CharStorage" | "ByteStorage" | "BoolStorage" => 1,
        other => return Err(DsmlError::unsupported(format!("tensor storage {other}"))),
    })
}

fn decode_elem(dtype: &str, b: &[u8]) -> f32 {
    match dtype {
        "DoubleStorage" => f64::from_le_bytes(b.try_into().expect("8")) as f32,
        "LongStorage" => i64::from_le_bytes(b.try_into().expect("8")) as f32,
        "FloatStorage" => f32::from_le_bytes(b.try_into().expect("4")),
        "IntStorage" => i32::from_le_bytes(b.try_into().expect("4")) as f32,
        "HalfStorage" => f16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        "BFloat16Storage" => bf16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        "ShortStorage" => i16::from_le_bytes([b[0], b[1]]) as f32,
        "CharStorage" => b[0] as i8 as f32,
        _ => b[0] as f32,
    }
}

fn flatten(prefix: &str, v: &PVal, out: &mut Vec<(String, PVal)>) {
    match v {
        PVal::Dict(items) => {
            for (k, val) in items {
                let key = match k {
                    PVal::Str(s) => s.clone(),
                    PVal::Int(i) => i.to_string(),
                    _ => continue,
                };
                let name = if prefix.is_empty() {
                    key
                } else {
                    format!("{prefix}.{key}")
                };
                flatten(&name, val, out);
            }
        }
        PVal::List(items) | PVal::Tuple(items) => {
            for (i, val) in items.iter().enumerate() {
                flatten(
                    &if prefix.is_empty() {
                        i.to_string()
                    } else {
                        format!("{prefix}.{i}")
                    },
                    val,
                    out,
                );
            }
        }
        PVal::Tensor { .. } => out.push((prefix.to_string(), v.clone())),
        _ => {}
    }
}

/// The legacy format's leading magic number, 0x1950a86a20f9469cfc6c, little-endian.
const LEGACY_MAGIC: [u8; 10] = [0x6c, 0xfc, 0x9c, 0x46, 0xf9, 0x20, 0x6a, 0xa8, 0x50, 0x19];

/// Load every tensor in a PyTorch checkpoint (zip or legacy format) without executing any
/// pickled code.
pub fn load_torch(bytes: &[u8]) -> Result<BTreeMap<String, Tensor>> {
    if bytes.starts_with(b"PK") {
        return load_zip(bytes);
    }
    if bytes.first() == Some(&0x80) {
        return load_legacy(bytes);
    }
    if bytes.len() > 262 && &bytes[257..262] == b"ustar" {
        return Err(DsmlError::unsupported(
            "PyTorch tar checkpoints (PyTorch < 0.4) are not supported",
        ));
    }
    Err(bad("neither a zip archive nor a legacy pickle checkpoint"))
}

fn load_zip(bytes: &[u8]) -> Result<BTreeMap<String, Tensor>> {
    let entries = zip_entries(bytes)?;
    let (pkl_name, pkl) = entries
        .iter()
        .find(|(n, _)| n.ends_with("data.pkl") && n.matches('/').count() <= 1)
        .ok_or_else(|| bad("no data.pkl in the archive"))?;
    let root = pkl_name.strip_suffix("data.pkl").unwrap_or("").to_string();
    let obj = unpickle(&zip_read(bytes, pkl)?)?;
    build_tensors(&obj, |key| {
        let e = entries
            .get(&format!("{root}data/{key}"))
            .ok_or_else(|| bad(format!("missing storage data/{key}")))?;
        zip_read(bytes, e)
    })
}

fn load_legacy(bytes: &[u8]) -> Result<BTreeMap<String, Tensor>> {
    let mut p = 0usize;
    match unpickle_at(bytes, &mut p)? {
        PVal::BigInt(b) if b == LEGACY_MAGIC => {}
        _ => return Err(bad("legacy checkpoint magic number mismatch")),
    }
    match unpickle_at(bytes, &mut p)? {
        PVal::Int(1001) => {}
        _ => return Err(bad("unsupported legacy checkpoint protocol version")),
    }
    if let PVal::Dict(info) = unpickle_at(bytes, &mut p)? {
        for (k, v) in &info {
            if matches!((k, v), (PVal::Str(k), PVal::Bool(false)) if k == "little_endian") {
                return Err(DsmlError::unsupported(
                    "big-endian legacy PyTorch checkpoints are not supported",
                ));
            }
        }
    }
    let obj = unpickle_at(bytes, &mut p)?;
    let keys = match unpickle_at(bytes, &mut p)? {
        PVal::List(k) | PVal::Tuple(k) => k,
        _ => return Err(bad("legacy storage key list")),
    };
    // Each storage: an int64 element count, then the raw elements, in key-list order.
    let mut tensors = vec![];
    flatten("", &obj, &mut tensors);
    let widths: BTreeMap<String, usize> = tensors
        .iter()
        .filter_map(|(_, t)| match t {
            PVal::Tensor { dtype, key, .. } => Some((key.clone(), storage_width(dtype))),
            _ => None,
        })
        .map(|(k, w)| w.map(|w| (k, w)))
        .collect::<Result<_>>()?;
    let mut raw: BTreeMap<String, &[u8]> = BTreeMap::new();
    for k in keys {
        let PVal::Str(k) = k else {
            return Err(bad("legacy storage key must be a string"));
        };
        let count = le64(bytes, p).map_err(|_| bad("truncated legacy storage"))?;
        let w = *widths
            .get(&k)
            .ok_or_else(|| bad(format!("storage `{k}` is not used by any tensor")))?;
        let len = count
            .checked_mul(w)
            .filter(|&n| n <= MAX_ENTRY_BYTES)
            .ok_or_else(|| bad("legacy storage too large"))?;
        let data = bytes
            .get(p + 8..p + 8 + len)
            .ok_or_else(|| bad(format!("legacy storage `{k}` is truncated")))?;
        raw.insert(k, data);
        p += 8 + len;
    }
    build_tensors(&obj, |key| {
        raw.get(key)
            .map(|d| d.to_vec())
            .ok_or_else(|| bad(format!("missing legacy storage `{key}`")))
    })
}

/// Gather every tensor in `obj`, reading storages through `storage`.
fn build_tensors(
    obj: &PVal,
    mut storage: impl FnMut(&str) -> Result<Vec<u8>>,
) -> Result<BTreeMap<String, Tensor>> {
    let mut tensors = vec![];
    flatten("", obj, &mut tensors);
    let mut storages: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut out = BTreeMap::new();
    for (name, t) in tensors {
        let PVal::Tensor {
            dtype,
            key,
            offset,
            shape,
            stride,
        } = t
        else {
            continue;
        };
        let w = storage_width(&dtype)?;
        if !storages.contains_key(&key) {
            let data = storage(&key)?;
            storages.insert(key.clone(), data);
        }
        let raw = &storages[&key];
        let numel = shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .ok_or_else(|| bad("tensor too large"))?;
        let mut data = Vec::with_capacity(numel.min(raw.len()));
        let mut idx = vec![0usize; shape.len()];
        for _ in 0..numel {
            let el = offset + idx.iter().zip(&stride).map(|(i, s)| i * s).sum::<usize>();
            let b = raw
                .get(el * w..el * w + w)
                .ok_or_else(|| bad(format!("tensor `{name}` indexes past its storage")))?;
            data.push(decode_elem(&dtype, b));
            for d in (0..idx.len()).rev() {
                idx[d] += 1;
                if idx[d] < shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        let dt = dtype.trim_end_matches("Storage").to_string();
        out.insert(
            name,
            Tensor {
                dtype: dt,
                shape,
                data,
            },
        );
    }
    Ok(out)
}

/// Load a checkpoint from disk.
pub fn load_torch_file(path: impl AsRef<std::path::Path>) -> Result<BTreeMap<String, Tensor>> {
    load_torch(&std::fs::read(path)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a stored (uncompressed) zip like `torch.save` does.
    fn zip(files: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut out = vec![];
        let mut central = vec![];
        for (name, data) in files {
            let off = out.len() as u32;
            let crc = dsml_core::compress::crc32(data);
            let mut h = vec![0x50, 0x4B, 0x03, 0x04, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            h.extend_from_slice(&crc.to_le_bytes());
            h.extend_from_slice(&(data.len() as u32).to_le_bytes());
            h.extend_from_slice(&(data.len() as u32).to_le_bytes());
            h.extend_from_slice(&(name.len() as u16).to_le_bytes());
            h.extend_from_slice(&0u16.to_le_bytes());
            out.extend(h);
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(data);
            let mut c = vec![0x50, 0x4B, 0x01, 0x02, 20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            c.extend_from_slice(&crc.to_le_bytes());
            c.extend_from_slice(&(data.len() as u32).to_le_bytes());
            c.extend_from_slice(&(data.len() as u32).to_le_bytes());
            c.extend_from_slice(&(name.len() as u16).to_le_bytes());
            c.extend_from_slice(&[0; 12]);
            c.extend_from_slice(&off.to_le_bytes());
            c.extend_from_slice(name.as_bytes());
            central.extend(c);
        }
        let cd_off = out.len() as u32;
        out.extend_from_slice(&central);
        out.extend_from_slice(&[0x50, 0x4B, 0x05, 0x06, 0, 0, 0, 0]);
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&(central.len() as u32).to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&[0, 0]);
        out
    }

    fn s(b: &mut Vec<u8>, t: &str) {
        b.push(0x8c);
        b.push(t.len() as u8);
        b.extend_from_slice(t.as_bytes());
    }

    /// The pickle torch.save writes for {"w": tensor[2,3] float32 (transposed view), "b": tensor[3]}.
    fn state_dict_pickle() -> Vec<u8> {
        let mut p = vec![0x80, 2];
        p.extend_from_slice(b"ccollections\nOrderedDict\nq\x00)Rq\x01(");
        // "w": _rebuild_tensor_v2(storage('0', Float, 6), 0, (2,3), (1,2), False, OrderedDict())
        s(&mut p, "w");
        p.extend_from_slice(b"ctorch._utils\n_rebuild_tensor_v2\nq\x02((");
        s(&mut p, "storage");
        p.extend_from_slice(b"ctorch\nFloatStorage\nq\x03");
        s(&mut p, "0");
        s(&mut p, "cpu");
        p.extend_from_slice(
            b"K\x06tq\x04QK\x00K\x02K\x03\x86K\x01K\x02\x86\x89h\x00)Rq\x05tq\x06Rq\x07",
        );
        // "b": parameter wrapping a 3-element double tensor at storage offset 1
        s(&mut p, "b");
        p.extend_from_slice(
            b"ctorch._utils\n_rebuild_parameter\nq\x08ctorch._utils\n_rebuild_tensor_v2\n((",
        );
        s(&mut p, "storage");
        p.extend_from_slice(b"ctorch\nDoubleStorage\n");
        s(&mut p, "1");
        s(&mut p, "cpu");
        p.extend_from_slice(b"K\x04tQK\x01K\x03\x85K\x01\x85\x89h\x00)RtR\x88h\x00)R\x87Ru.");
        p
    }

    fn checkpoint(pkl: Vec<u8>) -> Vec<u8> {
        let w: Vec<u8> = [1f32, 2., 3., 4., 5., 6.]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let b: Vec<u8> = [9f64, 0.5, -1.0, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        zip(&[
            ("archive/data.pkl", pkl),
            ("archive/data/0", w),
            ("archive/data/1", b),
            ("archive/version", b"3\n".to_vec()),
        ])
    }

    #[test]
    fn loads_strided_and_parameter_tensors() {
        let t = load_torch(&checkpoint(state_dict_pickle())).unwrap();
        // storage [1..6], size (2,3), stride (1,2) -> rows [1,3,5], [2,4,6]
        assert_eq!(t["w"].shape, vec![2, 3]);
        assert_eq!(t["w"].data, vec![1., 3., 5., 2., 4., 6.]);
        assert_eq!(t["w"].dtype, "Float");
        assert_eq!(t["b"].data, vec![0.5, -1.0, 2.0]);
    }

    #[test]
    fn refuses_code_execution_globals() {
        // classic payload: os.system("echo pwned")
        let mut p = vec![0x80, 2];
        p.extend_from_slice(b"cos\nsystem\n");
        s(&mut p, "echo pwned");
        p.extend_from_slice(b"\x85R.");
        let e = load_torch(&checkpoint(p)).unwrap_err();
        assert!(e.to_string().contains("os.system"), "{e}");
        let mut q = vec![0x80, 4];
        s(&mut q, "builtins");
        s(&mut q, "eval");
        q.extend_from_slice(b"\x93");
        s(&mut q, "1+1");
        q.extend_from_slice(b"\x85R.");
        assert!(load_torch(&checkpoint(q)).is_err());
    }

    #[test]
    fn rejects_out_of_bounds_views_and_non_zip() {
        let mut p = state_dict_pickle();
        // size (2,3) stride (1,2) -> change the offset K\x00 to K\x05: reads past the 6-element storage
        let at = p.windows(4).position(|w| w == b"QK\x00K").unwrap();
        p[at + 2] = 5;
        assert!(load_torch(&checkpoint(p)).is_err());
        assert!(load_torch(b"\x80\x02}q\x00.").is_err());
    }

    fn le_f32(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// The same state dict in the legacy (PyTorch < 1.6) format; `view` makes storage "1" a
    /// view at element offset 1 of its root storage instead of the tensor using offset 1.
    fn legacy_checkpoint(view: bool) -> Vec<u8> {
        let mut f = vec![0x80, 2, 0x8a, 10];
        f.extend_from_slice(&LEGACY_MAGIC);
        f.push(b'.');
        f.extend_from_slice(b"\x80\x02M\xe9\x03.");
        f.extend_from_slice(b"\x80\x02}(");
        s(&mut f, "little_endian");
        f.extend_from_slice(b"\x88u.");
        let mut obj = state_dict_pickle();
        let at = obj.windows(4).position(|w| w == b"K\x06tq").unwrap();
        obj.insert(at + 2, b'N');
        let at = obj.windows(4).position(|w| w == b"K\x04tQ").unwrap();
        if view {
            let mut v = b"(".to_vec();
            s(&mut v, "1v");
            v.extend_from_slice(b"K\x01K\x03t");
            obj.splice(at + 2..at + 2, v);
            let at = obj.windows(5).position(|w| w == b"QK\x01K\x03").unwrap();
            obj[at + 2] = 0;
        } else {
            obj.insert(at + 2, b'N');
        }
        f.extend_from_slice(&obj);
        f.extend_from_slice(b"\x80\x02](");
        s(&mut f, "0");
        s(&mut f, "1");
        f.extend_from_slice(b"e.");
        f.extend_from_slice(&6i64.to_le_bytes());
        f.extend_from_slice(&le_f32(&[1., 2., 3., 4., 5., 6.]));
        f.extend_from_slice(&4i64.to_le_bytes());
        f.extend([9f64, 0.5, -1.0, 2.0].iter().flat_map(|v| v.to_le_bytes()));
        f
    }

    #[test]
    fn loads_legacy_checkpoints_and_views() {
        for view in [false, true] {
            let t = load_torch(&legacy_checkpoint(view)).unwrap();
            assert_eq!(t["w"].shape, vec![2, 3]);
            assert_eq!(t["w"].data, vec![1., 3., 5., 2., 4., 6.]);
            assert_eq!(t["b"].data, vec![0.5, -1.0, 2.0], "view={view}");
        }
        let mut bad_magic = legacy_checkpoint(false);
        bad_magic[4] ^= 1;
        assert!(load_torch(&bad_magic).is_err());
        let full = legacy_checkpoint(false);
        assert!(load_torch(&full[..full.len() - 3]).is_err());
    }

    /// A zip64 archive: every size and offset in the central directory is 0xFFFFFFFF with the
    /// real values in the zip64 extra field, and a zip64 end-of-central-directory record.
    fn zip64(files: &[(&str, Vec<u8>)]) -> Vec<u8> {
        let mut out = vec![];
        let mut central = vec![];
        for (name, data) in files {
            let off = out.len() as u64;
            let crc = dsml_core::compress::crc32(data);
            let mut h = vec![0x50, 0x4B, 0x03, 0x04, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            h.extend_from_slice(&crc.to_le_bytes());
            h.extend_from_slice(&[0xFF; 8]);
            h.extend_from_slice(&(name.len() as u16).to_le_bytes());
            h.extend_from_slice(&20u16.to_le_bytes());
            out.extend(h);
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&[1, 0, 16, 0]);
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
            out.extend_from_slice(data);
            let mut c = vec![0x50, 0x4B, 0x01, 0x02, 45, 0, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            c.extend_from_slice(&crc.to_le_bytes());
            c.extend_from_slice(&[0xFF; 8]);
            c.extend_from_slice(&(name.len() as u16).to_le_bytes());
            c.extend_from_slice(&28u16.to_le_bytes());
            c.extend_from_slice(&[0; 10]);
            c.extend_from_slice(&[0xFF; 4]);
            c.extend_from_slice(name.as_bytes());
            c.extend_from_slice(&[1, 0, 24, 0]);
            c.extend_from_slice(&(data.len() as u64).to_le_bytes());
            c.extend_from_slice(&(data.len() as u64).to_le_bytes());
            c.extend_from_slice(&off.to_le_bytes());
            central.extend(c);
        }
        let cd_off = out.len() as u64;
        out.extend_from_slice(&central);
        let rec = out.len() as u64;
        out.extend_from_slice(&[0x50, 0x4B, 0x06, 0x06]);
        out.extend_from_slice(&44u64.to_le_bytes());
        out.extend_from_slice(&[45, 0, 45, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        out.extend_from_slice(&(files.len() as u64).to_le_bytes());
        out.extend_from_slice(&(files.len() as u64).to_le_bytes());
        out.extend_from_slice(&(central.len() as u64).to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&[0x50, 0x4B, 0x06, 0x07, 0, 0, 0, 0]);
        out.extend_from_slice(&rec.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&[0x50, 0x4B, 0x05, 0x06, 0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF]);
        out.extend_from_slice(&[0xFF; 8]);
        out.extend_from_slice(&[0, 0]);
        out
    }

    #[test]
    fn loads_zip64_archives() {
        let b: Vec<u8> = [9f64, 0.5, -1.0, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let z = zip64(&[
            ("archive/data.pkl", state_dict_pickle()),
            ("archive/data/0", le_f32(&[1., 2., 3., 4., 5., 6.])),
            ("archive/data/1", b),
        ]);
        let t = load_torch(&z).unwrap();
        assert_eq!(t["w"].data, vec![1., 3., 5., 2., 4., 6.]);
        assert_eq!(t["b"].data, vec![0.5, -1.0, 2.0]);
        // A corrupted zip64 record offset is rejected, not followed.
        let mut c = z.clone();
        let n = c.len();
        c[n - 22 - 20 + 8] ^= 0x40;
        assert!(load_torch(&c).is_err());
    }
}
