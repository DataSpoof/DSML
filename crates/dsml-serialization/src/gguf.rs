//! GGUF (the llama.cpp / ggml model format, versions 2 and 3) reading and writing, std-only.
//!
//! **Reader:** all metadata value types (integers, floats, bools, strings, nested arrays) and
//! tensors of every ggml storage type in use, dequantised to `f32`: F32, F16, BF16, F64, F8_E4M3,
//! I8/I16/I32/I64, the legacy block quants (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1), the K-quants
//! (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K), the I-quants (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S,
//! IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS), the ternary TQ1_0/TQ2_0 and MXFP4. Layouts follow ggml's
//! reference `dequantize_row_*` functions. The newest types (NVFP4, Q1_0, Q2_0) are rejected with
//! an `Unsupported` error that names the type.
//! Every count, offset and size is checked against the file, and allocations are capped.
//!
//! **Writer:** metadata of every scalar/string/array kind and tensors stored as F32, F16, Q8_0 or
//! Q4_0 (quantised here with the reference ggml block formulas).
//!
//! Shapes: GGUF lists dimensions fastest-varying first (`ne[0]` is the row length). This module
//! exposes the conventional row-major shape (`[rows, cols]` for a matrix), reversing on read and write.

use dsml_core::dtype::{bf16_to_f32, f16_to_f32, f32_to_f16};
use dsml_core::{DsmlError, Result};
use std::collections::BTreeMap;

mod tables;
use tables::*;

const MAGIC: &[u8; 4] = b"GGUF";
/// Largest number of elements accepted for one tensor or array.
pub const MAX_ELEMENTS: u64 = 1 << 34;

fn bad(msg: impl std::fmt::Display) -> DsmlError {
    DsmlError::serialization(format!("invalid GGUF file: {msg}"))
}

/// A metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    /// Numeric value as f64, if this is a number.
    pub fn as_f64(&self) -> Option<f64> {
        Some(match self {
            GgufValue::U8(v) => *v as f64,
            GgufValue::I8(v) => *v as f64,
            GgufValue::U16(v) => *v as f64,
            GgufValue::I16(v) => *v as f64,
            GgufValue::U32(v) => *v as f64,
            GgufValue::I32(v) => *v as f64,
            GgufValue::U64(v) => *v as f64,
            GgufValue::I64(v) => *v as f64,
            GgufValue::F32(v) => *v as f64,
            GgufValue::F64(v) => *v,
            _ => return None,
        })
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(s) => Some(s),
            _ => None,
        }
    }
    fn type_id(&self) -> u32 {
        match self {
            GgufValue::U8(_) => 0,
            GgufValue::I8(_) => 1,
            GgufValue::U16(_) => 2,
            GgufValue::I16(_) => 3,
            GgufValue::U32(_) => 4,
            GgufValue::I32(_) => 5,
            GgufValue::F32(_) => 6,
            GgufValue::Bool(_) => 7,
            GgufValue::Str(_) => 8,
            GgufValue::Array(_) => 9,
            GgufValue::U64(_) => 10,
            GgufValue::I64(_) => 11,
            GgufValue::F64(_) => 12,
        }
    }
}

/// Storage type of a tensor in a GGUF file.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    Q8_K,
    IQ2_XXS,
    IQ2_XS,
    IQ3_XXS,
    IQ1_S,
    IQ4_NL,
    IQ3_S,
    IQ2_S,
    IQ4_XS,
    I8,
    I16,
    I32,
    I64,
    F64,
    IQ1_M,
    BF16,
    TQ1_0,
    TQ2_0,
    MXFP4,
    F8_E4M3,
}

/// (type, GGUF id, elements per block, bytes per block)
const TYPES: [(GgmlType, u32, usize, usize); 33] = [
    (GgmlType::F32, 0, 1, 4),
    (GgmlType::F16, 1, 1, 2),
    (GgmlType::Q4_0, 2, 32, 18),
    (GgmlType::Q4_1, 3, 32, 20),
    (GgmlType::Q5_0, 6, 32, 22),
    (GgmlType::Q5_1, 7, 32, 24),
    (GgmlType::Q8_0, 8, 32, 34),
    (GgmlType::Q8_1, 9, 32, 36),
    (GgmlType::Q2_K, 10, 256, 84),
    (GgmlType::Q3_K, 11, 256, 110),
    (GgmlType::Q4_K, 12, 256, 144),
    (GgmlType::Q5_K, 13, 256, 176),
    (GgmlType::Q6_K, 14, 256, 210),
    (GgmlType::Q8_K, 15, 256, 292),
    (GgmlType::IQ2_XXS, 16, 256, 66),
    (GgmlType::IQ2_XS, 17, 256, 74),
    (GgmlType::IQ3_XXS, 18, 256, 98),
    (GgmlType::IQ1_S, 19, 256, 50),
    (GgmlType::IQ4_NL, 20, 32, 18),
    (GgmlType::IQ3_S, 21, 256, 110),
    (GgmlType::IQ2_S, 22, 256, 82),
    (GgmlType::IQ4_XS, 23, 256, 136),
    (GgmlType::I8, 24, 1, 1),
    (GgmlType::I16, 25, 1, 2),
    (GgmlType::I32, 26, 1, 4),
    (GgmlType::I64, 27, 1, 8),
    (GgmlType::F64, 28, 1, 8),
    (GgmlType::IQ1_M, 29, 256, 56),
    (GgmlType::BF16, 30, 1, 2),
    (GgmlType::TQ1_0, 34, 256, 54),
    (GgmlType::TQ2_0, 35, 256, 66),
    (GgmlType::MXFP4, 39, 32, 17),
    (GgmlType::F8_E4M3, 43, 1, 1),
];

impl GgmlType {
    fn from_id(id: u32) -> Result<GgmlType> {
        TYPES
            .iter()
            .find(|t| t.1 == id)
            .map(|t| t.0)
            .ok_or_else(|| {
                let name = match id {
                    40 => " (NVFP4)",
                    41 => " (Q1_0)",
                    42 => " (Q2_0)",
                    31..=33 | 36..=38 => " (a removed Q4_0 repacking)",
                    _ => "",
                };
                DsmlError::unsupported(format!("GGUF tensor type {id}{name} is not supported"))
            })
    }
    fn entry(self) -> &'static (GgmlType, u32, usize, usize) {
        TYPES
            .iter()
            .find(|t| t.0 == self)
            .expect("every type is listed")
    }
    fn id(self) -> u32 {
        self.entry().1
    }
    /// (elements per block, bytes per block)
    fn block(self) -> (usize, usize) {
        let e = self.entry();
        (e.2, e.3)
    }
}

/// A tensor, dequantised to f32, with a row-major shape.
#[derive(Clone, Debug, PartialEq)]
pub struct GgufTensor {
    pub shape: Vec<usize>,
    pub dtype: GgmlType,
    pub data: Vec<f32>,
}

/// A parsed GGUF file.
#[derive(Clone, Debug, Default)]
pub struct Gguf {
    pub version: u32,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: BTreeMap<String, GgufTensor>,
}

struct Reader<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .p
            .checked_add(n)
            .filter(|&e| e <= self.d.len())
            .ok_or_else(|| bad("unexpected end of file"))?;
        let s = &self.d[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4")))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8")))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > self.d.len() as u64 {
            return Err(bad("string longer than the file"));
        }
        Ok(String::from_utf8_lossy(self.take(n as usize)?).into_owned())
    }
    fn value(&mut self, ty: u32, depth: usize) -> Result<GgufValue> {
        if depth > 8 {
            return Err(bad("metadata arrays nested too deeply"));
        }
        Ok(match ty {
            0 => GgufValue::U8(self.take(1)?[0]),
            1 => GgufValue::I8(self.take(1)?[0] as i8),
            2 => GgufValue::U16(u16::from_le_bytes(self.take(2)?.try_into().expect("2"))),
            3 => GgufValue::I16(i16::from_le_bytes(self.take(2)?.try_into().expect("2"))),
            4 => GgufValue::U32(self.u32()?),
            5 => GgufValue::I32(self.u32()? as i32),
            6 => GgufValue::F32(f32::from_bits(self.u32()?)),
            7 => GgufValue::Bool(self.take(1)?[0] != 0),
            8 => GgufValue::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()?;
                if n > MAX_ELEMENTS || n > self.d.len() as u64 {
                    return Err(bad("metadata array too long"));
                }
                let mut v = Vec::with_capacity(n.min(1 << 20) as usize);
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                GgufValue::Array(v)
            }
            10 => GgufValue::U64(self.u64()?),
            11 => GgufValue::I64(self.u64()? as i64),
            12 => GgufValue::F64(f64::from_bits(self.u64()?)),
            t => return Err(bad(format!("unknown metadata type {t}"))),
        })
    }
}

fn f16le(b: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[0], b[1]]))
}

fn dequantize(ty: GgmlType, raw: &[u8], n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    match ty {
        GgmlType::F32 => out.extend(
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().expect("4"))),
        ),
        GgmlType::F16 => out.extend(raw.chunks_exact(2).map(f16le)),
        GgmlType::BF16 => out.extend(
            raw.chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))),
        ),
        GgmlType::Q8_0 => {
            for b in raw.chunks_exact(34) {
                let d = f16le(&b[..2]);
                out.extend(b[2..].iter().map(|&q| q as i8 as f32 * d));
            }
        }
        GgmlType::Q4_0 => {
            for b in raw.chunks_exact(18) {
                let d = f16le(&b[..2]);
                let qs = &b[2..];
                out.extend(qs.iter().map(|&q| ((q & 15) as i32 - 8) as f32 * d));
                out.extend(qs.iter().map(|&q| ((q >> 4) as i32 - 8) as f32 * d));
            }
        }
        GgmlType::Q4_1 => {
            for b in raw.chunks_exact(20) {
                let (d, m) = (f16le(&b[..2]), f16le(&b[2..4]));
                let qs = &b[4..];
                out.extend(qs.iter().map(|&q| (q & 15) as f32 * d + m));
                out.extend(qs.iter().map(|&q| (q >> 4) as f32 * d + m));
            }
        }
        GgmlType::Q5_0 | GgmlType::Q5_1 => {
            let q51 = ty == GgmlType::Q5_1;
            let bs = if q51 { 24 } else { 22 };
            for b in raw.chunks_exact(bs) {
                let d = f16le(&b[..2]);
                let (m, rest) = if q51 {
                    (f16le(&b[2..4]), &b[4..])
                } else {
                    (0.0, &b[2..])
                };
                let qh = u32::from_le_bytes(rest[..4].try_into().expect("4"));
                let qs = &rest[4..];
                let val = |j: usize, hi: bool| -> f32 {
                    let low = if hi { qs[j] >> 4 } else { qs[j] & 15 } as u32;
                    let bit = (qh >> (j + if hi { 16 } else { 0 })) & 1;
                    let q = low | (bit << 4);
                    if q51 {
                        q as f32 * d + m
                    } else {
                        (q as i32 - 16) as f32 * d
                    }
                };
                out.extend((0..16).map(|j| val(j, false)));
                out.extend((0..16).map(|j| val(j, true)));
            }
        }
        _ => dequantize_more(ty, raw, &mut out),
    }
    out.truncate(n);
    out
}

fn f32le(b: &[u8]) -> f32 {
    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn u16le(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[2 * i], b[2 * i + 1]])
}

fn u32le(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
}

/// Byte `k` of a little-endian grid row.
fn grid_byte(row: u64, k: usize) -> u8 {
    (row >> (8 * k)) as u8
}

fn sign(bits: u8, k: usize) -> f32 {
    if (bits >> k) & 1 == 1 {
        -1.0
    } else {
        1.0
    }
}

/// Q4_K / Q5_K 6-bit scales and mins for the 8 sub-blocks.
fn k_scale_min(s: &[u8]) -> ([u8; 8], [u8; 8]) {
    let mut sc = [0u8; 8];
    let mut mn = [0u8; 8];
    for j in 0..4 {
        sc[j] = s[j] & 63;
        mn[j] = s[4 + j] & 63;
        sc[4 + j] = (s[8 + j] & 0x0F) | ((s[j] >> 2) & 0x30);
        mn[4 + j] = (s[8 + j] >> 4) | ((s[4 + j] >> 2) & 0x30);
    }
    (sc, mn)
}

const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
const IQ1S_DELTA: f32 = 0.125;

/// Dequantise the block formats added after the original ggml set (layouts follow ggml's
/// `dequantize_row_*` reference functions).
fn dequantize_more(ty: GgmlType, raw: &[u8], out: &mut Vec<f32>) {
    let bs = ty.block().1;
    match ty {
        GgmlType::I8 => out.extend(raw.iter().map(|&v| v as i8 as f32)),
        GgmlType::I16 => out.extend(
            raw.chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32),
        ),
        GgmlType::I32 => out.extend(
            raw.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32),
        ),
        GgmlType::I64 => out.extend(
            raw.chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().expect("8")) as f32),
        ),
        GgmlType::F64 => out.extend(
            raw.chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().expect("8")) as f32),
        ),
        GgmlType::F8_E4M3 => out.extend(raw.iter().map(|&b| {
            let mag = b & 0x7F;
            if mag == 0x7F {
                return f32::NAN;
            }
            let e = (mag >> 3) as i32;
            let m = (mag & 7) as f32;
            let v = if e == 0 {
                m * 2f32.powi(-9)
            } else {
                (1.0 + m / 8.0) * 2f32.powi(e - 7)
            };
            if b & 0x80 != 0 {
                -v
            } else {
                v
            }
        })),
        GgmlType::Q8_1 => {
            for b in raw.chunks_exact(bs) {
                let d = f16le(&b[..2]);
                out.extend(b[4..].iter().map(|&q| q as i8 as f32 * d));
            }
        }
        GgmlType::Q8_K => {
            for b in raw.chunks_exact(bs) {
                let d = f32le(&b[..4]);
                out.extend(b[4..260].iter().map(|&q| q as i8 as f32 * d));
            }
        }
        GgmlType::Q2_K => {
            for b in raw.chunks_exact(bs) {
                let (scales, qs) = (&b[..16], &b[16..80]);
                let (d, dmin) = (f16le(&b[80..82]), f16le(&b[82..84]));
                for p in 0..256 {
                    let (h, s, j) = (p / 128, (p / 32) % 4, p % 32);
                    let q = (qs[h * 32 + j] >> (2 * s)) & 3;
                    let sc = scales[p / 16];
                    out.push(d * (sc & 15) as f32 * q as f32 - dmin * (sc >> 4) as f32);
                }
            }
        }
        GgmlType::Q3_K => {
            for b in raw.chunks_exact(bs) {
                let (hmask, qs, s) = (&b[..32], &b[32..96], &b[96..108]);
                let d = f16le(&b[108..110]);
                let mut scale = [0f32; 16];
                for (i, sc) in scale.iter_mut().enumerate() {
                    let l = s[i % 8] >> (4 * (i / 8));
                    let h = s[8 + i % 4] >> (2 * (i / 4));
                    *sc = (((l & 0x0F) | ((h & 3) << 4)) as i32 - 32) as f32;
                }
                for p in 0..256 {
                    let (h, sft, j) = (p / 128, (p / 32) % 4, p % 32);
                    let ql = ((qs[h * 32 + j] >> (2 * sft)) & 3) as i32;
                    let qh = ((hmask[p % 32] >> (p / 32)) & 1) ^ 1;
                    let q = ql - ((qh as i32) << 2);
                    out.push(d * scale[p / 16] * q as f32);
                }
            }
        }
        GgmlType::Q4_K | GgmlType::Q5_K => {
            let q5 = ty == GgmlType::Q5_K;
            for b in raw.chunks_exact(bs) {
                let (d, dmin) = (f16le(&b[..2]), f16le(&b[2..4]));
                let (sc, mn) = k_scale_min(&b[4..16]);
                let (qh, qs) = if q5 {
                    (&b[16..48], &b[48..176])
                } else {
                    (&b[0..0], &b[16..144])
                };
                for k in 0..8 {
                    let (h, t) = (k / 2, k % 2);
                    for j in 0..32 {
                        let mut q = ((qs[h * 32 + j] >> (4 * t)) & 0x0F) as u32;
                        if q5 {
                            q |= (((qh[j] >> k) & 1) as u32) << 4;
                        }
                        out.push(d * sc[k] as f32 * q as f32 - dmin * mn[k] as f32);
                    }
                }
            }
        }
        GgmlType::Q6_K => {
            for b in raw.chunks_exact(bs) {
                let (ql, qh, scales) = (&b[..128], &b[128..192], &b[192..208]);
                let d = f16le(&b[208..210]);
                for p in 0..256 {
                    let (h, r) = (p / 128, p % 128);
                    let lo = (ql[h * 64 + r % 64] >> (4 * (r / 64))) & 0x0F;
                    let hi = (qh[h * 32 + r % 32] >> (2 * (r / 32))) & 3;
                    let q = ((lo | (hi << 4)) as i32) - 32;
                    out.push(d * scales[p / 16] as i8 as f32 * q as f32);
                }
            }
        }
        GgmlType::TQ1_0 => {
            const POW3: [u8; 5] = [1, 3, 9, 27, 81];
            for b in raw.chunks_exact(bs) {
                let (qs, qh) = (&b[..48], &b[48..52]);
                let d = f16le(&b[52..54]);
                let tern = |v: u8| ((v as u16 * 3) >> 8) as i32 - 1;
                for &pw in &POW3 {
                    for &q in &qs[..32] {
                        out.push(d * tern(q.wrapping_mul(pw)) as f32);
                    }
                }
                for &pw in &POW3 {
                    for &q in &qs[32..48] {
                        out.push(d * tern(q.wrapping_mul(pw)) as f32);
                    }
                }
                for &pw in &POW3[..4] {
                    for &q in qh {
                        out.push(d * tern(q.wrapping_mul(pw)) as f32);
                    }
                }
            }
        }
        GgmlType::TQ2_0 => {
            for b in raw.chunks_exact(bs) {
                let qs = &b[..64];
                let d = f16le(&b[64..66]);
                for p in 0..256 {
                    let (h, s, j) = (p / 128, (p / 32) % 4, p % 32);
                    let q = ((qs[h * 32 + j] >> (2 * s)) & 3) as i32 - 1;
                    out.push(d * q as f32);
                }
            }
        }
        GgmlType::MXFP4 => {
            for b in raw.chunks_exact(bs) {
                let e = b[0] as u32;
                let bits = if e < 2 {
                    0x0020_0000u32 << e
                } else {
                    (e - 1) << 23
                };
                let d = f32::from_bits(bits);
                let qs = &b[1..17];
                out.extend(
                    qs.iter()
                        .map(|&q| d * KVALUES_MXFP4[(q & 15) as usize] as f32),
                );
                out.extend(
                    qs.iter()
                        .map(|&q| d * KVALUES_MXFP4[(q >> 4) as usize] as f32),
                );
            }
        }
        GgmlType::IQ4_NL => {
            for b in raw.chunks_exact(bs) {
                let d = f16le(&b[..2]);
                let qs = &b[2..18];
                out.extend(
                    qs.iter()
                        .map(|&q| d * KVALUES_IQ4NL[(q & 15) as usize] as f32),
                );
                out.extend(
                    qs.iter()
                        .map(|&q| d * KVALUES_IQ4NL[(q >> 4) as usize] as f32),
                );
            }
        }
        GgmlType::IQ4_XS => {
            for b in raw.chunks_exact(bs) {
                let d = f16le(&b[..2]);
                let sh = u16le(b, 1);
                let (sl, qs) = (&b[4..8], &b[8..136]);
                for ib in 0..8 {
                    let lo = (sl[ib / 2] >> (4 * (ib % 2))) & 0x0F;
                    let hi = ((sh >> (2 * ib)) & 3) as u8;
                    let dl = d * (((lo | (hi << 4)) as i32) - 32) as f32;
                    let q = &qs[ib * 16..ib * 16 + 16];
                    out.extend(
                        q.iter()
                            .map(|&v| dl * KVALUES_IQ4NL[(v & 15) as usize] as f32),
                    );
                    out.extend(
                        q.iter()
                            .map(|&v| dl * KVALUES_IQ4NL[(v >> 4) as usize] as f32),
                    );
                }
            }
        }
        GgmlType::IQ2_XXS => {
            for b in raw.chunks_exact(bs) {
                let d = f16le(&b[..2]);
                let qs = &b[2..66];
                for g in 0..8 {
                    let aux0 = u32le(qs, 2 * g);
                    let aux1 = u32le(qs, 2 * g + 1);
                    let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
                    for l in 0..4 {
                        let row = IQ2XXS_GRID[((aux0 >> (8 * l)) & 255) as usize];
                        let signs = KSIGNS[((aux1 >> (7 * l)) & 127) as usize];
                        for k in 0..8 {
                            out.push(db * grid_byte(row, k) as f32 * sign(signs, k));
                        }
                    }
                }
            }
        }
        GgmlType::IQ2_XS => {
            for b in raw.chunks_exact(bs) {
                let d = f16le(&b[..2]);
                let (qs, scales) = (&b[2..66], &b[66..74]);
                for q in 0..32 {
                    let code = u16le(qs, q);
                    let s = (scales[q / 4] >> (4 * ((q / 2) % 2))) & 0x0F;
                    let db = d * (0.5 + s as f32) * 0.25;
                    let row = IQ2XS_GRID[(code & 511) as usize];
                    let signs = KSIGNS[(code >> 9) as usize];
                    for k in 0..8 {
                        out.push(db * grid_byte(row, k) as f32 * sign(signs, k));
                    }
                }
            }
        }
        GgmlType::IQ2_S => {
            for b in raw.chunks_exact(bs) {
                let d = f16le(&b[..2]);
                let (qs, signs, qh, scales) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
                for q in 0..32 {
                    let code =
                        qs[q] as usize | ((((qh[q / 4] >> (2 * (q % 4))) & 3) as usize) << 8);
                    let s = (scales[q / 4] >> (4 * ((q / 2) % 2))) & 0x0F;
                    let db = d * (0.5 + s as f32) * 0.25;
                    let row = IQ2S_GRID[code];
                    for k in 0..8 {
                        out.push(db * grid_byte(row, k) as f32 * sign(signs[q], k));
                    }
                }
            }
        }
        GgmlType::IQ3_XXS => {
            for b in raw.chunks_exact(bs) {
                let d = f16le(&b[..2]);
                let (qs, sc) = (&b[2..66], &b[66..98]);
                for g in 0..8 {
                    let aux = u32le(sc, g);
                    let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
                    for l in 0..4 {
                        let signs = KSIGNS[((aux >> (7 * l)) & 127) as usize];
                        for k in 0..8 {
                            let row = IQ3XXS_GRID[qs[g * 8 + l * 2 + k / 4] as usize] as u64;
                            out.push(db * grid_byte(row, k % 4) as f32 * sign(signs, k));
                        }
                    }
                }
            }
        }
        GgmlType::IQ3_S => {
            for b in raw.chunks_exact(bs) {
                let d = f16le(&b[..2]);
                let (qs, qh, signs, scales) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
                for c in 0..64 {
                    let code = qs[c] as usize | ((((qh[c / 8] >> (c % 8)) & 1) as usize) << 8);
                    let s = (scales[c / 16] >> (4 * ((c / 8) % 2))) & 0x0F;
                    let db = d * (1 + 2 * s as i32) as f32;
                    let row = IQ3S_GRID[code] as u64;
                    for e in 0..4 {
                        let v = c * 4 + e;
                        out.push(db * grid_byte(row, e) as f32 * sign(signs[v / 8], v % 8));
                    }
                }
            }
        }
        GgmlType::IQ1_S => {
            for b in raw.chunks_exact(bs) {
                let d = f16le(&b[..2]);
                let (qs, qh) = (&b[2..34], &b[34..50]);
                for g in 0..8 {
                    let h = u16le(qh, g);
                    let dl = d * (2 * ((h >> 12) & 7) + 1) as f32;
                    let delta = if h & 0x8000 != 0 {
                        -IQ1S_DELTA
                    } else {
                        IQ1S_DELTA
                    };
                    for l in 0..4 {
                        let code = qs[4 * g + l] as usize | ((((h >> (3 * l)) & 7) as usize) << 8);
                        let row = IQ1S_GRID[code];
                        for k in 0..8 {
                            out.push(dl * (grid_byte(row, k) as i8 as f32 + delta));
                        }
                    }
                }
            }
        }
        GgmlType::IQ1_M => {
            for b in raw.chunks_exact(bs) {
                let (qs, qh, sc) = (&b[..32], &b[32..48], &b[48..56]);
                let s = |i: usize| u16le(sc, i);
                let dbits = (s(0) >> 12)
                    | ((s(1) >> 8) & 0x00F0)
                    | ((s(2) >> 4) & 0x0F00)
                    | (s(3) & 0xF000);
                let d = f16_to_f32(dbits);
                for ib in 0..8 {
                    let dl1 = d * (2 * ((s(ib / 2) >> (6 * (ib % 2))) & 7) + 1) as f32;
                    let dl2 = d * (2 * ((s(ib / 2) >> (6 * (ib % 2) + 3)) & 7) + 1) as f32;
                    let (q, h) = (&qs[ib * 4..ib * 4 + 4], &qh[ib * 2..ib * 2 + 2]);
                    let idx = [
                        q[0] as usize | ((h[0] as usize) << 8 & 0x700),
                        q[1] as usize | ((h[0] as usize) << 4 & 0x700),
                        q[2] as usize | ((h[1] as usize) << 8 & 0x700),
                        q[3] as usize | ((h[1] as usize) << 4 & 0x700),
                    ];
                    let delta = [
                        if h[0] & 0x08 != 0 {
                            -IQ1S_DELTA
                        } else {
                            IQ1S_DELTA
                        },
                        if h[0] & 0x80 != 0 {
                            -IQ1S_DELTA
                        } else {
                            IQ1S_DELTA
                        },
                        if h[1] & 0x08 != 0 {
                            -IQ1S_DELTA
                        } else {
                            IQ1S_DELTA
                        },
                        if h[1] & 0x80 != 0 {
                            -IQ1S_DELTA
                        } else {
                            IQ1S_DELTA
                        },
                    ];
                    for l in 0..4 {
                        let dl = if l < 2 { dl1 } else { dl2 };
                        let row = IQ1S_GRID[idx[l]];
                        for k in 0..8 {
                            out.push(dl * (grid_byte(row, k) as i8 as f32 + delta[l]));
                        }
                    }
                }
            }
        }
        GgmlType::F32
        | GgmlType::F16
        | GgmlType::BF16
        | GgmlType::Q4_0
        | GgmlType::Q4_1
        | GgmlType::Q5_0
        | GgmlType::Q5_1
        | GgmlType::Q8_0 => unreachable!("handled by dequantize"),
    }
}

/// Parse a GGUF file.
pub fn read_gguf(bytes: &[u8]) -> Result<Gguf> {
    let mut r = Reader { d: bytes, p: 0 };
    if r.take(4)? != MAGIC {
        return Err(bad("missing GGUF magic"));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(DsmlError::unsupported(format!(
            "GGUF version {version} (supported: 2 and 3)"
        )));
    }
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    if n_tensors > bytes.len() as u64 || n_kv > bytes.len() as u64 {
        return Err(bad("header counts exceed the file size"));
    }
    let mut metadata = BTreeMap::new();
    for _ in 0..n_kv {
        let k = r.string()?;
        let t = r.u32()?;
        metadata.insert(k, r.value(t, 0)?);
    }
    let align = match metadata.get("general.alignment") {
        Some(v) => v
            .as_f64()
            .filter(|a| *a >= 1.0 && (*a as u64).is_power_of_two())
            .ok_or_else(|| bad("bad general.alignment"))? as usize,
        None => 32,
    };
    let mut infos = vec![];
    for _ in 0..n_tensors {
        let name = r.string()?;
        let nd = r.u32()?;
        if nd > 8 {
            return Err(bad("too many tensor dimensions"));
        }
        let mut ne = vec![];
        for _ in 0..nd {
            ne.push(r.u64()?);
        }
        let ty = GgmlType::from_id(r.u32()?)?;
        let off = r.u64()?;
        infos.push((name, ne, ty, off));
    }
    let data_start = r.p.div_ceil(align) * align;
    let mut tensors = BTreeMap::new();
    for (name, ne, ty, off) in infos {
        let n = ne
            .iter()
            .try_fold(1u64, |a, &d| a.checked_mul(d))
            .filter(|&n| n <= MAX_ELEMENTS)
            .ok_or_else(|| bad(format!("tensor `{name}` is too large")))?;
        let (be, bb) = ty.block();
        if n % be as u64 != 0 {
            return Err(bad(format!(
                "tensor `{name}` size is not a multiple of its block size"
            )));
        }
        let nbytes = n / be as u64 * bb as u64;
        let start = (data_start as u64)
            .checked_add(off)
            .ok_or_else(|| bad("offset overflow"))?;
        let end = start
            .checked_add(nbytes)
            .filter(|&e| e <= bytes.len() as u64)
            .ok_or_else(|| bad(format!("tensor `{name}` data lies outside the file")))?;
        let data = dequantize(ty, &bytes[start as usize..end as usize], n as usize);
        let shape: Vec<usize> = ne.iter().rev().map(|&d| d as usize).collect();
        tensors.insert(
            name,
            GgufTensor {
                shape,
                dtype: ty,
                data,
            },
        );
    }
    Ok(Gguf {
        version,
        metadata,
        tensors,
    })
}

/// Read a GGUF file from disk.
pub fn read_gguf_file(path: impl AsRef<std::path::Path>) -> Result<Gguf> {
    read_gguf(&std::fs::read(path)?)
}

// ---------------------------------------------------------------- writer

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn put_value(out: &mut Vec<u8>, v: &GgufValue) -> Result<()> {
    match v {
        GgufValue::U8(x) => out.push(*x),
        GgufValue::I8(x) => out.push(*x as u8),
        GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Bool(x) => out.push(u8::from(*x)),
        GgufValue::Str(s) => put_str(out, s),
        GgufValue::Array(items) => {
            let et = items.first().map_or(4, GgufValue::type_id);
            if items.iter().any(|i| i.type_id() != et) {
                return Err(DsmlError::invalid("GGUF arrays must be homogeneous"));
            }
            out.extend_from_slice(&et.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for i in items {
                put_value(out, i)?;
            }
        }
    }
    Ok(())
}

fn quantize(ty: GgmlType, data: &[f32]) -> Result<Vec<u8>> {
    let mut out = vec![];
    match ty {
        GgmlType::F32 => out.extend(data.iter().flat_map(|v| v.to_le_bytes())),
        GgmlType::F16 => out.extend(data.iter().flat_map(|v| f32_to_f16(*v).to_le_bytes())),
        GgmlType::Q8_0 => {
            for b in data.chunks(32) {
                let amax = b.iter().fold(0f32, |a, v| a.max(v.abs()));
                let d = amax / 127.0;
                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                out.extend(b.iter().map(|v| (v * id).round() as i8 as u8));
            }
        }
        GgmlType::Q4_0 => {
            for b in data.chunks(32) {
                // reference ggml: d = max / -8 where max is the signed value of largest magnitude
                let mx = b
                    .iter()
                    .fold(0f32, |a, &v| if v.abs() > a.abs() { v } else { a });
                let d = mx / -8.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                let q = |v: f32| ((v * id + 8.5) as i32).clamp(0, 15) as u8;
                for j in 0..16 {
                    out.push(q(b[j]) | (q(b[j + 16]) << 4));
                }
            }
        }
        other => {
            return Err(DsmlError::unsupported(format!(
                "writing GGUF tensors as {other:?}"
            )))
        }
    }
    Ok(out)
}

/// Build a GGUF v3 file. Tensors are given row-major as (shape, data, storage type);
/// quantised types need a last dimension that is a multiple of 32.
pub fn write_gguf(
    metadata: &BTreeMap<String, GgufValue>,
    tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>, GgmlType)>,
) -> Result<Vec<u8>> {
    let align = 32usize;
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (k, v) in metadata {
        put_str(&mut out, k);
        out.extend_from_slice(&v.type_id().to_le_bytes());
        put_value(&mut out, v)?;
    }
    let mut blobs = vec![];
    let mut off = 0usize;
    for (name, (shape, data, ty)) in tensors {
        if shape.iter().product::<usize>() != data.len() {
            return Err(DsmlError::shape(
                format!("GGUF tensor {name}"),
                shape.iter().product::<usize>(),
                data.len(),
            ));
        }
        let (be, _) = ty.block();
        if shape.last().copied().unwrap_or(1) % be != 0 {
            return Err(DsmlError::invalid(format!(
                "tensor `{name}`: last dimension must be a multiple of {be} for {ty:?}"
            )));
        }
        put_str(&mut out, name);
        out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for &d in shape.iter().rev() {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&ty.id().to_le_bytes());
        out.extend_from_slice(&(off as u64).to_le_bytes());
        let blob = quantize(*ty, data)?;
        off += blob.len().div_ceil(align) * align;
        blobs.push(blob);
    }
    out.resize(out.len().div_ceil(align) * align, 0);
    for b in blobs {
        let padded = b.len().div_ceil(align) * align;
        out.extend_from_slice(&b);
        out.resize(out.len() + padded - b.len(), 0);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> (
        BTreeMap<String, GgufValue>,
        BTreeMap<String, (Vec<usize>, Vec<f32>, GgmlType)>,
    ) {
        let mut md = BTreeMap::new();
        md.insert(
            "general.architecture".to_string(),
            GgufValue::Str("llama".into()),
        );
        md.insert("llama.context_length".to_string(), GgufValue::U32(4096));
        md.insert("x.f".to_string(), GgufValue::F32(0.5));
        md.insert("x.neg".to_string(), GgufValue::I64(-3));
        md.insert(
            "tokenizer.ggml.tokens".to_string(),
            GgufValue::Array(vec![
                GgufValue::Str("<s>".into()),
                GgufValue::Str("a".into()),
            ]),
        );
        let mut r = dsml_core::Rng::new(0);
        let w: Vec<f32> = (0..4 * 64).map(|_| r.normal() as f32).collect();
        let mut t = BTreeMap::new();
        for ty in [GgmlType::F32, GgmlType::F16, GgmlType::Q8_0, GgmlType::Q4_0] {
            t.insert(format!("w.{ty:?}"), (vec![4, 64], w.clone(), ty));
        }
        t.insert(
            "bias".to_string(),
            (vec![3], vec![1.0, -2.0, 0.25], GgmlType::F32),
        );
        (md, t)
    }

    #[test]
    fn roundtrip_metadata_and_tensors_within_quantisation_error() {
        let (md, t) = sample();
        let g = read_gguf(&write_gguf(&md, &t).unwrap()).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.metadata, md);
        let orig = &t["w.F32"].1;
        for (ty, tol) in [
            (GgmlType::F32, 0.0),
            (GgmlType::F16, 2e-3),
            (GgmlType::Q8_0, 0.02),
            (GgmlType::Q4_0, 0.35),
        ] {
            let got = &g.tensors[&format!("w.{ty:?}")];
            assert_eq!(got.shape, vec![4, 64]);
            assert_eq!(got.dtype, ty);
            let err = orig
                .iter()
                .zip(&got.data)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(err <= tol, "{ty:?}: max error {err}");
        }
        assert_eq!(g.tensors["bias"].data, vec![1.0, -2.0, 0.25]);
    }

    #[test]
    fn dequantises_hand_built_q4_1_and_q5_blocks() {
        // Q4_1: d = 0.5, m = -1; nibbles 0..15 then 15..0
        let mut b = f32_to_f16(0.5).to_le_bytes().to_vec();
        b.extend_from_slice(&f32_to_f16(-1.0).to_le_bytes());
        for j in 0..16u8 {
            b.push(j | ((15 - j) << 4));
        }
        let v = dequantize(GgmlType::Q4_1, &b, 32);
        assert_eq!(v[3], 0.5 * 3.0 - 1.0);
        assert_eq!(v[16], 0.5 * 15.0 - 1.0);
        // Q5_0: d = 1, high bit set for element 0 only -> q0 = 16 + low nibble
        let mut c = f32_to_f16(1.0).to_le_bytes().to_vec();
        c.extend_from_slice(&1u32.to_le_bytes());
        c.extend(std::iter::repeat(0x21u8).take(16));
        let v = dequantize(GgmlType::Q5_0, &c, 32);
        assert_eq!(v[0], (16 + 1 - 16) as f32);
        assert_eq!(v[1], (1 - 16) as f32);
        assert_eq!(v[16], (2 - 16) as f32);
    }

    #[test]
    fn rejects_corrupt_and_unsupported_files() {
        let (md, t) = sample();
        let bytes = write_gguf(&md, &t).unwrap();
        assert!(read_gguf(&bytes[..bytes.len() - 40]).is_err()); // past the final padding
        let mut v4 = bytes.clone();
        v4[4] = 9;
        assert!(read_gguf(&v4).is_err());
        assert!(GgmlType::from_id(40)
            .unwrap_err()
            .to_string()
            .contains("NVFP4"));
    }

    #[test]
    fn new_block_types_follow_the_reference_layouts() {
        // TQ2_0: 2-bit ternary codes, four per byte, 32-value groups per shift.
        let mut b = vec![0b1110_0100u8; 64];
        b.extend_from_slice(&f32_to_f16(1.0).to_le_bytes());
        let v = dequantize(GgmlType::TQ2_0, &b, 256);
        assert_eq!(
            (v[0], v[32], v[64], v[96], v[128]),
            (-1.0, 0.0, 1.0, 2.0, -1.0)
        );
        // IQ1_M: the delta is negative when bit 3 (or 7) of qh is set (ggml's C reference).
        let mut b = vec![0u8; 56];
        b[32] = 0x08;
        b[48..56].copy_from_slice(&[0, 0, 0, 0, 0, 0xC0, 0, 0x30]);
        let v = dequantize(GgmlType::IQ1_M, &b, 256);
        for k in 0..8 {
            assert!(
                (v[8 + k] - v[k] - 0.25).abs() < 1e-6,
                "k={k}: {} {}",
                v[k],
                v[8 + k]
            );
        }
        // F8_E4M3: 0x38 = 1.0, 0xC0 = -2.0, 0x7F = NaN, 0x01 = 2^-9.
        let v = dequantize(GgmlType::F8_E4M3, &[0x38, 0xC0, 0x7F, 0x01], 4);
        assert_eq!((v[0], v[1]), (1.0, -2.0));
        assert!(v[2].is_nan());
        assert_eq!(v[3], 2f32.powi(-9));
        // Q8_K: f32 scale, 256 int8 quants, 16 int16 sums.
        let mut b = 0.5f32.to_le_bytes().to_vec();
        b.extend((0..256).map(|i| (i - 128) as i8 as u8));
        b.extend([0u8; 32]);
        let v = dequantize(GgmlType::Q8_K, &b, 256);
        assert_eq!((v[0], v[255]), (-64.0, 63.5));
        // Block sizes match ggml's GGML_QUANT_SIZES.
        assert_eq!(GgmlType::Q4_K.block(), (256, 144));
        assert_eq!(GgmlType::IQ4_XS.block(), (256, 136));
        assert_eq!(GgmlType::from_id(23).unwrap(), GgmlType::IQ4_XS);
    }
}
