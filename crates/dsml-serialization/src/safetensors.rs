//! safetensors reader/writer (the safe, non-executable weight format used across the
//! Hugging Face ecosystem). Used for LLM / deep-learning weight loading.

use dsml_core::dtype::{bf16_to_f32, f16_to_f32};
use dsml_core::json::JsonLimits;
use dsml_core::{DsmlError, Json, Result};
use std::collections::BTreeMap;

/// A tensor decoded to f32.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Parsed safetensors file.
#[derive(Clone, Debug, Default)]
pub struct SafeTensors {
    pub tensors: BTreeMap<String, Tensor>,
    pub metadata: BTreeMap<String, String>,
}

fn dtype_width(d: &str) -> Option<usize> {
    Some(match d {
        "F64" | "I64" => 8,
        "F32" | "I32" => 4,
        "F16" | "BF16" | "I16" => 2,
        "I8" | "U8" | "BOOL" => 1,
        _ => return None,
    })
}

/// Parse a safetensors buffer with strict bounds checking.
pub fn load(bytes: &[u8]) -> Result<SafeTensors> {
    if bytes.len() < 8 {
        return Err(DsmlError::serialization("safetensors file too short"));
    }
    let n = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes")) as usize;
    if n > 100 * 1024 * 1024 || 8 + n > bytes.len() {
        return Err(DsmlError::serialization(
            "safetensors header length invalid",
        ));
    }
    let header = std::str::from_utf8(&bytes[8..8 + n])
        .map_err(|_| DsmlError::serialization("safetensors header not UTF-8"))?;
    let j = Json::parse_with_limits(
        header,
        JsonLimits {
            max_depth: 8,
            ..Default::default()
        },
    )?;
    let data = &bytes[8 + n..];
    let obj = j
        .as_object()
        .ok_or_else(|| DsmlError::serialization("safetensors header must be an object"))?;
    let mut out = SafeTensors::default();
    for (name, info) in obj {
        if name == "__metadata__" {
            if let Some(m) = info.as_object() {
                for (k, v) in m {
                    out.metadata
                        .insert(k.clone(), v.as_str().unwrap_or_default().to_string());
                }
            }
            continue;
        }
        let dtype = info.req_str("dtype")?.to_string();
        let width = dtype_width(&dtype)
            .ok_or_else(|| DsmlError::unsupported(format!("safetensors dtype {dtype}")))?;
        let shape: Vec<usize> = info
            .req_vec_f64("shape")?
            .into_iter()
            .map(|v| v as usize)
            .collect();
        let offs = info.req_vec_f64("data_offsets")?;
        if offs.len() != 2 {
            return Err(DsmlError::serialization("data_offsets must have 2 entries"));
        }
        let (a, b) = (offs[0] as usize, offs[1] as usize);
        let count = shape
            .iter()
            .try_fold(1usize, |x, &y| x.checked_mul(y))
            .ok_or_else(|| DsmlError::serialization("shape overflow"))?;
        if a > b || b > data.len() || b - a != count * width {
            return Err(DsmlError::serialization(format!(
                "tensor `{name}` has inconsistent offsets"
            )));
        }
        let raw = &data[a..b];
        let vals: Vec<f32> = match dtype.as_str() {
            "F32" => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().expect("4")))
                .collect(),
            "F64" => raw
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().expect("8")) as f32)
                .collect(),
            "F16" => raw
                .chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            "BF16" => raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            "I64" => raw
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().expect("8")) as f32)
                .collect(),
            "I32" => raw
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().expect("4")) as f32)
                .collect(),
            "I16" => raw
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32)
                .collect(),
            "I8" => raw.iter().map(|b| *b as i8 as f32).collect(),
            _ => raw.iter().map(|b| *b as f32).collect(),
        };
        out.tensors.insert(
            name.clone(),
            Tensor {
                dtype,
                shape,
                data: vals,
            },
        );
    }
    Ok(out)
}

/// Write F32 tensors to a safetensors buffer.
pub fn save(
    tensors: &BTreeMap<String, (Vec<usize>, Vec<f32>)>,
    metadata: &BTreeMap<String, String>,
) -> Vec<u8> {
    let mut header = Json::object();
    if !metadata.is_empty() {
        let mut m = Json::object();
        for (k, v) in metadata {
            m.insert(k.clone(), v.as_str());
        }
        header.insert("__metadata__", m);
    }
    let mut data = Vec::new();
    for (name, (shape, vals)) in tensors {
        let a = data.len();
        for v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        header.insert(
            name.clone(),
            Json::object()
                .with("dtype", "F32")
                .with(
                    "shape",
                    Json::Array(shape.iter().map(|s| Json::from(*s)).collect()),
                )
                .with(
                    "data_offsets",
                    Json::Array(vec![Json::from(a), Json::from(data.len())]),
                ),
        );
    }
    let mut h = header.to_string_compact();
    while (8 + h.len()) % 8 != 0 {
        h.push(' ');
    }
    let mut out = Vec::new();
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(h.as_bytes());
    out.extend_from_slice(&data);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let mut t = BTreeMap::new();
        t.insert("w".to_string(), (vec![2, 2], vec![1.0f32, 2.0, 3.0, 4.0]));
        let mut m = BTreeMap::new();
        m.insert("format".to_string(), "pt".to_string());
        let b = save(&t, &m);
        let s = load(&b).unwrap();
        assert_eq!(s.tensors["w"].data, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(s.metadata["format"], "pt");
        let mut bad = b.clone();
        bad.truncate(bad.len() - 4);
        assert!(load(&bad).is_err());
    }
}
