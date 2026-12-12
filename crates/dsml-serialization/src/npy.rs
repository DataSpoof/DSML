//! NumPy `.npy` reader/writer (float64 / float32 / int64 / int32, C order, 1-D or 2-D).

use dsml_core::{DsmlError, Matrix, Result};

/// Encode a matrix as `.npy` (`<f8`, C order).
pub fn to_npy(m: &Matrix) -> Vec<u8> {
    let mut header = format!(
        "{{'descr': '<f8', 'fortran_order': False, 'shape': ({}, {}), }}",
        m.nrows(),
        m.ncols()
    );
    let total = 10 + header.len() + 1;
    let pad = (64 - total % 64) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + m.len() * 8);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for v in m.as_slice() {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Decode a `.npy` buffer into a matrix (1-D arrays become a single column).
pub fn from_npy(bytes: &[u8]) -> Result<Matrix> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(DsmlError::serialization("not a .npy file"));
    }
    let major = bytes[6];
    let (hlen, start) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        if bytes.len() < 12 {
            return Err(DsmlError::serialization("truncated .npy header"));
        }
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        )
    };
    if start + hlen > bytes.len() || hlen > 1 << 20 {
        return Err(DsmlError::serialization("invalid .npy header length"));
    }
    let header = std::str::from_utf8(&bytes[start..start + hlen])
        .map_err(|_| DsmlError::serialization("bad .npy header"))?;
    let field = |key: &str| -> Option<&str> {
        let i = header.find(key)? + key.len();
        let rest = header[i..].trim_start_matches(['\'', ':', ' ']);
        Some(rest)
    };
    let descr = field("'descr'")
        .and_then(|r| r.split('\'').next())
        .ok_or_else(|| DsmlError::serialization("npy: missing descr"))?;
    if field("'fortran_order'")
        .map(|r| r.starts_with("True"))
        .unwrap_or(false)
    {
        return Err(DsmlError::unsupported(
            "Fortran-ordered .npy arrays are not supported",
        ));
    }
    let shape_str = field("'shape'")
        .and_then(|r| r.strip_prefix('('))
        .and_then(|r| r.split(')').next())
        .ok_or_else(|| DsmlError::serialization("npy: missing shape"))?;
    let dims: Vec<usize> = shape_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>())
        .collect::<std::result::Result<_, _>>()?;
    let (rows, cols) = match dims.as_slice() {
        [] => (1, 1),
        [n] => (*n, 1),
        [r, c] => (*r, *c),
        _ => {
            return Err(DsmlError::unsupported(
                "only 1-D and 2-D .npy arrays are supported",
            ))
        }
    };
    let n = rows
        .checked_mul(cols)
        .ok_or_else(|| DsmlError::serialization("npy shape overflow"))?;
    let data = &bytes[start + hlen..];
    let width = match descr {
        "<f8" | "<i8" => 8,
        "<f4" | "<i4" => 4,
        other => {
            return Err(DsmlError::unsupported(format!(
                "npy dtype {other} not supported"
            )))
        }
    };
    if data.len() < n * width {
        return Err(DsmlError::serialization("npy data shorter than its shape"));
    }
    let vals: Vec<f64> = data[..n * width]
        .chunks_exact(width)
        .map(|c| match descr {
            "<f8" => f64::from_le_bytes(c.try_into().expect("8")),
            "<i8" => i64::from_le_bytes(c.try_into().expect("8")) as f64,
            "<f4" => f32::from_le_bytes(c.try_into().expect("4")) as f64,
            _ => i32::from_le_bytes(c.try_into().expect("4")) as f64,
        })
        .collect();
    Matrix::from_vec(rows, cols, vals)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let m = Matrix::from_rows(vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.5]]).unwrap();
        let b = to_npy(&m);
        assert_eq!((b.len() - m.len() * 8) % 64, 0);
        assert_eq!(from_npy(&b).unwrap(), m);
    }
}
