//! Weight quantisation.

use dsml_core::{DsmlError, Result};
use dsml_tensor::Tensor;

/// Int8 tensor with one symmetric scale per row (output channel) of a 2-D weight.
#[derive(Clone, Debug, PartialEq, dsml_derive::State)]
pub struct QTensorI8 {
    pub shape: Vec<usize>,
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
}

/// Per-row symmetric int8 quantisation of a 2-D tensor `[rows, cols]`.
pub fn quantize_i8(t: &Tensor) -> Result<QTensorI8> {
    if t.ndim() != 2 {
        return Err(DsmlError::invalid("quantize_i8 expects a 2-D weight"));
    }
    let (r, c) = (t.shape[0], t.shape[1]);
    let mut data = Vec::with_capacity(r * c);
    let mut scales = Vec::with_capacity(r);
    for row in t.data.chunks(c) {
        let amax = row.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        scales.push(s);
        data.extend(
            row.iter()
                .map(|v| (v / s).round().clamp(-127.0, 127.0) as i8),
        );
    }
    Ok(QTensorI8 {
        shape: vec![r, c],
        data,
        scales,
    })
}

impl QTensorI8 {
    pub fn dequantize(&self) -> Tensor {
        let c = self.shape[1];
        Tensor {
            shape: self.shape.clone(),
            data: self
                .data
                .iter()
                .enumerate()
                .map(|(i, q)| *q as f32 * self.scales[i / c])
                .collect(),
        }
    }
    /// `x [n, rows] @ W [rows, cols]` without materialising f32 weights.
    pub fn matmul_left(&self, x: &Tensor) -> Result<Tensor> {
        let (rows, cols) = (self.shape[0], self.shape[1]);
        if x.ndim() != 2 || x.shape[1] != rows {
            return Err(DsmlError::shape(
                "quantised matmul",
                rows,
                *x.shape.last().unwrap_or(&0),
            ));
        }
        let n = x.shape[0];
        let mut out = vec![0.0f32; n * cols];
        for i in 0..n {
            let o = &mut out[i * cols..(i + 1) * cols];
            for k in 0..rows {
                let a = x.data[i * rows + k] * self.scales[k];
                if a == 0.0 {
                    continue;
                }
                for (ov, q) in o.iter_mut().zip(&self.data[k * cols..(k + 1) * cols]) {
                    *ov += a * *q as f32;
                }
            }
        }
        Tensor::new(&[n, cols], out)
    }
    pub fn size_bytes(&self) -> usize {
        self.data.len() + 4 * self.scales.len()
    }
}

/// Packed 4-bit symmetric quantisation with one scale per group of `group` values.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct QTensorI4 {
    pub shape: Vec<usize>,
    pub packed: Vec<u8>,
    pub scales: Vec<f32>,
    pub group: usize,
}
pub fn quantize_i4(t: &Tensor, group: usize) -> QTensorI4 {
    let group = group.max(2);
    let mut q: Vec<i8> = Vec::with_capacity(t.numel());
    let mut scales = vec![];
    for g in t.data.chunks(group) {
        let amax = g.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let s = if amax > 0.0 { amax / 7.0 } else { 1.0 };
        scales.push(s);
        q.extend(g.iter().map(|v| (v / s).round().clamp(-7.0, 7.0) as i8));
    }
    let packed = q
        .chunks(2)
        .map(|p| ((p[0] + 8) as u8) | (((*p.get(1).unwrap_or(&0) + 8) as u8) << 4))
        .collect();
    QTensorI4 {
        shape: t.shape.clone(),
        packed,
        scales,
        group,
    }
}
impl QTensorI4 {
    pub fn dequantize(&self) -> Tensor {
        let n: usize = self.shape.iter().product();
        let data = (0..n)
            .map(|i| {
                let b = self.packed[i / 2];
                let nib = if i % 2 == 0 { b & 0x0f } else { b >> 4 };
                (nib as i8 - 8) as f32 * self.scales[i / self.group]
            })
            .collect();
        Tensor {
            shape: self.shape.clone(),
            data,
        }
    }
    pub fn size_bytes(&self) -> usize {
        self.packed.len() + 4 * self.scales.len()
    }
}

/// Error statistics between original and reconstructed tensors.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct QuantReport {
    pub max_abs_error: f32,
    pub rmse: f32,
    pub compression_ratio: f32,
}
pub fn report(orig: &Tensor, recon: &Tensor, bytes: usize) -> QuantReport {
    let errs: Vec<f32> = orig
        .data
        .iter()
        .zip(&recon.data)
        .map(|(a, b)| (a - b).abs())
        .collect();
    QuantReport {
        max_abs_error: errs.iter().cloned().fold(0.0, f32::max),
        rmse: (errs.iter().map(|e| e * e).sum::<f32>() / errs.len().max(1) as f32).sqrt(),
        compression_ratio: (orig.numel() * 4) as f32 / bytes.max(1) as f32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;
    #[test]
    fn int8_and_int4() {
        let mut rng = Rng::new(0);
        let w = Tensor::randn(&[64, 32], 0.5, &mut rng);
        let q = quantize_i8(&w).unwrap();
        let r = report(&w, &q.dequantize(), q.size_bytes());
        assert!(r.max_abs_error < 0.02 && r.compression_ratio > 3.5, "{r:?}");
        let x = Tensor::randn(&[5, 64], 1.0, &mut rng);
        let exact = x.matmul(&w).unwrap();
        let approx = q.matmul_left(&x).unwrap();
        assert!(exact.approx_eq(&approx, 0.1));
        let q4 = quantize_i4(&w, 32);
        let r4 = report(&w, &q4.dequantize(), q4.size_bytes());
        assert!(r4.compression_ratio > 6.0 && r4.rmse < 0.1, "{r4:?}");
    }
}
