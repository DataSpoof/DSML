//! Weight-only low-bit quantisation for linear layers: round-to-nearest (RTN), GPTQ and AWQ.
//!
//! All three produce a [`QWeight`]: integer codes plus per-group scales and zero points.
//! Groups run along the input dimension of a `[in, out]` weight (the layout DSML's
//! `Linear` uses for `y = x·W`), one scale/zero pair per group and output column,
//! as in the GPTQ and AWQ papers.
//!
//! * **RTN** — asymmetric min–max quantisation of each group.
//! * **GPTQ** (Frantar et al., 2022) — quantises one input row at a time and spreads the
//!   rounding error over the rows not yet quantised, using the inverse Hessian
//!   `H = 2·XᵀX/n` of the layer's calibration inputs (Optimal Brain Surgeon update with the
//!   Cholesky formulation and per-group parameters computed lazily).
//! * **AWQ** (Lin et al., 2023) — scales input channel `i` by `s_i = mean|X_i|^α` before
//!   quantising, so salient channels lose less precision, and grid-searches `α ∈ [0, 1]`
//!   for the lowest output error. `α = 0` is plain RTN, so AWQ is never worse than RTN on
//!   the calibration data. The scale is kept in [`QWeight::in_scale`]; at deployment it can
//!   be folded into the preceding LayerNorm.
//!
//! Codes are stored one per byte; [`QWeight::pack`] packs ≤4-bit codes two per byte.

use dsml_core::{DsmlError, Result};
use dsml_tensor::Tensor;

/// Bit width and group size for weight quantisation.
#[derive(Clone, Debug, PartialEq, dsml_derive::State)]
pub struct QuantConfig {
    /// 2..=8 bits per weight.
    pub bits: u32,
    /// Rows (input features) sharing one scale and zero point; 0 means one group per column.
    pub group_size: usize,
}
impl Default for QuantConfig {
    fn default() -> Self {
        QuantConfig {
            bits: 4,
            group_size: 32,
        }
    }
}
impl QuantConfig {
    fn check(&self) -> Result<()> {
        if !(2..=8).contains(&self.bits) {
            return Err(DsmlError::invalid("quantisation bits must be in 2..=8"));
        }
        Ok(())
    }
    fn maxq(&self) -> f32 {
        ((1u32 << self.bits) - 1) as f32
    }
    fn group(&self, rows: usize) -> usize {
        if self.group_size == 0 {
            rows.max(1)
        } else {
            self.group_size
        }
    }
}

/// A quantised `[rows, cols]` weight.
#[derive(Clone, Debug, PartialEq)]
pub struct QWeight {
    pub bits: u32,
    pub group_size: usize,
    pub rows: usize,
    pub cols: usize,
    /// Row-major codes in `0..2^bits`.
    pub codes: Vec<u8>,
    /// `[n_groups, cols]` step sizes.
    pub scales: Vec<f32>,
    /// `[n_groups, cols]` integer zero points.
    pub zeros: Vec<f32>,
    /// AWQ per-input-channel scale `s`; the weight is `diag(1/s)·dequant`.
    pub in_scale: Option<Vec<f32>>,
}

impl QWeight {
    pub fn n_groups(&self) -> usize {
        self.rows.div_ceil(self.group_size)
    }
    /// Reconstruct the f32 weight.
    pub fn dequantize(&self) -> Tensor {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for i in 0..self.rows {
            let g = i / self.group_size;
            let inv = self.in_scale.as_ref().map_or(1.0, |s| 1.0 / s[i]);
            for j in 0..self.cols {
                let (s, z) = (
                    self.scales[g * self.cols + j],
                    self.zeros[g * self.cols + j],
                );
                out[i * self.cols + j] = (self.codes[i * self.cols + j] as f32 - z) * s * inv;
            }
        }
        Tensor::new(&[self.rows, self.cols], out).expect("shape")
    }
    /// Codes as one bit stream, low bits first, `bits` bits per code without padding between
    /// codes; only the last byte may be partly empty.
    pub fn pack(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity((self.codes.len() * self.bits as usize).div_ceil(8));
        let (mut buf, mut filled) = (0u16, 0u32);
        for &c in &self.codes {
            buf |= (c as u16) << filled;
            filled += self.bits;
            while filled >= 8 {
                out.push(buf as u8);
                buf >>= 8;
                filled -= 8;
            }
        }
        if filled > 0 {
            out.push(buf as u8);
        }
        out
    }
    /// Storage size in bytes of the packed codes plus f32 scales and zeros.
    pub fn size_bytes(&self) -> usize {
        self.pack().len()
            + 4 * (self.scales.len() + self.zeros.len())
            + 4 * self.in_scale.as_ref().map_or(0, |s| s.len())
    }
}

fn params_for(lo: f32, hi: f32, maxq: f32) -> (f32, f32) {
    // the range always contains 0 so that zero weights stay exact
    let (lo, hi) = (lo.min(0.0), hi.max(0.0));
    if hi - lo < 1e-12 {
        return (1.0, 0.0);
    }
    let scale = (hi - lo) / maxq;
    (scale, (-lo / scale).round().clamp(0.0, maxq))
}
fn code(w: f32, scale: f32, zero: f32, maxq: f32) -> u8 {
    ((w / scale).round() + zero).clamp(0.0, maxq) as u8
}

fn check_w(w: &Tensor) -> Result<(usize, usize)> {
    if w.shape.len() != 2 {
        return Err(DsmlError::invalid("weight must be 2-D [in, out]"));
    }
    if !w.all_finite() {
        return Err(DsmlError::numerical("weight contains non-finite values"));
    }
    Ok((w.shape[0], w.shape[1]))
}
fn check_x(x: &Tensor, rows: usize) -> Result<usize> {
    if x.shape.len() != 2 || x.shape[1] != rows {
        return Err(DsmlError::shape(
            "calibration inputs",
            format!("[n, {rows}]"),
            format!("{:?}", x.shape),
        ));
    }
    if x.shape[0] == 0 || !x.all_finite() {
        return Err(DsmlError::invalid("calibration inputs empty or non-finite"));
    }
    Ok(x.shape[0])
}

/// Round-to-nearest quantisation.
pub fn quantize_rtn(w: &Tensor, cfg: &QuantConfig) -> Result<QWeight> {
    cfg.check()?;
    let (r, c) = check_w(w)?;
    let (g, maxq) = (cfg.group(r), cfg.maxq());
    let ng = r.div_ceil(g);
    let (mut scales, mut zeros) = (vec![0.0; ng * c], vec![0.0; ng * c]);
    let mut codes = vec![0u8; r * c];
    for gi in 0..ng {
        let rows = gi * g..((gi + 1) * g).min(r);
        for j in 0..c {
            let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
            for i in rows.clone() {
                lo = lo.min(w.data[i * c + j]);
                hi = hi.max(w.data[i * c + j]);
            }
            let (s, z) = params_for(lo, hi, maxq);
            scales[gi * c + j] = s;
            zeros[gi * c + j] = z;
            for i in rows.clone() {
                codes[i * c + j] = code(w.data[i * c + j], s, z, maxq);
            }
        }
    }
    Ok(QWeight {
        bits: cfg.bits,
        group_size: g,
        rows: r,
        cols: c,
        codes,
        scales,
        zeros,
        in_scale: None,
    })
}

/// Lower Cholesky factor of a symmetric positive-definite `n×n` matrix (row-major).
fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if s <= 0.0 || !s.is_finite() {
                    return None;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    Some(l)
}
/// Inverse of an SPD matrix from its lower Cholesky factor.
fn spd_inverse(l: &[f64], n: usize) -> Vec<f64> {
    // L⁻¹ by forward substitution, then A⁻¹ = L⁻ᵀ·L⁻¹
    let mut li = vec![0.0; n * n];
    for c in 0..n {
        for i in c..n {
            let mut s = if i == c { 1.0 } else { 0.0 };
            for k in c..i {
                s -= l[i * n + k] * li[k * n + c];
            }
            li[i * n + c] = s / l[i * n + i];
        }
    }
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (i..n).map(|k| li[k * n + i] * li[k * n + j]).sum();
            inv[i * n + j] = s;
            inv[j * n + i] = s;
        }
    }
    inv
}

/// GPTQ quantisation of `w` (`[in, out]`) given calibration inputs `x` (`[n, in]`).
///
/// `damp` is the relative diagonal dampening (the paper uses 0.01).
pub fn quantize_gptq(w: &Tensor, x: &Tensor, cfg: &QuantConfig, damp: f32) -> Result<QWeight> {
    cfg.check()?;
    let (r, c) = check_w(w)?;
    let n = check_x(x, r)?;
    if !(0.0..=1.0).contains(&damp) {
        return Err(DsmlError::invalid("damp must be in [0, 1]"));
    }
    let (g, maxq) = (cfg.group(r), cfg.maxq());
    // H = 2·XᵀX / n
    let mut h = vec![0.0f64; r * r];
    for row in x.data.chunks(r) {
        for i in 0..r {
            let xi = row[i] as f64;
            if xi == 0.0 {
                continue;
            }
            for j in 0..=i {
                h[i * r + j] += xi * row[j] as f64;
            }
        }
    }
    for i in 0..r {
        for j in 0..=i {
            let v = 2.0 * h[i * r + j] / n as f64;
            h[i * r + j] = v;
            h[j * r + i] = v;
        }
    }
    let mut wk: Vec<f64> = w.data.iter().map(|&v| v as f64).collect();
    // dead inputs: never active in calibration, so their weights do not matter
    for i in 0..r {
        if h[i * r + i] == 0.0 {
            h[i * r + i] = 1.0;
            wk[i * c..(i + 1) * c].iter_mut().for_each(|v| *v = 0.0);
        }
    }
    let mean_diag = (0..r).map(|i| h[i * r + i]).sum::<f64>() / r as f64;
    for i in 0..r {
        h[i * r + i] += damp as f64 * mean_diag;
    }
    let lh = cholesky(&h, r)
        .ok_or_else(|| DsmlError::numerical("Hessian not positive definite; raise damp"))?;
    let hinv = spd_inverse(&lh, r);
    let lu = cholesky(&hinv, r)
        .ok_or_else(|| DsmlError::numerical("inverse Hessian not positive definite"))?;
    // upper factor U = Lᵀ: U[i][j] = lu[j][i]
    let u = |i: usize, j: usize| lu[j * r + i];

    let ng = r.div_ceil(g);
    let (mut scales, mut zeros) = (vec![0.0f32; ng * c], vec![0.0f32; ng * c]);
    let mut codes = vec![0u8; r * c];
    for i in 0..r {
        let gi = i / g;
        if i % g == 0 {
            let end = ((gi + 1) * g).min(r);
            for j in 0..c {
                let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
                for k in i..end {
                    lo = lo.min(wk[k * c + j] as f32);
                    hi = hi.max(wk[k * c + j] as f32);
                }
                let (s, z) = params_for(lo, hi, maxq);
                scales[gi * c + j] = s;
                zeros[gi * c + j] = z;
            }
        }
        let d = u(i, i);
        for j in 0..c {
            let (s, z) = (scales[gi * c + j], zeros[gi * c + j]);
            let q = code(wk[i * c + j] as f32, s, z, maxq);
            codes[i * c + j] = q;
            let deq = (q as f32 - z) as f64 * s as f64;
            let err = (wk[i * c + j] - deq) / d;
            for k in i + 1..r {
                wk[k * c + j] -= err * u(i, k);
            }
        }
    }
    Ok(QWeight {
        bits: cfg.bits,
        group_size: g,
        rows: r,
        cols: c,
        codes,
        scales,
        zeros,
        in_scale: None,
    })
}

/// AWQ quantisation; returns the weight and the chosen exponent `α`.
pub fn quantize_awq(w: &Tensor, x: &Tensor, cfg: &QuantConfig) -> Result<(QWeight, f32)> {
    cfg.check()?;
    let (r, c) = check_w(w)?;
    let n = check_x(x, r)?;
    let mut act = vec![0.0f32; r];
    for row in x.data.chunks(r) {
        for (a, v) in act.iter_mut().zip(row) {
            *a += v.abs();
        }
    }
    act.iter_mut().for_each(|a| *a = (*a / n as f32).max(1e-6));
    let mut best: Option<(f32, QWeight, f32)> = None;
    for step in 0..=20 {
        let alpha = step as f32 / 20.0;
        let mut s: Vec<f32> = act.iter().map(|a| a.powf(alpha).max(1e-4)).collect();
        let (mn, mx) = s
            .iter()
            .fold((f32::INFINITY, 0.0f32), |(a, b), &v| (a.min(v), b.max(v)));
        let norm = (mn * mx).sqrt();
        s.iter_mut().for_each(|v| *v /= norm);
        let mut ws = w.clone();
        for i in 0..r {
            ws.data[i * c..(i + 1) * c]
                .iter_mut()
                .for_each(|v| *v *= s[i]);
        }
        let mut q = quantize_rtn(&ws, cfg)?;
        q.in_scale = Some(s);
        let err = output_error(x, w, &q.dequantize())?;
        if best.as_ref().map_or(true, |b| err < b.0) {
            best = Some((err, q, alpha));
        }
    }
    let (_, q, alpha) = best.expect("at least one candidate");
    Ok((q, alpha))
}

/// Relative output error `‖X·W − X·Ŵ‖ / ‖X·W‖`.
pub fn output_error(x: &Tensor, w: &Tensor, w_hat: &Tensor) -> Result<f32> {
    let y = x.matmul(w)?;
    let yh = x.matmul(w_hat)?;
    let num: f64 = y
        .data
        .iter()
        .zip(&yh.data)
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum();
    let den: f64 = y.data.iter().map(|a| (*a as f64).powi(2)).sum();
    Ok((num / den.max(1e-30)).sqrt() as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;

    /// Correlated inputs with a few large-magnitude channels, as in real activations.
    fn calib(n: usize, d: usize, rng: &mut Rng) -> Tensor {
        let base = Tensor::randn(&[n, 4], 1.0, rng);
        let mix = Tensor::randn(&[4, d], 1.0, rng);
        let mut x = base.matmul(&mix).unwrap();
        let noise = Tensor::randn(&[n, d], 0.3, rng);
        x = x.add(&noise).unwrap();
        for row in x.data.chunks_mut(d) {
            row[1] *= 8.0;
            row[5] *= 5.0;
        }
        x
    }

    #[test]
    fn packing_uses_exactly_the_configured_bits() {
        let w = Tensor::new(&[16, 4], (0..64).map(|i| (i as f32 * 0.7).sin()).collect()).unwrap();
        for bits in 2..=8u32 {
            let q = quantize_rtn(
                &w,
                &QuantConfig {
                    bits,
                    group_size: 16,
                },
            )
            .unwrap();
            let packed = q.pack();
            assert_eq!(packed.len(), (64 * bits as usize).div_ceil(8));
            // reading the stream back gives the codes
            for (i, &c) in q.codes.iter().enumerate() {
                let mut v = 0u8;
                for b in 0..bits as usize {
                    let at = i * bits as usize + b;
                    v |= ((packed[at / 8] >> (at % 8)) & 1) << b;
                }
                assert_eq!(v, c);
            }
        }
    }
    #[test]
    fn rtn_roundtrip_and_packing() {
        let mut rng = Rng::new(1);
        let w = Tensor::randn(&[64, 16], 0.5, &mut rng);
        let cfg = QuantConfig::default();
        let q = quantize_rtn(&w, &cfg).unwrap();
        assert!(q.codes.iter().all(|&c| c < 16));
        let d = q.dequantize();
        let max_err = w
            .data
            .iter()
            .zip(&d.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        let max_scale = q.scales.iter().cloned().fold(0.0, f32::max);
        assert!(
            max_err <= 0.5 * max_scale + 1e-6,
            "{max_err} vs {max_scale}"
        );
        assert_eq!(q.pack().len(), 64 * 16 / 2);
        assert!(q.size_bytes() < 64 * 16 * 4 / 4);
        // 8 bits is near-lossless
        let q8 = quantize_rtn(
            &w,
            &QuantConfig {
                bits: 8,
                group_size: 0,
            },
        )
        .unwrap();
        let x = Tensor::randn(&[32, 64], 1.0, &mut rng);
        assert!(output_error(&x, &w, &q8.dequantize()).unwrap() < 0.01);
        assert!(quantize_rtn(
            &w,
            &QuantConfig {
                bits: 9,
                group_size: 8
            }
        )
        .is_err());
    }

    #[test]
    fn gptq_and_awq_beat_rtn_on_calibration_data() {
        let mut rng = Rng::new(7);
        let (d, o) = (48, 24);
        let x = calib(256, d, &mut rng);
        let w = Tensor::randn(&[d, o], 0.3, &mut rng);
        let cfg = QuantConfig {
            bits: 3,
            group_size: 16,
        };
        let e_rtn = output_error(&x, &w, &quantize_rtn(&w, &cfg).unwrap().dequantize()).unwrap();
        let gq = quantize_gptq(&w, &x, &cfg, 0.01).unwrap();
        assert!(gq.codes.iter().all(|&c| c < 8));
        let e_gptq = output_error(&x, &w, &gq.dequantize()).unwrap();
        let (aq, alpha) = quantize_awq(&w, &x, &cfg).unwrap();
        let e_awq = output_error(&x, &w, &aq.dequantize()).unwrap();
        assert!(e_gptq < 0.8 * e_rtn, "gptq {e_gptq} rtn {e_rtn}");
        assert!(e_awq <= e_rtn + 1e-6, "awq {e_awq} rtn {e_rtn}");
        assert!((0.0..=1.0).contains(&alpha));
        // a dead input channel is handled
        let mut x0 = x.clone();
        for row in x0.data.chunks_mut(d) {
            row[3] = 0.0;
        }
        assert!(quantize_gptq(&w, &x0, &cfg, 0.01).is_ok());
        // shape errors are reported, not panicked
        assert!(quantize_gptq(&w, &Tensor::zeros(&[4, d + 1]), &cfg, 0.01).is_err());
    }

    #[test]
    fn cholesky_inverse_is_correct() {
        let a = vec![4.0, 2.0, 0.6, 2.0, 5.0, 1.0, 0.6, 1.0, 3.0];
        let l = cholesky(&a, 3).unwrap();
        let inv = spd_inverse(&l, 3);
        for i in 0..3 {
            for j in 0..3 {
                let s: f64 = (0..3).map(|k| a[i * 3 + k] * inv[k * 3 + j]).sum();
                assert!((s - if i == j { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
        assert!(cholesky(&[1.0, 2.0, 2.0, 1.0], 2).is_none());
    }
}
