//! Generative-model and image-quality metrics: FID (Fréchet distance between feature
//! Gaussians), Inception Score (from class probabilities), PSNR and SSIM.

use dsml_core::{DsmlError, Matrix, Result};
use dsml_numerical::{linalg, stats};

/// Fréchet distance between Gaussians fitted to two feature sets (rows = samples).
/// With Inception-v3 pool features this is the FID.
pub fn frechet_distance(real: &Matrix, generated: &Matrix) -> Result<f64> {
    if real.ncols() != generated.ncols() {
        return Err(DsmlError::shape(
            "frechet_distance",
            real.ncols(),
            generated.ncols(),
        ));
    }
    let (m1, m2) = (real.col_means(), generated.col_means());
    let s1 = stats::covariance_matrix(real)?;
    let s2 = stats::covariance_matrix(generated)?;
    let diff: f64 = m1.iter().zip(&m2).map(|(a, b)| (a - b).powi(2)).sum();
    // tr(sqrt(S1 S2)) = tr(sqrt(A S2 A)) with A = sqrt(S1) (symmetric PSD).
    let sqrt_psd = |m: &Matrix| -> Result<Matrix> {
        let (vals, vecs) = linalg::eigh(m)?;
        let mut d = Matrix::zeros(vals.len(), vals.len());
        for (i, v) in vals.iter().enumerate() {
            d.set(i, i, v.max(0.0).sqrt());
        }
        vecs.matmul(&d)?.matmul(&vecs.transpose())
    };
    let a = sqrt_psd(&s1)?;
    let inner = a.matmul(&s2)?.matmul(&a)?;
    let (vals, _) = linalg::eigh(&inner)?;
    let tr_sqrt: f64 = vals.iter().map(|v| v.max(0.0).sqrt()).sum();
    let tr = |m: &Matrix| m.diag().iter().sum::<f64>();
    Ok(diff + tr(&s1) + tr(&s2) - 2.0 * tr_sqrt)
}

/// Inception Score from a matrix of class probabilities p(y|x) (rows = samples).
pub fn inception_score(probs: &Matrix) -> f64 {
    let py = probs.col_means();
    let mut kl = 0.0;
    for r in 0..probs.nrows() {
        for (p, q) in probs.row(r).iter().zip(&py) {
            if *p > 0.0 && *q > 0.0 {
                kl += p * (p / q).ln();
            }
        }
    }
    (kl / probs.nrows().max(1) as f64).exp()
}

/// Peak signal-to-noise ratio in dB for signals in [0, max_val].
pub fn psnr(a: &[f64], b: &[f64], max_val: f64) -> f64 {
    let mse = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / a.len().max(1) as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (max_val * max_val / mse).log10()
    }
}

/// Global (single-window) structural similarity index.
pub fn ssim(a: &[f64], b: &[f64], max_val: f64) -> f64 {
    let (c1, c2) = ((0.01 * max_val).powi(2), (0.03 * max_val).powi(2));
    let (ma, mb) = (stats::mean(a), stats::mean(b));
    let (va, vb) = (stats::variance(a, 0), stats::variance(b, 0));
    let cov = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - ma) * (y - mb))
        .sum::<f64>()
        / a.len() as f64;
    ((2.0 * ma * mb + c1) * (2.0 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;
    #[test]
    fn values() {
        let mut r = Rng::new(2);
        let a = Matrix::from_fn(500, 3, |_, _| r.normal());
        let b = Matrix::from_fn(500, 3, |_, _| r.normal());
        let c = Matrix::from_fn(500, 3, |_, _| r.normal() + 2.0);
        let fab = frechet_distance(&a, &b).unwrap();
        let fac = frechet_distance(&a, &c).unwrap();
        assert!(fab < 0.2 && fac > 10.0, "{fab} {fac}");
        let sharp = Matrix::from_rows(vec![vec![1.0, 0.0], vec![0.0, 1.0]]).unwrap();
        assert!((inception_score(&sharp) - 2.0).abs() < 1e-12);
        assert!(psnr(&[0.0, 1.0], &[0.0, 1.0], 1.0).is_infinite());
        assert!((ssim(&[0.1, 0.5, 0.9], &[0.1, 0.5, 0.9], 1.0) - 1.0).abs() < 1e-12);
    }
}
