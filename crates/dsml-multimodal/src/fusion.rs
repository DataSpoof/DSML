//! Fusion strategies for combining modalities.

use dsml_core::{DsmlError, Matrix, Result};

/// Early fusion: concatenate per-sample feature blocks column-wise.
pub fn early_fusion(blocks: &[&Matrix]) -> Result<Matrix> {
    let n = blocks
        .first()
        .map(|b| b.nrows())
        .ok_or_else(|| DsmlError::invalid("no modalities given"))?;
    if blocks.iter().any(|b| b.nrows() != n) {
        return Err(DsmlError::invalid(
            "all modalities must have the same number of samples",
        ));
    }
    let widths: Vec<usize> = blocks.iter().map(|b| b.ncols()).collect();
    let total: usize = widths.iter().sum();
    Ok(Matrix::from_fn(n, total, |r, c| {
        let mut c = c;
        for (b, w) in blocks.iter().zip(&widths) {
            if c < *w {
                return b.get(r, c);
            }
            c -= w;
        }
        0.0
    }))
}

/// Late fusion: weighted average of per-modality class-probability matrices (weights renormalised).
pub fn late_fusion(probas: &[&Matrix], weights: &[f64]) -> Result<Matrix> {
    let first = probas
        .first()
        .ok_or_else(|| DsmlError::invalid("no modalities given"))?;
    if probas.len() != weights.len() || weights.iter().any(|w| *w < 0.0 || !w.is_finite()) {
        return Err(DsmlError::invalid(
            "one finite non-negative weight per modality required",
        ));
    }
    if probas
        .iter()
        .any(|p| p.nrows() != first.nrows() || p.ncols() != first.ncols())
    {
        return Err(DsmlError::invalid(
            "probability matrices must have identical shapes",
        ));
    }
    let s: f64 = weights.iter().sum();
    if s <= 0.0 {
        return Err(DsmlError::invalid("weights sum to zero"));
    }
    Ok(Matrix::from_fn(first.nrows(), first.ncols(), |r, c| {
        probas
            .iter()
            .zip(weights)
            .map(|(p, w)| p.get(r, c) * w / s)
            .sum()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fusion() {
        let a = Matrix::from_fn(2, 2, |r, c| (r * 2 + c) as f64);
        let b = Matrix::from_fn(2, 1, |r, _| 10.0 + r as f64);
        let f = early_fusion(&[&a, &b]).unwrap();
        assert_eq!((f.ncols(), f.get(1, 2)), (3, 11.0));
        let p1 = Matrix::from_fn(1, 2, |_, c| if c == 0 { 1.0 } else { 0.0 });
        let p2 = Matrix::from_fn(1, 2, |_, c| if c == 0 { 0.0 } else { 1.0 });
        let l = late_fusion(&[&p1, &p2], &[3.0, 1.0]).unwrap();
        assert!((l.get(0, 0) - 0.75).abs() < 1e-12);
        assert!(late_fusion(&[&p1], &[1.0, 2.0]).is_err());
    }
}
