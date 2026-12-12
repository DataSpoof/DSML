//! Pruning.

use dsml_tensor::Tensor;

/// Zero the `sparsity` fraction of smallest-magnitude weights (global within the tensor).
/// Returns the binary mask (1 = kept).
pub fn magnitude_prune(t: &mut Tensor, sparsity: f32) -> Vec<bool> {
    let k = ((t.numel() as f32) * sparsity.clamp(0.0, 1.0)) as usize;
    let mut mags: Vec<f32> = t.data.iter().map(|v| v.abs()).collect();
    mags.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    let thr = if k == 0 { -1.0 } else { mags[k - 1] };
    let mut removed = 0;
    t.data
        .iter_mut()
        .map(|v| {
            if v.abs() <= thr && removed < k {
                *v = 0.0;
                removed += 1;
                false
            } else {
                true
            }
        })
        .collect()
}

/// Structured pruning: remove whole rows (e.g. output neurons) with the smallest L2 norm.
/// Returns the indices of kept rows and the compacted tensor.
pub fn prune_rows(t: &Tensor, keep_fraction: f32) -> (Vec<usize>, Tensor) {
    let (r, c) = (t.shape[0], t.data.len() / t.shape[0].max(1));
    let norms: Vec<f32> = t
        .data
        .chunks(c)
        .map(|row| row.iter().map(|v| v * v).sum::<f32>().sqrt())
        .collect();
    let keep = ((r as f32 * keep_fraction).ceil() as usize).clamp(1, r);
    let mut idx: Vec<usize> = (0..r).collect();
    idx.sort_by(|a, b| norms[*b].partial_cmp(&norms[*a]).expect("finite"));
    let mut kept: Vec<usize> = idx.into_iter().take(keep).collect();
    kept.sort_unstable();
    let mut shape = t.shape.clone();
    shape[0] = keep;
    let data = kept
        .iter()
        .flat_map(|&i| t.data[i * c..(i + 1) * c].to_vec())
        .collect();
    (kept, Tensor { shape, data })
}

/// Fraction of exact zeros.
pub fn sparsity(t: &Tensor) -> f32 {
    t.data.iter().filter(|v| **v == 0.0).count() as f32 / t.numel().max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pruning() {
        let mut t = Tensor::new(&[2, 3], vec![0.1, -5.0, 0.2, 3.0, -0.05, 4.0]).unwrap();
        magnitude_prune(&mut t, 0.5);
        assert_eq!(t.data, vec![0.0, -5.0, 0.0, 3.0, 0.0, 4.0]);
        assert!((sparsity(&t) - 0.5).abs() < 1e-6);
        let (kept, small) = prune_rows(
            &Tensor::new(&[3, 2], vec![1., 1., 0.1, 0.1, 5., 5.]).unwrap(),
            0.66,
        );
        assert_eq!(kept, vec![0, 2]);
        assert_eq!(small.shape, vec![2, 2]);
    }
}
