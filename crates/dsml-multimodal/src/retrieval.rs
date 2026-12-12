//! Cross-modal retrieval metrics. `sim[i][j]` = similarity of query i to candidate j; the match of query i is candidate i.

/// Rank (0-based) of the correct candidate for each query.
pub fn ranks(sim: &[Vec<f32>]) -> Vec<usize> {
    sim.iter()
        .enumerate()
        .map(|(i, row)| row.iter().filter(|&&s| s > row[i]).count())
        .collect()
}

/// Fraction of queries whose correct candidate is in the top k.
pub fn recall_at_k(sim: &[Vec<f32>], k: usize) -> f32 {
    let r = ranks(sim);
    r.iter().filter(|&&x| x < k).count() as f32 / r.len().max(1) as f32
}

/// Mean reciprocal rank.
pub fn mean_reciprocal_rank(sim: &[Vec<f32>]) -> f32 {
    let r = ranks(sim);
    r.iter().map(|&x| 1.0 / (x + 1) as f32).sum::<f32>() / r.len().max(1) as f32
}

/// Cosine-similarity matrix between two row-major embedding sets (`a`: n×d, `b`: m×d).
pub fn cosine_matrix(a: &[f32], b: &[f32], d: usize) -> Vec<Vec<f32>> {
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    a.chunks(d)
        .map(|x| {
            let nx = norm(x);
            b.chunks(d)
                .map(|y| x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>() / (nx * norm(y)))
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn metrics() {
        let sim = vec![
            vec![0.9, 0.1, 0.0],
            vec![0.8, 0.5, 0.1],
            vec![0.0, 0.2, 0.3],
        ];
        assert_eq!(ranks(&sim), vec![0, 1, 0]);
        assert!((recall_at_k(&sim, 1) - 2.0 / 3.0).abs() < 1e-6);
        assert!((mean_reciprocal_rank(&sim) - (1.0 + 0.5 + 1.0) / 3.0).abs() < 1e-6);
        let c = cosine_matrix(&[1.0, 0.0, 0.0, 1.0], &[2.0, 0.0], 2);
        assert_eq!(c, vec![vec![1.0], vec![0.0]]);
    }
}
