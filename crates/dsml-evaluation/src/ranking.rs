//! Ranking / retrieval metrics.

use std::collections::{HashMap, HashSet};

/// Recall@k: fraction of relevant items retrieved in the top k.
pub fn recall_at_k(ranked: &[usize], relevant: &HashSet<usize>, k: usize) -> f64 {
    if relevant.is_empty() {
        return 0.0;
    }
    ranked
        .iter()
        .take(k)
        .filter(|d| relevant.contains(d))
        .count() as f64
        / relevant.len() as f64
}

/// Precision@k.
pub fn precision_at_k(ranked: &[usize], relevant: &HashSet<usize>, k: usize) -> f64 {
    if k == 0 {
        return 0.0;
    }
    ranked
        .iter()
        .take(k)
        .filter(|d| relevant.contains(d))
        .count() as f64
        / k as f64
}

/// Reciprocal rank of the first relevant item.
pub fn reciprocal_rank(ranked: &[usize], relevant: &HashSet<usize>) -> f64 {
    ranked
        .iter()
        .position(|d| relevant.contains(d))
        .map(|p| 1.0 / (p + 1) as f64)
        .unwrap_or(0.0)
}

/// Mean reciprocal rank over queries.
pub fn mean_reciprocal_rank(queries: &[(Vec<usize>, HashSet<usize>)]) -> f64 {
    queries
        .iter()
        .map(|(r, rel)| reciprocal_rank(r, rel))
        .sum::<f64>()
        / queries.len().max(1) as f64
}

/// Average precision of one ranking (IR definition).
pub fn average_precision(ranked: &[usize], relevant: &HashSet<usize>) -> f64 {
    if relevant.is_empty() {
        return 0.0;
    }
    let mut hits = 0.0;
    let mut s = 0.0;
    for (i, d) in ranked.iter().enumerate() {
        if relevant.contains(d) {
            hits += 1.0;
            s += hits / (i + 1) as f64;
        }
    }
    s / relevant.len() as f64
}

/// Mean average precision.
pub fn mean_average_precision(queries: &[(Vec<usize>, HashSet<usize>)]) -> f64 {
    queries
        .iter()
        .map(|(r, rel)| average_precision(r, rel))
        .sum::<f64>()
        / queries.len().max(1) as f64
}

/// NDCG@k with graded relevance (gain = 2^rel − 1).
pub fn ndcg_at_k(ranked: &[usize], relevance: &HashMap<usize, f64>, k: usize) -> f64 {
    let dcg = |items: &mut dyn Iterator<Item = f64>| {
        items
            .enumerate()
            .map(|(i, rel)| (2f64.powf(rel) - 1.0) / ((i + 2) as f64).log2())
            .sum::<f64>()
    };
    let actual = dcg(&mut ranked
        .iter()
        .take(k)
        .map(|d| relevance.get(d).copied().unwrap_or(0.0)));
    let mut ideal: Vec<f64> = relevance.values().copied().collect();
    ideal.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let best = dcg(&mut ideal.into_iter().take(k));
    if best == 0.0 {
        0.0
    } else {
        actual / best
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn values() {
        let rel: HashSet<usize> = [1, 3].into_iter().collect();
        let ranked = vec![3, 2, 1, 4];
        assert_eq!(recall_at_k(&ranked, &rel, 1), 0.5);
        assert_eq!(precision_at_k(&ranked, &rel, 2), 0.5);
        assert_eq!(reciprocal_rank(&ranked, &rel), 1.0);
        assert!((average_precision(&ranked, &rel) - (1.0 + 2.0 / 3.0) / 2.0).abs() < 1e-12);
        let g: HashMap<usize, f64> = [(3, 3.0), (1, 1.0)].into_iter().collect();
        assert!((ndcg_at_k(&ranked, &g, 4) - 1.0).abs() > 0.0);
        assert!((ndcg_at_k(&[3, 1], &g, 2) - 1.0).abs() < 1e-12);
    }
}
