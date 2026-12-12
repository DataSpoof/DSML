//! Link-prediction heuristics.

use crate::graph::Graph;
use std::collections::HashSet;

fn nbrs(g: &Graph, u: usize) -> HashSet<usize> {
    g.neighbors(u)
        .iter()
        .map(|e| e.0)
        .filter(|&v| v != u)
        .collect()
}

pub fn common_neighbors(g: &Graph, u: usize, v: usize) -> f64 {
    nbrs(g, u).intersection(&nbrs(g, v)).count() as f64
}

pub fn jaccard(g: &Graph, u: usize, v: usize) -> f64 {
    let (a, b) = (nbrs(g, u), nbrs(g, v));
    let un = a.union(&b).count();
    if un == 0 {
        0.0
    } else {
        a.intersection(&b).count() as f64 / un as f64
    }
}

pub fn adamic_adar(g: &Graph, u: usize, v: usize) -> f64 {
    nbrs(g, u)
        .intersection(&nbrs(g, v))
        .map(|&z| {
            let d = g.degree(z) as f64;
            if d > 1.0 {
                1.0 / d.ln()
            } else {
                0.0
            }
        })
        .sum()
}

pub fn preferential_attachment(g: &Graph, u: usize, v: usize) -> f64 {
    (g.degree(u) * g.degree(v)) as f64
}

/// Top-k non-edges ranked by a score function.
pub fn predict_links<F: Fn(&Graph, usize, usize) -> f64>(
    g: &Graph,
    k: usize,
    score: F,
) -> Vec<(usize, usize, f64)> {
    let mut c = vec![];
    for u in 0..g.n() {
        for v in u + 1..g.n() {
            if !g.has_edge(u, v) {
                let s = score(g, u, v);
                if s > 0.0 {
                    c.push((u, v, s));
                }
            }
        }
    }
    c.sort_by(|a, b| b.2.total_cmp(&a.2));
    c.truncate(k);
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scores() {
        // square 0-1-2-3-0 missing diagonals
        let g = Graph::from_edges(
            4,
            false,
            &[(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)],
        )
        .unwrap();
        assert_eq!(common_neighbors(&g, 0, 2), 2.0);
        assert_eq!(jaccard(&g, 0, 2), 1.0);
        assert!(adamic_adar(&g, 0, 2) > 2.8);
        assert_eq!(preferential_attachment(&g, 0, 2), 4.0);
        let top = predict_links(&g, 2, common_neighbors);
        assert_eq!(top.len(), 2);
    }
}
