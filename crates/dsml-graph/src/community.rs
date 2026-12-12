//! Community detection.

use crate::graph::Graph;
use dsml_core::Rng;
use std::collections::HashMap;

/// Newman modularity Q of a partition (undirected, weighted).
pub fn modularity(g: &Graph, labels: &[usize]) -> f64 {
    let m2: f64 = (0..g.n())
        .flat_map(|u| g.neighbors(u).iter().map(|e| e.1))
        .sum();
    if m2 == 0.0 {
        return 0.0;
    }
    let k: Vec<f64> = (0..g.n())
        .map(|u| g.neighbors(u).iter().map(|e| e.1).sum())
        .collect();
    let mut inside: HashMap<usize, f64> = HashMap::new();
    let mut tot: HashMap<usize, f64> = HashMap::new();
    for u in 0..g.n() {
        *tot.entry(labels[u]).or_default() += k[u];
        for &(v, w) in g.neighbors(u) {
            if labels[u] == labels[v] {
                *inside.entry(labels[u]).or_default() += w;
            }
        }
    }
    tot.iter()
        .map(|(c, t)| inside.get(c).copied().unwrap_or(0.0) / m2 - (t / m2).powi(2))
        .sum()
}

fn relabel(l: &[usize]) -> Vec<usize> {
    let mut map = HashMap::new();
    l.iter()
        .map(|c| {
            let n = map.len();
            *map.entry(*c).or_insert(n)
        })
        .collect()
}

/// Asynchronous label propagation (Raghavan et al. 2007).
pub fn label_propagation(g: &Graph, max_iter: usize, seed: u64) -> Vec<usize> {
    let n = g.n();
    let mut rng = Rng::new(seed);
    let mut labels: Vec<usize> = (0..n).collect();
    for _ in 0..max_iter {
        let mut changed = false;
        for &u in &rng.permutation(n) {
            let mut score: HashMap<usize, f64> = HashMap::new();
            for &(v, w) in g.neighbors(u) {
                *score.entry(labels[v]).or_default() += w;
            }
            if let Some(best) = score
                .values()
                .cloned()
                .fold(None, |a: Option<f64>, b| Some(a.map_or(b, |x| x.max(b))))
            {
                let mut cands: Vec<usize> = score
                    .iter()
                    .filter(|(_, s)| **s == best)
                    .map(|(l, _)| *l)
                    .collect();
                cands.sort_unstable();
                if !cands.contains(&labels[u]) {
                    labels[u] = cands[rng.gen_range(cands.len())];
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    relabel(&labels)
}

/// Louvain method (Blondel et al. 2008): local moving + aggregation until no gain.
pub fn louvain(g: &Graph, seed: u64) -> Vec<usize> {
    let mut rng = Rng::new(seed);
    // working weighted graph as adjacency maps
    let mut adj: Vec<HashMap<usize, f64>> = (0..g.n())
        .map(|u| {
            let mut m = HashMap::new();
            for &(v, w) in g.neighbors(u) {
                *m.entry(v).or_insert(0.0) += w;
            }
            m
        })
        .collect();
    let mut membership: Vec<usize> = (0..g.n()).collect();
    loop {
        let n = adj.len();
        let k: Vec<f64> = adj.iter().map(|m| m.values().sum()).collect();
        let m2: f64 = k.iter().sum();
        if m2 == 0.0 {
            break;
        }
        let mut comm: Vec<usize> = (0..n).collect();
        let mut tot = k.clone();
        let mut improved_any = false;
        loop {
            let mut moved = false;
            for &u in &rng.permutation(n) {
                let cu = comm[u];
                tot[cu] -= k[u];
                let mut links: HashMap<usize, f64> = HashMap::new();
                for (&v, &w) in &adj[u] {
                    if v != u {
                        *links.entry(comm[v]).or_default() += w;
                    }
                }
                let gain = |c: usize, l: f64| l - tot[c] * k[u] / m2;
                let mut best = (cu, gain(cu, links.get(&cu).copied().unwrap_or(0.0)));
                let mut keys: Vec<_> = links.keys().copied().collect();
                keys.sort_unstable();
                for c in keys {
                    let gc = gain(c, links[&c]);
                    if gc > best.1 + 1e-12 {
                        best = (c, gc);
                    }
                }
                comm[u] = best.0;
                tot[best.0] += k[u];
                if best.0 != cu {
                    moved = true;
                    improved_any = true;
                }
            }
            if !moved {
                break;
            }
        }
        if !improved_any {
            break;
        }
        let rl = relabel(&comm);
        let nc = rl.iter().max().map_or(0, |m| m + 1);
        for m in membership.iter_mut() {
            *m = rl[*m];
        }
        let mut nadj: Vec<HashMap<usize, f64>> = vec![HashMap::new(); nc];
        for u in 0..n {
            for (&v, &w) in &adj[u] {
                *nadj[rl[u]].entry(rl[v]).or_insert(0.0) += w;
            }
        }
        if nc == n {
            break;
        }
        adj = nadj;
    }
    relabel(&membership)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn two_cliques() -> Graph {
        let mut e = vec![];
        for base in [0, 5] {
            for i in 0..5 {
                for j in i + 1..5 {
                    e.push((base + i, base + j, 1.0));
                }
            }
        }
        e.push((4, 5, 1.0));
        Graph::from_edges(10, false, &e).unwrap()
    }
    #[test]
    fn finds_two_cliques() {
        let g = two_cliques();
        for labels in [louvain(&g, 0), label_propagation(&g, 50, 1)] {
            assert!(labels[..5].iter().all(|&l| l == labels[0]));
            assert!(labels[5..].iter().all(|&l| l == labels[5]));
            assert_ne!(labels[0], labels[5]);
        }
        let q = modularity(&g, &louvain(&g, 0));
        assert!(q > 0.4 && q > modularity(&g, &[0; 10]), "{q}");
    }
}
