//! Shortest paths.

use crate::graph::Graph;
use dsml_core::{DsmlError, Result};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

#[derive(PartialEq)]
struct Item(f64, usize);
impl Eq for Item {}
impl Ord for Item {
    fn cmp(&self, o: &Self) -> Ordering {
        o.0.total_cmp(&self.0).then(o.1.cmp(&self.1))
    }
}
impl PartialOrd for Item {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// Dijkstra from `s`: (distances, predecessors). Requires non-negative weights.
pub fn dijkstra(g: &Graph, s: usize) -> Result<(Vec<f64>, Vec<Option<usize>>)> {
    if g.edges().iter().any(|e| e.2 < 0.0) {
        return Err(DsmlError::invalid(
            "Dijkstra requires non-negative weights (use bellman_ford)",
        ));
    }
    let n = g.n();
    let mut dist = vec![f64::INFINITY; n];
    let mut prev = vec![None; n];
    dist[s] = 0.0;
    let mut pq = BinaryHeap::from([Item(0.0, s)]);
    while let Some(Item(d, u)) = pq.pop() {
        if d > dist[u] {
            continue;
        }
        for &(v, w) in g.neighbors(u) {
            let nd = d + w;
            if nd < dist[v] {
                dist[v] = nd;
                prev[v] = Some(u);
                pq.push(Item(nd, v));
            }
        }
    }
    Ok((dist, prev))
}

/// Reconstruct the path to `t` from a predecessor array.
pub fn path_to(prev: &[Option<usize>], s: usize, t: usize) -> Option<Vec<usize>> {
    let mut p = vec![t];
    let mut c = t;
    while c != s {
        c = prev[c]?;
        p.push(c);
        if p.len() > prev.len() {
            return None;
        }
    }
    p.reverse();
    Some(p)
}

/// A* search with an admissible heuristic `h(node)`. Returns (cost, path).
pub fn astar<H: Fn(usize) -> f64>(
    g: &Graph,
    s: usize,
    t: usize,
    h: H,
) -> Option<(f64, Vec<usize>)> {
    let n = g.n();
    let mut gs = vec![f64::INFINITY; n];
    let mut prev = vec![None; n];
    gs[s] = 0.0;
    let mut pq = BinaryHeap::from([Item(h(s), s)]);
    while let Some(Item(_, u)) = pq.pop() {
        if u == t {
            return Some((gs[t], path_to(&prev, s, t)?));
        }
        for &(v, w) in g.neighbors(u) {
            let nd = gs[u] + w;
            if nd < gs[v] {
                gs[v] = nd;
                prev[v] = Some(u);
                pq.push(Item(nd + h(v), v));
            }
        }
    }
    None
}

/// Bellman–Ford: handles negative weights; errors on reachable negative cycles.
pub fn bellman_ford(g: &Graph, s: usize) -> Result<Vec<f64>> {
    let n = g.n();
    let mut d = vec![f64::INFINITY; n];
    d[s] = 0.0;
    let mut arcs = vec![];
    for u in 0..n {
        for &(v, w) in g.neighbors(u) {
            arcs.push((u, v, w));
        }
    }
    for _ in 0..n.saturating_sub(1) {
        let mut changed = false;
        for &(u, v, w) in &arcs {
            if d[u] + w < d[v] {
                d[v] = d[u] + w;
                changed = true;
            }
        }
        if !changed {
            return Ok(d);
        }
    }
    if arcs.iter().any(|&(u, v, w)| d[u] + w < d[v]) {
        return Err(DsmlError::numerical("negative cycle reachable from source"));
    }
    Ok(d)
}

/// All-pairs shortest paths (n×n row-major). Limited to 2000 nodes.
pub fn floyd_warshall(g: &Graph) -> Result<Vec<f64>> {
    let n = g.n();
    if n > 2000 {
        return Err(DsmlError::resource("Floyd-Warshall limited to 2000 nodes"));
    }
    let mut d = vec![f64::INFINITY; n * n];
    for i in 0..n {
        d[i * n + i] = 0.0;
        for &(v, w) in g.neighbors(i) {
            d[i * n + v] = d[i * n + v].min(w);
        }
    }
    for k in 0..n {
        for i in 0..n {
            let dik = d[i * n + k];
            if dik.is_infinite() {
                continue;
            }
            for j in 0..n {
                let c = dik + d[k * n + j];
                if c < d[i * n + j] {
                    d[i * n + j] = c;
                }
            }
        }
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shortest_paths_agree() {
        let g = Graph::from_edges(
            5,
            true,
            &[
                (0, 1, 4.0),
                (0, 2, 1.0),
                (2, 1, 2.0),
                (1, 3, 1.0),
                (2, 3, 5.0),
                (3, 4, 3.0),
            ],
        )
        .unwrap();
        let (d, p) = dijkstra(&g, 0).unwrap();
        assert_eq!(d, vec![0.0, 3.0, 1.0, 4.0, 7.0]);
        assert_eq!(path_to(&p, 0, 4).unwrap(), vec![0, 2, 1, 3, 4]);
        assert_eq!(bellman_ford(&g, 0).unwrap(), d);
        let fw = floyd_warshall(&g).unwrap();
        assert_eq!(fw[4], 7.0);
        let (c, path) = astar(&g, 0, 4, |_| 0.0).unwrap();
        assert_eq!((c, path.len()), (7.0, 5));
        let neg = Graph::from_edges(2, true, &[(0, 1, -1.0), (1, 0, -1.0)]).unwrap();
        assert!(bellman_ford(&neg, 0).is_err());
        assert!(dijkstra(&neg, 0).is_err());
    }
}
