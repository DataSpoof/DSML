//! Spanning trees, PageRank and centrality.

use crate::graph::Graph;
use std::collections::VecDeque;

/// Kruskal's minimum spanning forest of an undirected graph: (edges, total weight).
pub fn minimum_spanning_tree(g: &Graph) -> (Vec<(usize, usize, f64)>, f64) {
    let mut edges = g.edges();
    edges.sort_by(|a, b| a.2.total_cmp(&b.2));
    let mut parent: Vec<usize> = (0..g.n()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut out = vec![];
    let mut total = 0.0;
    for (u, v, w) in edges {
        let (a, b) = (find(&mut parent, u), find(&mut parent, v));
        if a != b {
            parent[a] = b;
            out.push((u, v, w));
            total += w;
        }
    }
    (out, total)
}

/// PageRank by power iteration (dangling mass redistributed uniformly; edge weights respected).
pub fn pagerank(g: &Graph, damping: f64, tol: f64, max_iter: usize) -> Vec<f64> {
    let n = g.n();
    if n == 0 {
        return vec![];
    }
    let out_w: Vec<f64> = (0..n)
        .map(|u| g.neighbors(u).iter().map(|e| e.1.max(0.0)).sum())
        .collect();
    let mut r = vec![1.0 / n as f64; n];
    for _ in 0..max_iter {
        let dangling: f64 = (0..n).filter(|&u| out_w[u] == 0.0).map(|u| r[u]).sum();
        let mut nr = vec![(1.0 - damping) / n as f64 + damping * dangling / n as f64; n];
        for u in 0..n {
            if out_w[u] > 0.0 {
                for &(v, w) in g.neighbors(u) {
                    nr[v] += damping * r[u] * w.max(0.0) / out_w[u];
                }
            }
        }
        let diff: f64 = nr.iter().zip(&r).map(|(a, b)| (a - b).abs()).sum();
        r = nr;
        if diff < tol {
            break;
        }
    }
    r
}

/// Degree centrality normalised by n − 1.
pub fn degree_centrality(g: &Graph) -> Vec<f64> {
    let n = g.n();
    (0..n)
        .map(|u| g.degree(u) as f64 / (n.max(2) - 1) as f64)
        .collect()
}

/// Closeness centrality (hop distances; Wasserman–Faust correction for disconnected graphs).
pub fn closeness_centrality(g: &Graph) -> Vec<f64> {
    let n = g.n();
    (0..n)
        .map(|u| {
            let d = g.hop_distances(u);
            let reach: Vec<usize> = d
                .iter()
                .copied()
                .filter(|&x| x != usize::MAX && x > 0)
                .collect();
            let s: usize = reach.iter().sum();
            if s == 0 {
                0.0
            } else {
                let r = reach.len() as f64;
                (r / s as f64) * (r / (n - 1) as f64)
            }
        })
        .collect()
}

/// Betweenness centrality (Brandes 2001, unweighted). Normalised for undirected graphs.
pub fn betweenness_centrality(g: &Graph) -> Vec<f64> {
    let n = g.n();
    let mut cb = vec![0.0; n];
    for s in 0..n {
        let mut stack = vec![];
        let mut pred: Vec<Vec<usize>> = vec![vec![]; n];
        let mut sigma = vec![0.0; n];
        let mut dist = vec![-1i64; n];
        sigma[s] = 1.0;
        dist[s] = 0;
        let mut q = VecDeque::from([s]);
        while let Some(v) = q.pop_front() {
            stack.push(v);
            for &(w, _) in g.neighbors(v) {
                if dist[w] < 0 {
                    dist[w] = dist[v] + 1;
                    q.push_back(w);
                }
                if dist[w] == dist[v] + 1 {
                    sigma[w] += sigma[v];
                    pred[w].push(v);
                }
            }
        }
        let mut delta = vec![0.0; n];
        while let Some(w) = stack.pop() {
            for &v in &pred[w] {
                delta[v] += sigma[v] / sigma[w] * (1.0 + delta[w]);
            }
            if w != s {
                cb[w] += delta[w];
            }
        }
    }
    let scale = if n > 2 {
        1.0 / ((n - 1) * (n - 2)) as f64
    } else {
        1.0
    };
    cb.iter().map(|v| v * scale).collect()
}

/// Local clustering coefficient of each node (undirected).
pub fn clustering_coefficient(g: &Graph) -> Vec<f64> {
    (0..g.n())
        .map(|u| {
            let nb: Vec<usize> = g
                .neighbors(u)
                .iter()
                .map(|e| e.0)
                .filter(|&v| v != u)
                .collect();
            let k = nb.len();
            if k < 2 {
                return 0.0;
            }
            let mut t = 0;
            for i in 0..k {
                for j in i + 1..k {
                    if g.has_edge(nb[i], nb[j]) {
                        t += 1;
                    }
                }
            }
            2.0 * t as f64 / (k * (k - 1)) as f64
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn centralities() {
        // star: centre 0
        let star = Graph::from_edges(
            5,
            false,
            &[(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0), (0, 4, 1.0)],
        )
        .unwrap();
        let b = betweenness_centrality(&star);
        assert!((b[0] - 1.0).abs() < 1e-9 && b[1] == 0.0, "{b:?}");
        assert_eq!(degree_centrality(&star)[0], 1.0);
        assert!((closeness_centrality(&star)[0] - 1.0).abs() < 1e-12);
        let pr = pagerank(&star, 0.85, 1e-12, 200);
        assert!(pr[0] > pr[1] && (pr.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        let tri = Graph::from_edges(3, false, &[(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0)]).unwrap();
        assert_eq!(clustering_coefficient(&tri), vec![1.0; 3]);
        let g = Graph::from_edges(
            4,
            false,
            &[(0, 1, 1.0), (1, 2, 2.0), (0, 2, 3.0), (2, 3, 1.0)],
        )
        .unwrap();
        let (e, w) = minimum_spanning_tree(&g);
        assert_eq!((e.len(), w), (3, 4.0));
    }
}
