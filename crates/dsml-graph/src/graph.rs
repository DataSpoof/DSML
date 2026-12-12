//! Core graph type and traversals.

use dsml_core::{DsmlError, Result};
use std::collections::VecDeque;

/// Adjacency-list graph with `f64` edge weights. Nodes are `0..n`.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Graph {
    pub directed: bool,
    adj: Vec<Vec<(usize, f64)>>,
}

impl Graph {
    pub fn new(n: usize, directed: bool) -> Self {
        Graph {
            directed,
            adj: vec![vec![]; n],
        }
    }
    pub fn undirected(n: usize) -> Self {
        Self::new(n, false)
    }
    pub fn directed(n: usize) -> Self {
        Self::new(n, true)
    }
    pub fn from_edges(n: usize, directed: bool, edges: &[(usize, usize, f64)]) -> Result<Self> {
        let mut g = Self::new(n, directed);
        for &(u, v, w) in edges {
            g.add_edge(u, v, w)?;
        }
        Ok(g)
    }
    /// Parse "u v [w]" lines (comments with `#`). Node count = max id + 1.
    pub fn parse_edge_list(text: &str, directed: bool) -> Result<Self> {
        let mut edges = vec![];
        for (i, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let p: Vec<&str> = line.split_whitespace().collect();
            let bad =
                || DsmlError::invalid(format!("edge list line {}: expected 'u v [w]'", i + 1));
            if p.len() < 2 || p.len() > 3 {
                return Err(bad());
            }
            let u: usize = p[0].parse().map_err(|_| bad())?;
            let v: usize = p[1].parse().map_err(|_| bad())?;
            let w: f64 = if p.len() == 3 {
                p[2].parse().map_err(|_| bad())?
            } else {
                1.0
            };
            if u > 10_000_000 || v > 10_000_000 {
                return Err(DsmlError::resource("node id exceeds 10M limit"));
            }
            edges.push((u, v, w));
        }
        let n = edges.iter().map(|e| e.0.max(e.1) + 1).max().unwrap_or(0);
        Self::from_edges(n, directed, &edges)
    }
    pub fn n(&self) -> usize {
        self.adj.len()
    }
    pub fn add_node(&mut self) -> usize {
        self.adj.push(vec![]);
        self.adj.len() - 1
    }
    pub fn add_edge(&mut self, u: usize, v: usize, w: f64) -> Result<()> {
        if u >= self.n() || v >= self.n() {
            return Err(DsmlError::invalid(format!(
                "edge ({u},{v}) out of range for {} nodes",
                self.n()
            )));
        }
        if !w.is_finite() {
            return Err(DsmlError::invalid("edge weight must be finite"));
        }
        self.adj[u].push((v, w));
        if !self.directed && u != v {
            self.adj[v].push((u, w));
        }
        Ok(())
    }
    pub fn neighbors(&self, u: usize) -> &[(usize, f64)] {
        &self.adj[u]
    }
    pub fn degree(&self, u: usize) -> usize {
        self.adj[u].len()
    }
    pub fn has_edge(&self, u: usize, v: usize) -> bool {
        self.adj[u].iter().any(|e| e.0 == v)
    }
    /// All edges (u, v, w); for undirected graphs each edge once with u ≤ v.
    pub fn edges(&self) -> Vec<(usize, usize, f64)> {
        let mut out = vec![];
        for u in 0..self.n() {
            for &(v, w) in &self.adj[u] {
                if self.directed || u <= v {
                    out.push((u, v, w));
                }
            }
        }
        out
    }
    pub fn n_edges(&self) -> usize {
        self.edges().len()
    }
    pub fn bfs(&self, s: usize) -> Vec<usize> {
        let mut seen = vec![false; self.n()];
        let mut order = vec![];
        let mut q = VecDeque::from([s]);
        seen[s] = true;
        while let Some(u) = q.pop_front() {
            order.push(u);
            for &(v, _) in &self.adj[u] {
                if !seen[v] {
                    seen[v] = true;
                    q.push_back(v);
                }
            }
        }
        order
    }
    /// Unweighted hop distances from `s` (`usize::MAX` = unreachable).
    pub fn hop_distances(&self, s: usize) -> Vec<usize> {
        let mut d = vec![usize::MAX; self.n()];
        d[s] = 0;
        let mut q = VecDeque::from([s]);
        while let Some(u) = q.pop_front() {
            for &(v, _) in &self.adj[u] {
                if d[v] == usize::MAX {
                    d[v] = d[u] + 1;
                    q.push_back(v);
                }
            }
        }
        d
    }
    /// Iterative DFS pre-order.
    pub fn dfs(&self, s: usize) -> Vec<usize> {
        let mut seen = vec![false; self.n()];
        let mut order = vec![];
        let mut stack = vec![s];
        while let Some(u) = stack.pop() {
            if seen[u] {
                continue;
            }
            seen[u] = true;
            order.push(u);
            for &(v, _) in self.adj[u].iter().rev() {
                if !seen[v] {
                    stack.push(v);
                }
            }
        }
        order
    }
    /// Connected components (weakly connected for directed graphs): label per node.
    pub fn connected_components(&self) -> Vec<usize> {
        let n = self.n();
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], x: usize) -> usize {
            let mut r = x;
            while p[r] != r {
                r = p[r];
            }
            let mut c = x;
            while p[c] != r {
                let nx = p[c];
                p[c] = r;
                c = nx;
            }
            r
        }
        for (u, v, _) in self.edges() {
            let (a, b) = (find(&mut parent, u), find(&mut parent, v));
            if a != b {
                parent[a] = b;
            }
        }
        let mut label = vec![usize::MAX; n];
        let mut next = 0;
        let mut out = vec![0; n];
        for u in 0..n {
            let r = find(&mut parent, u);
            if label[r] == usize::MAX {
                label[r] = next;
                next += 1;
            }
            out[u] = label[r];
        }
        out
    }
    /// Kahn's topological sort; errors on cycles.
    pub fn topological_sort(&self) -> Result<Vec<usize>> {
        if !self.directed {
            return Err(DsmlError::invalid(
                "topological sort requires a directed graph",
            ));
        }
        let mut indeg = vec![0usize; self.n()];
        for u in 0..self.n() {
            for &(v, _) in &self.adj[u] {
                indeg[v] += 1;
            }
        }
        let mut q: VecDeque<usize> = (0..self.n()).filter(|&u| indeg[u] == 0).collect();
        let mut out = vec![];
        while let Some(u) = q.pop_front() {
            out.push(u);
            for &(v, _) in &self.adj[u] {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    q.push_back(v);
                }
            }
        }
        if out.len() != self.n() {
            return Err(DsmlError::invalid("graph contains a cycle"));
        }
        Ok(out)
    }
    /// Dense adjacency (row-major n×n).
    pub fn adjacency_dense(&self) -> Vec<f64> {
        let n = self.n();
        let mut a = vec![0.0; n * n];
        for u in 0..n {
            for &(v, w) in &self.adj[u] {
                a[u * n + v] += w;
            }
        }
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn traversal_components_topo() {
        let g = Graph::parse_edge_list("0 1\n1 2 # c\n3 4\n", false).unwrap();
        assert_eq!(g.n(), 5);
        assert_eq!(g.bfs(0), vec![0, 1, 2]);
        let c = g.connected_components();
        assert!(c[0] == c[2] && c[0] != c[3]);
        assert_eq!(g.hop_distances(0)[2], 2);
        let d = Graph::from_edges(
            4,
            true,
            &[(0, 1, 1.0), (0, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0)],
        )
        .unwrap();
        let t = d.topological_sort().unwrap();
        assert_eq!(t[0], 0);
        assert_eq!(t[3], 3);
        let cyc = Graph::from_edges(2, true, &[(0, 1, 1.0), (1, 0, 1.0)]).unwrap();
        assert!(cyc.topological_sort().is_err());
        assert!(Graph::parse_edge_list("0 x", false).is_err());
        assert_eq!(d.dfs(0), vec![0, 1, 3, 2]);
    }
}
