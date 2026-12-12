//! Governance: dataset fingerprints, model lineage graph and environment snapshots
//! ("Reproducible AI Execution").

use dsml_core::{HardwareInfo, Json, Matrix};
use dsml_security::crypto::Sha256;
use std::collections::BTreeMap;

/// Content hash of a dataset (shape + every value bit pattern + optional target).
pub fn dataset_fingerprint(x: &Matrix, y: Option<&[f64]>) -> String {
    let mut h = Sha256::new();
    h.update(&(x.nrows() as u64).to_le_bytes());
    h.update(&(x.ncols() as u64).to_le_bytes());
    for v in x.as_slice() {
        h.update(&v.to_le_bytes());
    }
    if let Some(y) = y {
        h.update(b"target");
        for v in y {
            h.update(&v.to_le_bytes());
        }
    }
    dsml_security::to_hex(&h.finalize())
}

/// Snapshot of the execution environment.
#[derive(Clone, Debug, PartialEq)]
pub struct EnvironmentSnapshot {
    pub dsml_version: &'static str,
    pub os: &'static str,
    pub arch: &'static str,
    pub logical_cores: usize,
    pub simd: &'static str,
    pub env_vars: BTreeMap<String, String>,
}

impl EnvironmentSnapshot {
    /// Capture the environment. Only DSML_* variables are recorded (never secrets).
    pub fn capture() -> Self {
        let hw = HardwareInfo::detect();
        let env_vars = std::env::vars()
            .filter(|(k, _)| {
                k.starts_with("DSML_")
                    && !k.contains("KEY")
                    && !k.contains("SECRET")
                    && !k.contains("TOKEN")
            })
            .collect();
        EnvironmentSnapshot {
            dsml_version: dsml_core::VERSION,
            os: hw.os,
            arch: hw.arch,
            logical_cores: hw.logical_cores,
            simd: hw.best_simd(),
            env_vars,
        }
    }
    pub fn to_json(&self) -> Json {
        let mut env = Json::object();
        for (k, v) in &self.env_vars {
            env.insert(k.clone(), v.as_str());
        }
        Json::object()
            .with("dsml_version", self.dsml_version)
            .with("os", self.os)
            .with("arch", self.arch)
            .with("logical_cores", self.logical_cores)
            .with("simd", self.simd)
            .with("env", env)
    }
}

/// A lineage node: dataset, transformation, model or deployment.
#[derive(Clone, Debug, PartialEq)]
pub struct LineageNode {
    pub id: String,
    pub kind: String,
    pub attributes: BTreeMap<String, String>,
}

/// Directed lineage graph (e.g. dataset → pipeline → model → deployment).
#[derive(Clone, Debug, Default)]
pub struct LineageGraph {
    pub nodes: BTreeMap<String, LineageNode>,
    pub edges: Vec<(String, String, String)>,
}

impl LineageGraph {
    pub fn add_node(&mut self, id: &str, kind: &str, attrs: &[(&str, &str)]) {
        self.nodes.insert(
            id.to_string(),
            LineageNode {
                id: id.to_string(),
                kind: kind.to_string(),
                attributes: attrs
                    .iter()
                    .map(|(a, b)| (a.to_string(), b.to_string()))
                    .collect(),
            },
        );
    }
    pub fn add_edge(&mut self, from: &str, to: &str, relation: &str) {
        self.edges
            .push((from.to_string(), to.to_string(), relation.to_string()));
    }
    /// All transitive upstream nodes of `id` (what this model was derived from).
    pub fn upstream(&self, id: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut stack = vec![id.to_string()];
        while let Some(cur) = stack.pop() {
            for (f, t, _) in &self.edges {
                if *t == cur && !out.contains(f) {
                    out.push(f.clone());
                    stack.push(f.clone());
                }
            }
        }
        out
    }
    pub fn to_json(&self) -> Json {
        let nodes: Vec<Json> = self
            .nodes
            .values()
            .map(|n| {
                let mut a = Json::object();
                for (k, v) in &n.attributes {
                    a.insert(k.clone(), v.as_str());
                }
                Json::object()
                    .with("id", n.id.as_str())
                    .with("kind", n.kind.as_str())
                    .with("attributes", a)
            })
            .collect();
        let edges: Vec<Json> = self
            .edges
            .iter()
            .map(|(f, t, r)| {
                Json::object()
                    .with("from", f.as_str())
                    .with("to", t.as_str())
                    .with("relation", r.as_str())
            })
            .collect();
        Json::object()
            .with("nodes", Json::Array(nodes))
            .with("edges", Json::Array(edges))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fingerprints_and_lineage() {
        let a = Matrix::from_rows(vec![vec![1.0, 2.0]]).unwrap();
        let b = Matrix::from_rows(vec![vec![1.0, 2.000001]]).unwrap();
        assert_ne!(dataset_fingerprint(&a, None), dataset_fingerprint(&b, None));
        assert_eq!(
            dataset_fingerprint(&a, Some(&[1.0])),
            dataset_fingerprint(&a, Some(&[1.0]))
        );
        let mut g = LineageGraph::default();
        g.add_node("ds1", "dataset", &[("sha256", "abc")]);
        g.add_node("pipe", "pipeline", &[]);
        g.add_node("m1", "model", &[]);
        g.add_edge("ds1", "pipe", "input");
        g.add_edge("pipe", "m1", "produced");
        assert_eq!(
            g.upstream("m1"),
            vec!["pipe".to_string(), "ds1".to_string()]
        );
        assert!(EnvironmentSnapshot::capture().logical_cores >= 1);
    }
}
