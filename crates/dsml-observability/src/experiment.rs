//! Experiment tracking: runs with parameters, metric histories, tags and artifact
//! references, persisted as JSON under a tracking directory.

use crate::lineage::EnvironmentSnapshot;
use dsml_core::{DsmlError, Json, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// One experiment run.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub id: String,
    pub experiment: String,
    pub params: BTreeMap<String, String>,
    pub metrics: BTreeMap<String, Vec<(u64, f64)>>,
    pub tags: BTreeMap<String, String>,
    pub artifacts: Vec<String>,
    pub status: String,
}

impl Run {
    pub fn log_param(&mut self, k: &str, v: impl ToString) {
        self.params.insert(k.to_string(), v.to_string());
    }
    pub fn log_metric(&mut self, k: &str, step: u64, v: f64) {
        self.metrics
            .entry(k.to_string())
            .or_default()
            .push((step, v));
    }
    pub fn set_tag(&mut self, k: &str, v: &str) {
        self.tags.insert(k.to_string(), v.to_string());
    }
    pub fn log_artifact(&mut self, path: &str) {
        self.artifacts.push(path.to_string());
    }
    pub fn last_metric(&self, k: &str) -> Option<f64> {
        self.metrics.get(k).and_then(|v| v.last()).map(|(_, v)| *v)
    }
    pub fn to_json(&self) -> Json {
        let mut params = Json::object();
        for (k, v) in &self.params {
            params.insert(k.clone(), v.as_str());
        }
        let mut tags = Json::object();
        for (k, v) in &self.tags {
            tags.insert(k.clone(), v.as_str());
        }
        let mut metrics = Json::object();
        for (k, v) in &self.metrics {
            metrics.insert(
                k.clone(),
                Json::Array(
                    v.iter()
                        .map(|(s, x)| Json::Array(vec![Json::from(*s), Json::from(*x)]))
                        .collect(),
                ),
            );
        }
        Json::object()
            .with("id", self.id.as_str())
            .with("experiment", self.experiment.as_str())
            .with("status", self.status.as_str())
            .with("params", params)
            .with("metrics", metrics)
            .with("tags", tags)
            .with("artifacts", Json::from(self.artifacts.clone()))
    }
    pub fn from_json(j: &Json) -> Result<Run> {
        let str_map = |k: &str| -> BTreeMap<String, String> {
            j.get(k)
                .and_then(|o| o.as_object())
                .map(|o| {
                    o.iter()
                        .map(|(a, b)| (a.clone(), b.as_str().unwrap_or_default().to_string()))
                        .collect()
                })
                .unwrap_or_default()
        };
        let mut metrics = BTreeMap::new();
        if let Some(o) = j.get("metrics").and_then(|m| m.as_object()) {
            for (k, v) in o {
                let pts = v
                    .as_array()
                    .ok_or_else(|| DsmlError::serialization("metric history must be an array"))?
                    .iter()
                    .filter_map(|p| {
                        p.as_array()
                            .and_then(|a| Some((a.first()?.as_f64()? as u64, a.get(1)?.as_f64()?)))
                    })
                    .collect();
                metrics.insert(k.clone(), pts);
            }
        }
        Ok(Run {
            id: j.req_str("id")?.to_string(),
            experiment: j.req_str("experiment")?.to_string(),
            status: j.req_str("status")?.to_string(),
            params: str_map("params"),
            tags: str_map("tags"),
            metrics,
            artifacts: j
                .get("artifacts")
                .and_then(|a| a.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|s| s.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default(),
        })
    }
}

/// File-backed experiment tracker.
pub struct ExperimentTracker {
    root: PathBuf,
    counter: u64,
}

impl ExperimentTracker {
    pub fn new(root: &Path) -> Result<Self> {
        std::fs::create_dir_all(root)?;
        Ok(ExperimentTracker {
            root: root.to_path_buf(),
            counter: 0,
        })
    }
    /// Start a run; the environment snapshot is attached automatically as tags.
    pub fn start_run(&mut self, experiment: &str) -> Run {
        self.counter += 1;
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut run = Run {
            id: format!("{ts:x}-{}", self.counter),
            experiment: experiment.to_string(),
            params: BTreeMap::new(),
            metrics: BTreeMap::new(),
            tags: BTreeMap::new(),
            artifacts: Vec::new(),
            status: "running".into(),
        };
        let env = EnvironmentSnapshot::capture();
        run.set_tag("env.os", env.os);
        run.set_tag("env.arch", env.arch);
        run.set_tag("env.dsml_version", env.dsml_version);
        run.set_tag("env.cpus", &env.logical_cores.to_string());
        run
    }
    /// Persist a run (status set to `finished`).
    pub fn end_run(&self, mut run: Run) -> Result<PathBuf> {
        run.status = "finished".into();
        let dir = self.root.join(sanitize(&run.experiment));
        std::fs::create_dir_all(&dir)?;
        let p = dir.join(format!("{}.json", sanitize(&run.id)));
        std::fs::write(&p, run.to_json().to_string_pretty())?;
        Ok(p)
    }
    /// Load all runs of an experiment.
    pub fn runs(&self, experiment: &str) -> Result<Vec<Run>> {
        let dir = self.root.join(sanitize(experiment));
        let mut out = Vec::new();
        if !dir.exists() {
            return Ok(out);
        }
        for e in std::fs::read_dir(dir)? {
            let p = e?.path();
            if p.extension().map(|x| x == "json").unwrap_or(false) {
                out.push(Run::from_json(&Json::parse(&std::fs::read_to_string(p)?)?)?);
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(out)
    }
    /// Best run by the last value of `metric`.
    pub fn best_run(&self, experiment: &str, metric: &str, maximize: bool) -> Result<Option<Run>> {
        let runs = self.runs(experiment)?;
        Ok(runs
            .into_iter()
            .filter(|r| r.last_metric(metric).is_some())
            .max_by(|a, b| {
                let (x, y) = (
                    a.last_metric(metric).unwrap_or(f64::NAN),
                    b.last_metric(metric).unwrap_or(f64::NAN),
                );
                let o = x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal);
                if maximize {
                    o
                } else {
                    o.reverse()
                }
            }))
    }
}

fn sanitize(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn track_runs() {
        let dir = std::env::temp_dir().join(format!("dsml_exp_{}", std::process::id()));
        let mut t = ExperimentTracker::new(&dir).unwrap();
        for (i, acc) in [0.8, 0.9, 0.85].iter().enumerate() {
            let mut r = t.start_run("churn");
            r.log_param("max_depth", i + 3);
            r.log_metric("accuracy", 0, *acc);
            t.end_run(r).unwrap();
        }
        assert_eq!(t.runs("churn").unwrap().len(), 3);
        let best = t.best_run("churn", "accuracy", true).unwrap().unwrap();
        assert_eq!(best.params["max_depth"], "4");
        std::fs::remove_dir_all(dir).ok();
    }
}
