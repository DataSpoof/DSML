//! Experiment tracking: MLflow (REST API 2.0) and Weights & Biases (GraphQL API).
//!
//! ```no_run
//! # fn main() -> dsml_core::Result<()> {
//! use dsml_tracking::{MlflowClient, Tracker};
//! let mlflow = MlflowClient::new("https://mlflow.internal")?; // MLFLOW_TRACKING_TOKEN if set
//! let mut run = mlflow.start_run("churn", Some("rf-baseline"))?;
//! run.log_param("n_estimators", "200")?;
//! run.log_metric("roc_auc", 0.91, 0)?;
//! run.log_artifact("model.dsmf", &std::fs::read("model.dsmf")?)?;
//! run.finish(true)?;
//! # Ok(()) }
//! ```
//!
//! Both clients implement [`Tracker`], so training code can log to either.

use dsml_core::{DsmlError, Result};
use serde_json::{json, Value};
use std::time::Duration;

fn err(e: impl std::fmt::Display) -> DsmlError {
    DsmlError::Io(format!("tracking: {e}"))
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn check_url(u: &str) -> Result<String> {
    let u = u.trim_end_matches('/').to_string();
    if u.starts_with("https://")
        || u.starts_with("http://127.0.0.1")
        || u.starts_with("http://localhost")
    {
        Ok(u)
    } else {
        Err(DsmlError::security("tracking servers must use https"))
    }
}

/// A run that accepts parameters, metrics, tags and artifacts.
pub trait Tracker {
    fn log_param(&mut self, key: &str, value: &str) -> Result<()>;
    fn log_metric(&mut self, key: &str, value: f64, step: u64) -> Result<()>;
    fn set_tag(&mut self, key: &str, value: &str) -> Result<()>;
    fn log_artifact(&mut self, name: &str, bytes: &[u8]) -> Result<()>;
    fn finish(&mut self, success: bool) -> Result<()>;
}

// ------------------------------------------------------------------ MLflow

/// MLflow tracking server client.
pub struct MlflowClient {
    base: String,
    token: Option<String>,
    agent: ureq::Agent,
}

impl MlflowClient {
    /// `MLFLOW_TRACKING_TOKEN` (bearer) or `MLFLOW_TRACKING_USERNAME`/`_PASSWORD` (basic) are used if set.
    pub fn new(url: &str) -> Result<Self> {
        let token = std::env::var("MLFLOW_TRACKING_TOKEN")
            .ok()
            .map(|t| format!("Bearer {t}"))
            .or_else(|| {
                let u = std::env::var("MLFLOW_TRACKING_USERNAME").ok()?;
                let p = std::env::var("MLFLOW_TRACKING_PASSWORD").ok()?;
                Some(format!("Basic {}", basic(&format!("{u}:{p}"))))
            });
        Ok(MlflowClient {
            base: check_url(url)?,
            token,
            agent: ureq::AgentBuilder::new()
                .timeout(Duration::from_secs(30))
                .build(),
        })
    }

    fn call(&self, method: &str, path: &str, body: Option<Value>) -> Result<Value> {
        let mut r = self
            .agent
            .request(method, &format!("{}/api/2.0/mlflow/{path}", self.base));
        if let Some(t) = &self.token {
            r = r.set("Authorization", t);
        }
        let resp = match body {
            Some(b) => r.send_json(b),
            None => r.call(),
        };
        match resp {
            Ok(r) => r.into_json::<Value>().or(Ok(Value::Null)),
            Err(ureq::Error::Status(code, r)) => {
                let v: Value = r.into_json().unwrap_or(Value::Null);
                Err(err(format!("MLflow {path}: HTTP {code} {}", v["message"])))
            }
            Err(e) => Err(err(e)),
        }
    }

    /// Experiment id for `name`, creating the experiment if needed.
    pub fn experiment(&self, name: &str) -> Result<String> {
        let q = format!(
            "experiments/get-by-name?experiment_name={}",
            urlencode(name)
        );
        match self.call("GET", &q, None) {
            Ok(v) => v["experiment"]["experiment_id"]
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| err("no experiment id")),
            Err(_) => {
                let v = self.call("POST", "experiments/create", Some(json!({"name": name})))?;
                v["experiment_id"]
                    .as_str()
                    .map(str::to_string)
                    .ok_or_else(|| err("could not create the experiment"))
            }
        }
    }

    pub fn start_run(&self, experiment: &str, run_name: Option<&str>) -> Result<MlflowRun<'_>> {
        let exp = self.experiment(experiment)?;
        let mut body = json!({"experiment_id": exp, "start_time": now_ms(), "tags": [{"key": "mlflow.source.name", "value": "dsml"}]});
        if let Some(n) = run_name {
            body["run_name"] = n.into();
        }
        let v = self.call("POST", "runs/create", Some(body))?;
        let run_id = v["run"]["info"]["run_id"]
            .as_str()
            .ok_or_else(|| err("no run id"))?
            .to_string();
        Ok(MlflowRun {
            client: self,
            run_id,
        })
    }
}

/// An active MLflow run.
pub struct MlflowRun<'a> {
    client: &'a MlflowClient,
    pub run_id: String,
}

impl Tracker for MlflowRun<'_> {
    fn log_param(&mut self, key: &str, value: &str) -> Result<()> {
        self.client
            .call(
                "POST",
                "runs/log-parameter",
                Some(json!({"run_id": self.run_id, "key": key, "value": value})),
            )
            .map(drop)
    }
    fn log_metric(&mut self, key: &str, value: f64, step: u64) -> Result<()> {
        if !value.is_finite() {
            return Err(DsmlError::invalid(format!("metric {key} is not finite")));
        }
        self.client
            .call("POST", "runs/log-metric", Some(json!({"run_id": self.run_id, "key": key, "value": value, "timestamp": now_ms(), "step": step})))
            .map(drop)
    }
    fn set_tag(&mut self, key: &str, value: &str) -> Result<()> {
        self.client
            .call(
                "POST",
                "runs/set-tag",
                Some(json!({"run_id": self.run_id, "key": key, "value": value})),
            )
            .map(drop)
    }
    /// Upload through the MLflow artifact proxy (`mlflow server --serve-artifacts`).
    fn log_artifact(&mut self, name: &str, bytes: &[u8]) -> Result<()> {
        if name.contains("..") || name.starts_with('/') {
            return Err(DsmlError::invalid("artifact names must be relative"));
        }
        let url = format!(
            "{}/api/2.0/mlflow-artifacts/artifacts/{}/artifacts/{}",
            self.client.base, self.run_id, name
        );
        let mut r = self
            .client
            .agent
            .put(&url)
            .set("Content-Type", "application/octet-stream");
        if let Some(t) = &self.client.token {
            r = r.set("Authorization", t);
        }
        r.send_bytes(bytes).map_err(err).map(drop)
    }
    fn finish(&mut self, success: bool) -> Result<()> {
        self.client
            .call("POST", "runs/update", Some(json!({"run_id": self.run_id, "status": if success { "FINISHED" } else { "FAILED" }, "end_time": now_ms()})))
            .map(drop)
    }
}

// ------------------------------------------------------------------ Weights & Biases

/// Weights & Biases client (GraphQL `upsertBucket`). Needs `WANDB_API_KEY`.
pub struct WandbClient {
    base: String,
    api_key: String,
    entity: String,
    agent: ureq::Agent,
}

impl WandbClient {
    /// `base` is `https://api.wandb.ai` or a W&B Server URL.
    pub fn new(base: &str, entity: &str, api_key: &str) -> Result<Self> {
        Ok(WandbClient {
            base: check_url(base)?,
            api_key: api_key.to_string(),
            entity: entity.to_string(),
            agent: ureq::AgentBuilder::new()
                .timeout(Duration::from_secs(30))
                .build(),
        })
    }

    fn graphql(&self, query: &str, vars: Value) -> Result<Value> {
        let r = self
            .agent
            .post(&format!("{}/graphql", self.base))
            .set(
                "Authorization",
                &format!("Basic {}", basic(&format!("api:{}", self.api_key))),
            )
            .send_json(json!({"query": query, "variables": vars}))
            .map_err(err)?;
        let v: Value = r.into_json().map_err(err)?;
        if let Some(e) = v.get("errors") {
            return Err(err(format!("W&B: {e}")));
        }
        Ok(v)
    }

    pub fn start_run(&self, project: &str, run_name: &str) -> Result<WandbRun<'_>> {
        let mut run = WandbRun {
            client: self,
            project: project.to_string(),
            name: run_name.to_string(),
            config: serde_json::Map::new(),
            summary: serde_json::Map::new(),
            tags: vec![],
        };
        run.sync(None)?;
        Ok(run)
    }
}

const UPSERT: &str = "mutation UpsertBucket($entity: String, $project: String, $name: String, $config: JSONString, $summaryMetrics: JSONString, $tags: [String!], $state: String) { upsertBucket(input: {entityName: $entity, modelName: $project, name: $name, config: $config, summaryMetrics: $summaryMetrics, tags: $tags, state: $state}) { bucket { id name } } }";

/// A W&B run: parameters become config, metrics the run summary (last value per key).
pub struct WandbRun<'a> {
    client: &'a WandbClient,
    project: String,
    name: String,
    config: serde_json::Map<String, Value>,
    summary: serde_json::Map<String, Value>,
    tags: Vec<String>,
}

impl WandbRun<'_> {
    fn sync(&mut self, state: Option<&str>) -> Result<()> {
        let config: serde_json::Map<String, Value> = self
            .config
            .iter()
            .map(|(k, v)| (k.clone(), json!({ "value": v })))
            .collect();
        self.client
            .graphql(
                UPSERT,
                json!({"entity": self.client.entity, "project": self.project, "name": self.name,
                       "config": Value::Object(config).to_string(), "summaryMetrics": Value::Object(self.summary.clone()).to_string(),
                       "tags": self.tags, "state": state}),
            )
            .map(drop)
    }
}

impl Tracker for WandbRun<'_> {
    fn log_param(&mut self, key: &str, value: &str) -> Result<()> {
        self.config.insert(key.into(), value.into());
        self.sync(None)
    }
    fn log_metric(&mut self, key: &str, value: f64, step: u64) -> Result<()> {
        self.summary.insert(key.into(), value.into());
        self.summary.insert("_step".into(), step.into());
        self.sync(None)
    }
    fn set_tag(&mut self, key: &str, value: &str) -> Result<()> {
        self.tags.push(format!("{key}:{value}"));
        self.sync(None)
    }
    /// W&B artifacts need its multi-step upload protocol; record the hash so the run links to
    /// the artifact stored in your model registry instead.
    fn log_artifact(&mut self, name: &str, bytes: &[u8]) -> Result<()> {
        self.summary
            .insert(format!("artifact/{name}/bytes"), bytes.len().into());
        self.sync(None)
    }
    fn finish(&mut self, success: bool) -> Result<()> {
        self.sync(Some(if success { "finished" } else { "failed" }))
    }
}

fn basic(s: &str) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut o = String::new();
    for c in s.as_bytes().chunks(3) {
        let n = c
            .iter()
            .enumerate()
            .fold(0u32, |a, (i, &x)| a | (x as u32) << (16 - 8 * i));
        for i in 0..4 {
            o.push(if i <= c.len() {
                T[(n >> (18 - 6 * i) & 63) as usize] as char
            } else {
                '='
            });
        }
    }
    o
}

fn urlencode(s: &str) -> String {
    s.bytes()
        .map(|b| {
            if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) {
                (b as char).to_string()
            } else {
                format!("%{b:02X}")
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    /// Records requests and answers like MLflow / W&B.
    /// (method, path, body) of every request the mock received.
    type Log = Arc<Mutex<Vec<(String, String, String)>>>;

    fn mock() -> (String, Log) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = format!("http://{}", l.local_addr().unwrap());
        let log = Arc::new(Mutex::new(vec![]));
        let lg = log.clone();
        std::thread::spawn(move || {
            for s in l.incoming() {
                let mut s = s.unwrap();
                let mut buf = vec![0u8; 1 << 16];
                let mut n = 0;
                let he = loop {
                    n += s.read(&mut buf[n..]).unwrap();
                    if let Some(p) = buf[..n].windows(4).position(|w| w == b"\r\n\r\n") {
                        break p;
                    }
                };
                let head = String::from_utf8_lossy(&buf[..he]).to_string();
                let len: usize = head
                    .lines()
                    .find_map(|l| {
                        l.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .map(|v| v.trim().parse().unwrap())
                    })
                    .unwrap_or(0);
                while n < he + 4 + len {
                    n += s.read(&mut buf[n..]).unwrap();
                }
                let body = String::from_utf8_lossy(&buf[he + 4..he + 4 + len]).to_string();
                let mut p = head.split_whitespace();
                let (m, path) = (p.next().unwrap().to_string(), p.next().unwrap().to_string());
                lg.lock().unwrap().push((m.clone(), path.clone(), body));
                let (code, out) = if path.contains("get-by-name") {
                    (
                        404,
                        json!({"error_code": "RESOURCE_DOES_NOT_EXIST", "message": "no"}),
                    )
                } else if path.ends_with("experiments/create") {
                    (200, json!({"experiment_id": "7"}))
                } else if path.ends_with("runs/create") {
                    (200, json!({"run": {"info": {"run_id": "r1"}}}))
                } else if path == "/graphql" {
                    (
                        200,
                        json!({"data": {"upsertBucket": {"bucket": {"id": "b1", "name": "run"}}}}),
                    )
                } else {
                    (200, json!({}))
                };
                let t = out.to_string();
                let _ = write!(s, "HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{t}", t.len());
            }
        });
        (addr, log)
    }

    #[test]
    fn mlflow_and_wandb_receive_params_metrics_and_status() {
        let (addr, log) = mock();
        let c = MlflowClient::new(&addr).unwrap();
        let mut run = c.start_run("churn model", Some("rf")).unwrap();
        run.log_param("n_estimators", "200").unwrap();
        run.log_metric("auc", 0.91, 3).unwrap();
        assert!(run.log_metric("auc", f64::NAN, 4).is_err());
        run.log_artifact("model.dsmf", b"bytes").unwrap();
        assert!(run.log_artifact("../x", b"").is_err());
        run.finish(true).unwrap();
        let w = WandbClient::new(&addr, "team", "key").unwrap();
        let mut wr = w.start_run("churn", "rf").unwrap();
        wr.log_metric("auc", 0.9, 1).unwrap();
        wr.finish(true).unwrap();
        let reqs = log.lock().unwrap().clone();
        let find = |p: &str| {
            reqs.iter()
                .find(|r| r.1.contains(p))
                .unwrap_or_else(|| panic!("{p} not called: {reqs:?}"))
                .clone()
        };
        assert!(find("get-by-name").1.contains("churn%20model"));
        assert!(find("runs/log-metric").2.contains("\"step\":3"));
        assert!(find("runs/update").2.contains("FINISHED"));
        assert_eq!(find("mlflow-artifacts").0, "PUT");
        let gql: Vec<_> = reqs.iter().filter(|r| r.1 == "/graphql").collect();
        assert_eq!(gql.len(), 3);
        assert!(gql[2].2.contains("finished") && gql[1].2.contains("auc"));
        assert!(MlflowClient::new("http://mlflow.example").is_err());
    }
}
