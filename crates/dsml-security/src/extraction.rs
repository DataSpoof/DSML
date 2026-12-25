//! Spotting clients that try to copy a model through its prediction API.
//!
//! A copy needs many *different* queries, and efficient attacks place them close to the decision
//! boundary, where every answer teaches the most. [`ExtractionMonitor`] counts both for every client.
//! It is a heuristic: a patient attacker who stays below the limits, or who spreads the work over
//! many identities, is not seen. Use it together with rate limits, and return class labels
//! instead of probabilities where that is enough.

use dsml_core::Matrix;
use std::collections::hash_map::RandomState;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub struct ExtractionConfig {
    /// Counting starts over after this time.
    pub window: Duration,
    /// Different rows a client may ask about per window. As a rule of thumb, use the number of rows the
    /// model was trained on, or fewer.
    pub max_distinct_rows: usize,
    /// A row counts as "near the boundary" when the two most likely classes are this close.
    pub margin: f64,
    /// Alert when more than this share of a client's distinct rows is near the boundary...
    pub max_boundary_share: f64,
    /// ...but only once it has sent this many of them.
    pub min_rows: usize,
}

impl Default for ExtractionConfig {
    fn default() -> Self {
        ExtractionConfig {
            window: Duration::from_secs(24 * 3600),
            max_distinct_rows: 50_000,
            margin: 0.1,
            max_boundary_share: 0.5,
            min_rows: 500,
        }
    }
}

/// Why a client looks suspicious.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ExtractionAlert {
    TooManyDistinctRows { rows: usize },
    BoundarySeeking { share: f64, rows: usize },
}

impl std::fmt::Display for ExtractionAlert {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooManyDistinctRows { rows } => write!(f, "{rows} different rows"),
            Self::BoundarySeeking { share, rows } => write!(
                f,
                "{:.0}% of {rows} different rows lie near the decision boundary",
                share * 100.0
            ),
        }
    }
}

struct Client {
    since: Instant,
    seen: HashSet<u64>,
    near: usize,
}

/// Clients watched at once; beyond this the one with the fewest rows is dropped.
const MAX_CLIENTS: usize = 10_000;

/// Watches all clients of one model.
pub struct ExtractionMonitor {
    cfg: ExtractionConfig,
    hasher: RandomState,
    clients: Mutex<HashMap<String, Client>>,
}

impl ExtractionMonitor {
    pub fn new(cfg: ExtractionConfig) -> Self {
        ExtractionMonitor {
            cfg,
            hasher: RandomState::new(),
            clients: Mutex::new(HashMap::new()),
        }
    }
    /// Whether the client is over a limit already (for refusing requests before running the model).
    pub fn status(&self, client: &str) -> Option<ExtractionAlert> {
        self.status_at(client, Instant::now())
    }
    fn status_at(&self, client: &str, now: Instant) -> Option<ExtractionAlert> {
        let m = self.clients.lock().expect("extraction monitor lock");
        let c = m.get(client)?;
        if now.saturating_duration_since(c.since) >= self.cfg.window {
            return None;
        }
        self.judge(c)
    }
    fn judge(&self, c: &Client) -> Option<ExtractionAlert> {
        let rows = c.seen.len();
        if rows > self.cfg.max_distinct_rows {
            return Some(ExtractionAlert::TooManyDistinctRows { rows });
        }
        let share = c.near as f64 / rows.max(1) as f64;
        (rows >= self.cfg.min_rows && share > self.cfg.max_boundary_share)
            .then_some(ExtractionAlert::BoundarySeeking { share, rows })
    }
    /// Count a request. `proba` holds the class probabilities if the model has them.
    pub fn observe(
        &self,
        client: &str,
        x: &Matrix,
        proba: Option<&Matrix>,
    ) -> Option<ExtractionAlert> {
        self.observe_at(client, x, proba, Instant::now())
    }
    fn observe_at(
        &self,
        client: &str,
        x: &Matrix,
        proba: Option<&Matrix>,
        now: Instant,
    ) -> Option<ExtractionAlert> {
        let mut m = self.clients.lock().expect("extraction monitor lock");
        if m.len() >= MAX_CLIENTS && !m.contains_key(client) {
            let window = self.cfg.window;
            m.retain(|_, c| now.saturating_duration_since(c.since) < window);
            if m.len() >= MAX_CLIENTS {
                let quiet = m.iter().min_by_key(|(_, c)| c.seen.len());
                if let Some(k) = quiet.map(|(k, _)| k.clone()) {
                    m.remove(&k);
                }
            }
        }
        let fresh = || Client {
            since: now,
            seen: HashSet::new(),
            near: 0,
        };
        let c = m.entry(client.to_string()).or_insert_with(fresh);
        if now.saturating_duration_since(c.since) >= self.cfg.window {
            *c = fresh();
        }
        for r in 0..x.nrows() {
            if c.seen.len() > self.cfg.max_distinct_rows {
                break; // already over the limit; stop using memory
            }
            let mut h = self.hasher.build_hasher();
            x.row(r).iter().for_each(|v| v.to_bits().hash(&mut h));
            let near = proba
                .filter(|p| r < p.nrows())
                .is_some_and(|p| margin(p.row(r)) < self.cfg.margin);
            if c.seen.insert(h.finish()) && near {
                c.near += 1;
            }
        }
        self.judge(c)
    }
}

/// Difference between the two largest probabilities.
fn margin(p: &[f64]) -> f64 {
    let (mut a, mut b) = (0.0, 0.0);
    for &v in p {
        if v > a {
            (a, b) = (v, a);
        } else if v > b {
            b = v;
        }
    }
    a - b
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flags_volume_and_boundary_seeking() {
        let cfg = ExtractionConfig {
            max_distinct_rows: 1000,
            min_rows: 100,
            ..Default::default()
        };
        let m = ExtractionMonitor::new(cfg);
        let rows = |n: usize, off: usize| Matrix::from_fn(n, 2, |i, j| (i + off) as f64 + j as f64);
        let proba =
            |n: usize, p: f64| Matrix::from_fn(n, 2, |_, j| if j == 0 { p } else { 1.0 - p });
        // a normal client, also when it repeats itself
        for _ in 0..50 {
            assert!(m
                .observe("shop", &rows(200, 0), Some(&proba(200, 0.9)))
                .is_none());
        }
        let a = m.observe("thief", &rows(200, 0), Some(&proba(200, 0.52)));
        assert!(matches!(
            a,
            Some(ExtractionAlert::BoundarySeeking { rows: 200, .. })
        ));
        assert_eq!(m.status("thief"), a);
        let a = m.observe("bulk", &rows(1500, 0), None);
        assert!(matches!(
            a,
            Some(ExtractionAlert::TooManyDistinctRows { rows: 1001 })
        ));
        assert!(m.status("shop").is_none() && m.status("unknown").is_none());
        // forgotten after the window
        let later = Instant::now() + cfg.window;
        assert!(m.status_at("bulk", later).is_none());
        assert!(m.observe_at("bulk", &rows(5, 0), None, later).is_none());
    }
}
