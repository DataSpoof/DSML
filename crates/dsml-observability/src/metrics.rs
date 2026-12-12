//! Metrics registry: counters, gauges and histograms (with p50/p95/p99), exportable
//! in Prometheus text format.

use std::collections::BTreeMap;
use std::sync::Mutex;

#[derive(Default)]
struct Inner {
    counters: BTreeMap<String, f64>,
    gauges: BTreeMap<String, f64>,
    histograms: BTreeMap<String, Vec<f64>>,
}

/// Summary of a histogram.
#[derive(Clone, Debug, PartialEq)]
pub struct HistogramSummary {
    pub count: usize,
    pub mean: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

/// Thread-safe metrics registry.
#[derive(Default)]
pub struct MetricsRegistry {
    inner: Mutex<Inner>,
}

fn sanitize(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

impl MetricsRegistry {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn inc(&self, name: &str, by: f64) {
        *self
            .inner
            .lock()
            .expect("metrics lock")
            .counters
            .entry(sanitize(name))
            .or_insert(0.0) += by;
    }
    pub fn set_gauge(&self, name: &str, v: f64) {
        self.inner
            .lock()
            .expect("metrics lock")
            .gauges
            .insert(sanitize(name), v);
    }
    pub fn observe(&self, name: &str, v: f64) {
        self.inner
            .lock()
            .expect("metrics lock")
            .histograms
            .entry(sanitize(name))
            .or_default()
            .push(v);
    }
    pub fn counter(&self, name: &str) -> f64 {
        self.inner
            .lock()
            .expect("metrics lock")
            .counters
            .get(&sanitize(name))
            .copied()
            .unwrap_or(0.0)
    }
    pub fn gauge(&self, name: &str) -> Option<f64> {
        self.inner
            .lock()
            .expect("metrics lock")
            .gauges
            .get(&sanitize(name))
            .copied()
    }
    pub fn summary(&self, name: &str) -> Option<HistogramSummary> {
        let inner = self.inner.lock().expect("metrics lock");
        let v = inner.histograms.get(&sanitize(name))?;
        if v.is_empty() {
            return None;
        }
        let mut s = v.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let q = |p: f64| s[((p * (s.len() - 1) as f64).round() as usize).min(s.len() - 1)];
        Some(HistogramSummary {
            count: s.len(),
            mean: s.iter().sum::<f64>() / s.len() as f64,
            p50: q(0.5),
            p95: q(0.95),
            p99: q(0.99),
            max: *s.last().expect("non-empty"),
        })
    }
    /// Prometheus text exposition.
    pub fn to_prometheus(&self) -> String {
        let inner = self.inner.lock().expect("metrics lock");
        let mut out = String::new();
        for (k, v) in &inner.counters {
            out.push_str(&format!("# TYPE {k} counter\n{k} {v}\n"));
        }
        for (k, v) in &inner.gauges {
            out.push_str(&format!("# TYPE {k} gauge\n{k} {v}\n"));
        }
        drop(inner);
        let names: Vec<String> = self
            .inner
            .lock()
            .expect("metrics lock")
            .histograms
            .keys()
            .cloned()
            .collect();
        for k in names {
            if let Some(s) = self.summary(&k) {
                out.push_str(&format!(
                    "# TYPE {k} summary\n{k}{{quantile=\"0.5\"}} {}\n{k}{{quantile=\"0.95\"}} {}\n{k}{{quantile=\"0.99\"}} {}\n{k}_count {}\n",
                    s.p50, s.p95, s.p99, s.count
                ));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn metrics() {
        let m = MetricsRegistry::new();
        m.inc("predictions_total", 3.0);
        m.inc("predictions_total", 2.0);
        m.set_gauge("model.accuracy", 0.91);
        for i in 1..=100 {
            m.observe("latency_ms", i as f64);
        }
        assert_eq!(m.counter("predictions_total"), 5.0);
        let s = m.summary("latency_ms").unwrap();
        assert_eq!(s.p95, 95.0);
        assert!(m.to_prometheus().contains("model_accuracy 0.91"));
    }
}
