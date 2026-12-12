//! Named-section profiler ("Model Performance Profiler") and a benchmark helper that
//! follows the spec's methodology: warm-up runs, repeated measurements, medians and
//! variability rather than a single best run.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Default)]
pub struct SectionStats {
    pub calls: u64,
    pub total: Duration,
    pub max: Duration,
}

/// Aggregates timings of named code sections.
#[derive(Default)]
pub struct Profiler {
    sections: Mutex<BTreeMap<String, SectionStats>>,
}

impl Profiler {
    pub fn new() -> Self {
        Self::default()
    }
    /// Time a closure under `name`.
    pub fn time<T>(&self, name: &str, f: impl FnOnce() -> T) -> T {
        let t = Instant::now();
        let r = f();
        let d = t.elapsed();
        let mut s = self.sections.lock().expect("profiler lock");
        let e = s.entry(name.to_string()).or_default();
        e.calls += 1;
        e.total += d;
        e.max = e.max.max(d);
        r
    }
    pub fn stats(&self) -> BTreeMap<String, SectionStats> {
        self.sections.lock().expect("profiler lock").clone()
    }
    /// Sections sorted by total time, as a text report (bottleneck first).
    pub fn report(&self) -> String {
        let mut v: Vec<(String, SectionStats)> = self.stats().into_iter().collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.1.total));
        let grand: f64 = v
            .iter()
            .map(|(_, s)| s.total.as_secs_f64())
            .sum::<f64>()
            .max(1e-12);
        let mut out = format!(
            "{:<32} {:>8} {:>12} {:>12} {:>7}\n",
            "section", "calls", "total ms", "max ms", "share"
        );
        for (name, s) in v {
            out.push_str(&format!(
                "{:<32} {:>8} {:>12.3} {:>12.3} {:>6.1}%\n",
                name,
                s.calls,
                s.total.as_secs_f64() * 1e3,
                s.max.as_secs_f64() * 1e3,
                100.0 * s.total.as_secs_f64() / grand
            ));
        }
        out
    }
}

/// Result of a repeated benchmark.
#[derive(Clone, Debug)]
pub struct BenchResult {
    pub name: String,
    pub samples: Vec<f64>,
    pub median_ms: f64,
    pub mean_ms: f64,
    pub std_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
}

/// Run `f` `warmup` times unmeasured, then `repeats` times measured.
pub fn bench<T>(
    name: &str,
    warmup: usize,
    repeats: usize,
    mut f: impl FnMut() -> T,
) -> BenchResult {
    for _ in 0..warmup {
        std::hint::black_box(f());
    }
    let mut samples = Vec::with_capacity(repeats);
    for _ in 0..repeats.max(1) {
        let t = Instant::now();
        std::hint::black_box(f());
        samples.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let mut s = samples.clone();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = s.len() as f64;
    let mean = s.iter().sum::<f64>() / n;
    let std = (s.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
    let median = if s.len() % 2 == 1 {
        s[s.len() / 2]
    } else {
        0.5 * (s[s.len() / 2 - 1] + s[s.len() / 2])
    };
    BenchResult {
        name: name.to_string(),
        median_ms: median,
        mean_ms: mean,
        std_ms: std,
        min_ms: s[0],
        max_ms: *s.last().expect("non-empty"),
        samples,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn profiler_and_bench() {
        let p = Profiler::new();
        for _ in 0..3 {
            p.time("fit", || (0..1000).sum::<u64>());
        }
        assert_eq!(p.stats()["fit"].calls, 3);
        assert!(p.report().contains("fit"));
        let b = bench("sum", 2, 5, || (0..10_000u64).sum::<u64>());
        assert_eq!(b.samples.len(), 5);
        assert!(b.min_ms <= b.median_ms && b.median_ms <= b.max_ms);
    }
}
