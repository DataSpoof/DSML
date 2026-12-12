//! # dsml-observability
//!
//! Observability, reproducibility and governance pillars:
//! * [`log`] structured JSON logs (secrets redacted),
//! * [`trace`] timed spans,
//! * [`metrics`] counters / gauges / histograms with quantiles,
//! * [`profiler`] named timers + [`alloc::TrackingAllocator`] for allocation tracking,
//! * [`experiment`] experiment tracking (params, metrics, artifacts per run),
//! * [`lineage`] dataset fingerprints, model lineage and environment snapshots.

pub mod alloc;
pub mod experiment;
pub mod lineage;
pub mod log;
pub mod metrics;
pub mod profiler;
pub mod trace;

pub use experiment::{ExperimentTracker, Run};
pub use lineage::{dataset_fingerprint, EnvironmentSnapshot, LineageGraph};
pub use log::{Level, Logger};
pub use metrics::MetricsRegistry;
pub use profiler::Profiler;
pub use trace::Span;
