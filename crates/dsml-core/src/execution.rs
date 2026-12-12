//! Adaptive execution planner (spec §7.4 "mlpilot-execution").
//!
//! Given a workload description and the detected hardware, choose sequential,
//! parallel or chunked (out-of-core style) execution. Decisions are deterministic,
//! configurable and always come with a human-readable explanation.

use crate::dtype::DType;
use crate::hardware::HardwareInfo;
use crate::memory::{estimate_dense_bytes, human_bytes};
use std::fmt;

/// Description of a computation to plan.
#[derive(Clone, Debug)]
pub struct Workload {
    pub rows: usize,
    pub cols: usize,
    pub dtype: DType,
    /// Fraction of non-zeros (1.0 = dense).
    pub density: f64,
    /// Approximate floating point operations.
    pub flops: f64,
    /// Optional memory limit in bytes.
    pub memory_limit: Option<u128>,
    /// Prefer low latency (single request) over throughput.
    pub latency_sensitive: bool,
}

impl Workload {
    pub fn dense(rows: usize, cols: usize) -> Self {
        Workload {
            rows,
            cols,
            dtype: DType::F64,
            density: 1.0,
            flops: rows as f64 * cols as f64,
            memory_limit: None,
            latency_sensitive: false,
        }
    }
    pub fn with_flops(mut self, flops: f64) -> Self {
        self.flops = flops;
        self
    }
    pub fn with_memory_limit(mut self, bytes: u128) -> Self {
        self.memory_limit = Some(bytes);
        self
    }
}

/// Chosen execution strategy.
#[derive(Clone, Debug, PartialEq)]
pub enum ExecutionStrategy {
    Sequential,
    Parallel {
        threads: usize,
    },
    /// Process rows in chunks to respect a memory limit.
    Chunked {
        chunk_rows: usize,
        threads: usize,
    },
}

/// Planner output.
#[derive(Clone, Debug)]
pub struct ExecutionPlan {
    pub strategy: ExecutionStrategy,
    pub use_sparse_kernels: bool,
    pub estimated_bytes: u128,
    pub simd: &'static str,
    pub reasons: Vec<String>,
}

impl fmt::Display for ExecutionPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "strategy: {:?}", self.strategy)?;
        writeln!(
            f,
            "sparse kernels: {}, SIMD: {}, estimated memory: {}",
            self.use_sparse_kernels,
            self.simd,
            human_bytes(self.estimated_bytes)
        )?;
        for r in &self.reasons {
            writeln!(f, "  - {r}")?;
        }
        Ok(())
    }
}

/// Deterministic, explainable planner.
#[derive(Clone, Debug)]
pub struct ExecutionPlanner {
    pub hardware: HardwareInfo,
    /// Below this many flops, threading overhead dominates.
    pub parallel_threshold_flops: f64,
    /// Use sparse kernels when density is below this.
    pub sparse_threshold: f64,
    /// Thread cap (0 = all cores).
    pub max_threads: usize,
}

impl Default for ExecutionPlanner {
    fn default() -> Self {
        ExecutionPlanner {
            hardware: HardwareInfo::detect(),
            parallel_threshold_flops: 2.0e6,
            sparse_threshold: 0.1,
            max_threads: 0,
        }
    }
}

impl ExecutionPlanner {
    pub fn new(hardware: HardwareInfo) -> Self {
        ExecutionPlanner {
            hardware,
            ..Default::default()
        }
    }
    pub fn plan(&self, w: &Workload) -> ExecutionPlan {
        let mut reasons = Vec::new();
        let dense_bytes = estimate_dense_bytes(w.rows, w.cols, w.dtype);
        let use_sparse = w.density < self.sparse_threshold;
        let estimated_bytes = if use_sparse {
            reasons.push(format!(
                "density {:.3} < {} → sparse kernels",
                w.density, self.sparse_threshold
            ));
            crate::memory::estimate_csr_bytes(
                w.rows,
                (w.rows as f64 * w.cols as f64 * w.density) as usize,
                w.dtype,
            )
        } else {
            dense_bytes
        };
        let cores = if self.max_threads > 0 {
            self.max_threads.min(self.hardware.logical_cores)
        } else {
            self.hardware.logical_cores
        };
        let threads = if w.flops < self.parallel_threshold_flops || cores <= 1 {
            reasons.push(format!(
                "{:.2e} flops below parallel threshold {:.2e} (or 1 core) → avoid threading overhead",
                w.flops, self.parallel_threshold_flops
            ));
            1
        } else if w.latency_sensitive {
            let t = cores.min(4);
            reasons.push(format!(
                "latency-sensitive request → modest parallelism ({t} threads)"
            ));
            t
        } else {
            let t = cores.min(w.rows.max(1));
            reasons.push(format!(
                "{:.2e} flops → parallel across {t} threads",
                w.flops
            ));
            t
        };
        let strategy = match w.memory_limit {
            Some(limit) if estimated_bytes > limit => {
                let per_row = (estimated_bytes / w.rows.max(1) as u128).max(1);
                let chunk_rows = ((limit / 2) / per_row).max(1) as usize;
                reasons.push(format!(
                    "estimated {} exceeds limit {} → chunked processing of {chunk_rows} rows",
                    human_bytes(estimated_bytes),
                    human_bytes(limit)
                ));
                ExecutionStrategy::Chunked {
                    chunk_rows,
                    threads,
                }
            }
            _ if threads > 1 => ExecutionStrategy::Parallel { threads },
            _ => ExecutionStrategy::Sequential,
        };
        reasons.push(format!("SIMD path: {}", self.hardware.best_simd()));
        ExecutionPlan {
            strategy,
            use_sparse_kernels: use_sparse,
            estimated_bytes,
            simd: self.hardware.best_simd(),
            reasons,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn plans_are_deterministic_and_explained() {
        let mut hw = HardwareInfo::detect();
        hw.logical_cores = 8;
        let p = ExecutionPlanner::new(hw);
        let small = p.plan(&Workload::dense(10, 5));
        assert_eq!(small.strategy, ExecutionStrategy::Sequential);
        let big = p.plan(&Workload::dense(1_000_000, 100).with_flops(1e9));
        assert_eq!(big.strategy, ExecutionStrategy::Parallel { threads: 8 });
        let limited = p.plan(
            &Workload::dense(1_000_000, 100)
                .with_flops(1e9)
                .with_memory_limit(100_000_000),
        );
        assert!(matches!(
            limited.strategy,
            ExecutionStrategy::Chunked { .. }
        ));
        assert!(!limited.reasons.is_empty());
    }
}
