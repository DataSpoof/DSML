//! Memory management: buffer pooling, budgets (memory limits for jobs) and
//! up-front memory estimation ("tell developers how much memory an operation needs").

use crate::dtype::DType;
use crate::error::{DsmlError, Result};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Estimated bytes for a dense `rows x cols` matrix of `dtype`.
pub fn estimate_dense_bytes(rows: usize, cols: usize, dtype: DType) -> u128 {
    rows as u128 * cols as u128 * dtype.size_bytes() as u128
}

/// Estimated bytes for a CSR matrix with `nnz` non-zeros.
pub fn estimate_csr_bytes(rows: usize, nnz: usize, dtype: DType) -> u128 {
    nnz as u128 * (dtype.size_bytes() as u128 + 8) + (rows as u128 + 1) * 8
}

/// Human readable byte count (binary units).
pub fn human_bytes(bytes: u128) -> String {
    const UNITS: [&str; 6] = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
    let mut v = bytes as f64;
    let mut u = 0;
    while v >= 1024.0 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{bytes} B")
    } else {
        format!("{v:.2} {}", UNITS[u])
    }
}

/// Reusable pool of `Vec<f64>` working buffers (reduces allocation overhead).
#[derive(Default)]
pub struct BufferPool {
    free: Mutex<HashMap<usize, Vec<Vec<f64>>>>,
    hits: AtomicUsize,
    misses: AtomicUsize,
}

impl BufferPool {
    pub fn new() -> Self {
        Self::default()
    }
    /// Get a zeroed buffer of exactly `len` elements.
    pub fn take(&self, len: usize) -> Vec<f64> {
        let mut free = self.free.lock().expect("pool lock");
        if let Some(mut b) = free.get_mut(&len).and_then(|v| v.pop()) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            b.iter_mut().for_each(|x| *x = 0.0);
            return b;
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        vec![0.0; len]
    }
    /// Return a buffer for reuse.
    pub fn give(&self, buf: Vec<f64>) {
        let mut free = self.free.lock().expect("pool lock");
        free.entry(buf.len()).or_default().push(buf);
    }
    /// (hits, misses).
    pub fn stats(&self) -> (usize, usize) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }
}

/// A shared memory budget. Reservations fail instead of exhausting the machine,
/// which protects co-located jobs/tenants (resource-isolation security pillar).
#[derive(Clone, Debug)]
pub struct MemoryBudget {
    limit: u128,
    used: Arc<Mutex<u128>>,
    peak: Arc<Mutex<u128>>,
}

/// RAII reservation; releases its bytes when dropped.
#[derive(Debug)]
pub struct Reservation {
    bytes: u128,
    used: Arc<Mutex<u128>>,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if let Ok(mut u) = self.used.lock() {
            *u = u.saturating_sub(self.bytes);
        }
    }
}

impl MemoryBudget {
    pub fn new(limit_bytes: u128) -> Self {
        MemoryBudget {
            limit: limit_bytes,
            used: Arc::new(Mutex::new(0)),
            peak: Arc::new(Mutex::new(0)),
        }
    }
    pub fn unlimited() -> Self {
        Self::new(u128::MAX)
    }
    /// Reserve `bytes` or fail with a descriptive resource-limit error.
    pub fn reserve(&self, bytes: u128, what: &str) -> Result<Reservation> {
        let mut u = self.used.lock().expect("budget lock");
        if u.saturating_add(bytes) > self.limit {
            return Err(DsmlError::resource(format!(
                "{what} needs {} but only {} of the {} memory budget is free; use batch/streaming \
                 processing or raise the limit",
                human_bytes(bytes),
                human_bytes(self.limit - *u),
                human_bytes(self.limit)
            )));
        }
        *u += bytes;
        let mut p = self.peak.lock().expect("budget lock");
        *p = (*p).max(*u);
        Ok(Reservation {
            bytes,
            used: Arc::clone(&self.used),
        })
    }
    pub fn used(&self) -> u128 {
        *self.used.lock().expect("budget lock")
    }
    pub fn peak(&self) -> u128 {
        *self.peak.lock().expect("budget lock")
    }
    pub fn limit(&self) -> u128 {
        self.limit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn estimates_and_budget() {
        // The spec example: 10M rows x 100 Float64 features ≈ 8 GB.
        let b = estimate_dense_bytes(10_000_000, 100, DType::F64);
        assert_eq!(b, 8_000_000_000);
        assert!(human_bytes(b).contains("GiB"));
        let budget = MemoryBudget::new(1000);
        let r = budget.reserve(800, "x").unwrap();
        assert!(budget.reserve(300, "y").is_err());
        drop(r);
        assert!(budget.reserve(300, "y").is_ok());
        assert_eq!(budget.peak(), 800);
        let pool = BufferPool::new();
        let v = pool.take(16);
        pool.give(v);
        let _ = pool.take(16);
        assert_eq!(pool.stats(), (1, 1));
    }
}
