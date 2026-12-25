//! Parameter server with asynchronous workers and bounded staleness (stale-synchronous parallel).

use std::sync::{Arc, Condvar, Mutex};

struct State {
    params: Vec<f64>,
    version: u64,
    worker_clock: Vec<u64>,
}

/// Shared parameter store. Workers `pull` parameters, compute an update, then `push` it.
/// A worker may run at most `staleness` clocks ahead of the slowest worker.
#[derive(Clone)]
pub struct ParameterServer {
    inner: Arc<(Mutex<State>, Condvar)>,
    pub lr: f64,
    pub staleness: u64,
}

impl ParameterServer {
    pub fn new(init: Vec<f64>, workers: usize, lr: f64, staleness: u64) -> Self {
        ParameterServer {
            inner: Arc::new((
                Mutex::new(State {
                    params: init,
                    version: 0,
                    worker_clock: vec![0; workers],
                }),
                Condvar::new(),
            )),
            lr,
            staleness,
        }
    }
    /// Blocks while this worker is more than `staleness` clocks ahead of the slowest one.
    pub fn pull(&self, worker: usize) -> (Vec<f64>, u64) {
        let (lock, cv) = &*self.inner;
        let mut st = lock.lock().expect("ps lock");
        while st.worker_clock[worker]
            > st.worker_clock.iter().copied().min().unwrap_or(0) + self.staleness
        {
            st = cv.wait(st).expect("ps lock");
        }
        (st.params.clone(), st.version)
    }
    /// Apply a gradient: params -= lr · grad; advances the worker's clock.
    pub fn push(&self, worker: usize, grad: &[f64]) {
        let (lock, cv) = &*self.inner;
        let mut st = lock.lock().expect("ps lock");
        for (p, g) in st.params.iter_mut().zip(grad) {
            *p -= self.lr * g;
        }
        st.version += 1;
        st.worker_clock[worker] += 1;
        cv.notify_all();
    }
    /// Mark a worker finished so it no longer holds back others.
    pub fn finish(&self, worker: usize) {
        let (lock, cv) = &*self.inner;
        let mut st = lock.lock().expect("ps lock");
        st.worker_clock[worker] = u64::MAX / 2;
        cv.notify_all();
    }
    pub fn params(&self) -> Vec<f64> {
        self.inner.0.lock().expect("ps lock").params.clone()
    }
    pub fn version(&self) -> u64 {
        self.inner.0.lock().expect("ps lock").version
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    #[test]
    fn async_workers_minimise_quadratic() {
        // minimise Σ_k (w − t_k)² split across 4 workers (worker k holds t_k = k + 1), so
        // the optimum is the mean, 2.5. Each worker pulls w toward its own target, so
        // the final value depends on which pushes come last: with bounded staleness
        // the slowest worker may take its last few steps alone. With a constant step
        // those steps move w up to ~0.4 from the optimum (a quarter of runs missed
        // ±0.2); a decaying step size 1/(1 + i/20), as SGD convergence requires,
        // makes them small (worst of 500 runs: 0.03).
        let ps = ParameterServer::new(vec![0.0], 4, 0.05, 2);
        let handles: Vec<_> = (0..4)
            .map(|k| {
                let ps = ps.clone();
                thread::spawn(move || {
                    for i in 0..200 {
                        let (w, _) = ps.pull(k);
                        let step = 1.0 / (1.0 + i as f64 / 20.0);
                        ps.push(k, &[step * 2.0 * (w[0] - k as f64 - 1.0)]);
                    }
                    ps.finish(k);
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert!((ps.params()[0] - 2.5).abs() < 0.1, "{:?}", ps.params());
        assert_eq!(ps.version(), 800);
    }
}
