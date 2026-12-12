//! Deterministic data parallelism on top of `std::thread::scope`.
//!
//! Results are always returned in input order, so parallel execution never changes
//! numerical results relative to sequential execution (reproducibility pillar).

use std::sync::atomic::{AtomicUsize, Ordering};

static THREAD_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Number of worker threads DSML uses by default.
pub fn default_threads() -> usize {
    let o = THREAD_OVERRIDE.load(Ordering::Relaxed);
    if o > 0 {
        return o;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// Globally cap DSML's thread count (0 = automatic).
pub fn set_num_threads(n: usize) {
    THREAD_OVERRIDE.store(n, Ordering::Relaxed);
}

/// Resolve an sklearn-style `n_jobs` (-1 = all cores, 0/1 = sequential).
pub fn resolve_n_jobs(n_jobs: i64) -> usize {
    if n_jobs < 0 {
        default_threads()
    } else {
        (n_jobs as usize).max(1)
    }
}

/// Parallel map preserving order. Falls back to sequential for 1 thread or tiny inputs.
pub fn par_map<T, R, F>(items: &[T], threads: usize, f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    let threads = threads.max(1).min(items.len().max(1));
    if threads <= 1 || items.len() < 2 {
        return items.iter().map(&f).collect();
    }
    let chunk = items.len().div_ceil(threads);
    let f = &f;
    std::thread::scope(|s| {
        let handles: Vec<_> = items
            .chunks(chunk)
            .map(|c| s.spawn(move || c.iter().map(f).collect::<Vec<R>>()))
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("DSML worker thread panicked"))
            .collect()
    })
}

/// Parallel map over `0..n`.
pub fn par_range<R, F>(n: usize, threads: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    let idx: Vec<usize> = (0..n).collect();
    par_map(&idx, threads, |i| f(*i))
}

/// Process a buffer in fixed-size mutable chunks in parallel (`f(chunk_index, chunk)`).
pub fn par_chunks_mut<F>(data: &mut [f64], chunk_len: usize, f: F)
where
    F: Fn(usize, &mut [f64]) + Sync,
{
    let chunk_len = chunk_len.max(1);
    let n_chunks = data.len().div_ceil(chunk_len);
    let threads = default_threads().min(n_chunks.max(1));
    if threads <= 1 {
        for (i, c) in data.chunks_mut(chunk_len).enumerate() {
            f(i, c);
        }
        return;
    }
    let per_thread = n_chunks.div_ceil(threads);
    let f = &f;
    std::thread::scope(|s| {
        for (t, block) in data.chunks_mut(per_thread * chunk_len).enumerate() {
            s.spawn(move || {
                for (j, c) in block.chunks_mut(chunk_len).enumerate() {
                    f(t * per_thread + j, c);
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn order_is_preserved() {
        let v: Vec<u64> = (0..1000).collect();
        let out = par_map(&v, 8, |x| x * 2);
        assert_eq!(out, v.iter().map(|x| x * 2).collect::<Vec<_>>());
        let mut d = vec![0.0; 100];
        par_chunks_mut(&mut d, 10, |i, c| c.iter_mut().for_each(|x| *x = i as f64));
        assert_eq!(d[95], 9.0);
    }
}
