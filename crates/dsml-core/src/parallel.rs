//! Deterministic data parallelism on top of `std::thread::scope`.
//!
//! Results are always returned in input order, so parallel execution never changes
//! numerical results relative to sequential execution (reproducibility pillar).

use std::sync::atomic::{AtomicUsize, Ordering};

static THREAD_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static IN_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// True on a thread started by one of this module's helpers. Kernels that parallelise
/// internally (such as `sgemm`) check it and run serially there, so nested parallel calls
/// do not start threads × threads OS threads.
pub fn in_worker() -> bool {
    IN_WORKER.with(|c| c.get())
}

/// Mark the current thread as a DSML worker (see [`in_worker`]). For code that spawns its
/// own scoped threads instead of using the helpers here.
pub fn mark_worker() {
    IN_WORKER.with(|c| c.set(true));
}

/// Number of worker threads DSML uses by default.
pub fn default_threads() -> usize {
    let o = THREAD_OVERRIDE.load(Ordering::Relaxed);
    if o > 0 {
        return o;
    }
    // asked for once: on Linux the answer means reading several files
    static CORES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CORES.get_or_init(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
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

type Job = Box<dyn FnOnce() + Send + 'static>;

/// Worker threads that live for the whole process, for short parallel steps that run many
/// times (one matrix product per layer per training step, say). Starting a scoped set of
/// threads costs from tens of microseconds to about a millisecond on a loaded machine; these
/// workers are started once and wait for jobs.
///
/// Jobs own their data (`'static`), so callers share inputs through `Arc` and get results
/// back by value, all in safe Rust.
struct StaticPool {
    queue: std::sync::Mutex<std::collections::VecDeque<Job>>,
    /// Length of `queue`, readable without the lock.
    queued: std::sync::atomic::AtomicUsize,
    ready: std::sync::Condvar,
}

/// How long an idle worker, or a caller waiting for its last results, keeps looking for work
/// before it goes to sleep. Waking a sleeping thread takes the system longer than many of the
/// matrix products of one training step.
const POOL_SPIN: std::time::Duration = std::time::Duration::from_micros(60);

/// Call `ready` until it returns a value or [`POOL_SPIN`] has passed.
fn spin_for<T>(mut ready: impl FnMut() -> Option<T>) -> Option<T> {
    let start = std::time::Instant::now();
    loop {
        for _ in 0..16 {
            if let Some(v) = ready() {
                return Some(v);
            }
            std::hint::spin_loop();
        }
        if start.elapsed() > POOL_SPIN {
            return None;
        }
    }
}

impl StaticPool {
    fn lock(&self) -> std::sync::MutexGuard<'_, std::collections::VecDeque<Job>> {
        // a poisoned lock is harmless: no job runs while it is held
        self.queue.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn count(&self, q: &std::collections::VecDeque<Job>) {
        self.queued
            .store(q.len(), std::sync::atomic::Ordering::Release);
    }
    fn push(&self, jobs: impl Iterator<Item = Job>) {
        let mut q = self.lock();
        q.extend(jobs);
        self.count(&q);
        drop(q);
        self.ready.notify_all();
    }
    fn try_pop(&self) -> Option<Job> {
        if self.queued.load(std::sync::atomic::Ordering::Acquire) == 0 {
            return None;
        }
        let mut q = self.lock();
        let job = q.pop_front();
        self.count(&q);
        job
    }
    fn work(&self) {
        mark_worker();
        loop {
            if let Some(job) = spin_for(|| self.try_pop()) {
                job();
                continue;
            }
            let mut q = self.lock();
            while q.is_empty() {
                q = self.ready.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        }
    }
}

fn static_pool() -> &'static StaticPool {
    static POOL: std::sync::OnceLock<StaticPool> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let pool = POOL.get_or_init(|| StaticPool {
        queue: Default::default(),
        queued: Default::default(),
        ready: std::sync::Condvar::new(),
    });
    // the calling thread works too, so one thread fewer; if the system refuses to start
    // threads, the callers do all the work themselves
    STARTED.call_once(|| {
        for i in 1..default_threads() {
            let spawned = std::thread::Builder::new()
                .name(format!("dsml-pool-{i}"))
                .spawn(static_pool_worker);
            if spawned.is_err() {
                break;
            }
        }
    });
    pool
}

fn static_pool_worker() {
    static_pool().work()
}

/// Run `f` on every item on the process-wide worker pool and return the results in input
/// order (so the output never depends on scheduling). Runs sequentially when called from a
/// DSML worker thread, when there is one item, or when only one thread is configured; a
/// panic in `f` is re-raised in the caller.
pub fn pool_map<T, R, F>(items: Vec<T>, f: F) -> Vec<R>
where
    T: Send + 'static,
    R: Send + 'static,
    F: Fn(T) -> R + Send + Sync + 'static,
{
    if items.len() < 2 || in_worker() || default_threads() <= 1 {
        return items.into_iter().map(f).collect();
    }
    let pool = static_pool();
    let n = items.len();
    let f = std::sync::Arc::new(f);
    let (rtx, rrx) = std::sync::mpsc::channel();
    pool.push(items.into_iter().enumerate().map(|(i, item)| {
        let (f, rtx) = (std::sync::Arc::clone(&f), rtx.clone());
        let job: Job = Box::new(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(item)));
            // released before the result is sent, so the caller can reuse what `f` shares
            drop(f);
            let _ = rtx.send((i, r));
        });
        job
    }));
    drop(rtx);
    // help until the queue is empty, then wait for the jobs still running
    IN_WORKER.with(|w| w.set(true));
    while let Some(job) = pool.try_pop() {
        job();
    }
    IN_WORKER.with(|w| w.set(false));
    let mut out: Vec<Option<R>> = (0..n).map(|_| None).collect();
    for _ in 0..n {
        let (i, r) = spin_for(|| rrx.try_recv().ok())
            .unwrap_or_else(|| rrx.recv().expect("DSML pool worker vanished"));
        match r {
            Ok(v) => out[i] = Some(v),
            Err(p) => std::panic::resume_unwind(p),
        }
    }
    out.into_iter()
        .map(|v| v.expect("every job reports"))
        .collect()
}

/// Parallel map preserving order. Falls back to sequential for 1 thread or tiny inputs.
///
/// Work is handed out dynamically: threads claim small chunks from a shared atomic
/// counter, so uneven items (trees of different depth, say) do not leave threads idle
/// behind one slow static chunk. Results are reassembled in input order, so the
/// output is identical to a sequential map.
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
    // ~8 chunks per thread balances load without much counter traffic
    let chunk = items.len().div_ceil(threads * 8).max(1);
    let n_chunks = items.len().div_ceil(chunk);
    let next = AtomicUsize::new(0);
    let (f, next) = (&f, &next);
    let mut parts: Vec<(usize, Vec<R>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(move || {
                    mark_worker();
                    let mut mine = Vec::new();
                    loop {
                        let c = next.fetch_add(1, Ordering::Relaxed);
                        if c >= n_chunks {
                            return mine;
                        }
                        let lo = c * chunk;
                        let hi = (lo + chunk).min(items.len());
                        mine.push((c, items[lo..hi].iter().map(f).collect::<Vec<R>>()));
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("DSML worker thread panicked"))
            .collect()
    });
    parts.sort_unstable_by_key(|(c, _)| *c);
    parts.into_iter().flat_map(|(_, v)| v).collect()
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
pub fn par_chunks_mut<T, F>(data: &mut [T], chunk_len: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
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
                mark_worker();
                for (j, c) in block.chunks_mut(chunk_len).enumerate() {
                    f(t * per_thread + j, c);
                }
            });
        }
    });
}

/// Like [`par_chunks_mut`], but idle threads take the next chunk, for chunks that need different
/// amounts of work. Which thread runs a chunk never changes the result.
pub fn par_chunks_mut_dynamic<T, F>(data: &mut [T], chunk_len: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    let chunk_len = chunk_len.max(1);
    let threads = default_threads().min(data.len().div_ceil(chunk_len));
    if threads <= 1 || in_worker() {
        for (i, c) in data.chunks_mut(chunk_len).enumerate() {
            f(i, c);
        }
        return;
    }
    let queue = std::sync::Mutex::new(data.chunks_mut(chunk_len).enumerate());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                mark_worker();
                loop {
                    // bound to a name first, so that the lock is free while `f` runs
                    let next = queue.lock().expect("no panic holds this lock").next();
                    match next {
                        Some((i, c)) => f(i, c),
                        None => return,
                    }
                }
            });
        }
    });
}

/// A set of worker threads that live for one [`scoped_pool`] call.
///
/// Spawning OS threads is expensive (tens of microseconds each, more on Windows), so
/// algorithms that run many short parallel steps — one histogram per tree node, say —
/// should not pay it per step. A `Pool` spawns its workers once; every
/// [`Pool::run`] then only costs a channel round-trip per task.
///
/// The pool is entirely safe Rust: the worker function is fixed when the pool is
/// created and tasks are plain data, so nothing borrowed outlives the scope. State
/// that changes between steps is shared through locks the caller owns (typically a
/// `RwLock` that the workers only read while tasks are in flight).
pub struct Pool<'w, T, R> {
    work: &'w (dyn Fn(T) -> R + Sync),
    shared: Option<&'w PoolQueue<T, R>>,
    threads: usize,
}

/// Task queue and result list shared by a pool's threads.
struct PoolQueue<T, R> {
    state: std::sync::Mutex<QueueState<T, R>>,
    /// Signalled when tasks arrive or the pool closes.
    work_ready: std::sync::Condvar,
    /// Signalled when a task finishes.
    task_done: std::sync::Condvar,
    /// Tasks queued but not yet taken, readable without the lock (for spinning).
    pending: std::sync::atomic::AtomicUsize,
    /// Results not yet collected by the caller, readable without the lock.
    finished: std::sync::atomic::AtomicUsize,
    /// Workers blocked in `work_ready.wait`; only these need an OS wake-up.
    sleepers: std::sync::atomic::AtomicUsize,
    /// Whether the caller is blocked in `task_done.wait`.
    caller_waiting: std::sync::atomic::AtomicBool,
}

/// Spin iterations before a thread blocks (roughly 0.1–0.3 ms, yielding the core
/// every 256 iterations). This covers the gap between consecutive `run` calls in a
/// tight loop without an OS wake-up, which under load can take far longer.
const SPIN: usize = 1 << 12;

/// Spin until `ready()` or the budget runs out; returns whether it became ready.
fn spin_until(ready: impl Fn() -> bool) -> bool {
    for i in 0..SPIN {
        if ready() {
            return true;
        }
        if i % 256 == 255 {
            std::thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
    ready()
}

struct QueueState<T, R> {
    tasks: std::collections::VecDeque<(usize, T)>,
    results: Vec<(usize, std::thread::Result<R>)>,
    closed: bool,
}

fn lock<S>(m: &std::sync::Mutex<S>) -> std::sync::MutexGuard<'_, S> {
    // Task panics are caught before they can poison the lock; recover regardless.
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl<T: Send, R: Send> Pool<'_, T, R> {
    /// Number of threads executing tasks, the calling thread included.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Run `tasks` and return their results in task order. The calling thread works
    /// through the queue alongside the workers; a single task runs on it directly. A
    /// panic in a task is re-raised here.
    pub fn run(&self, tasks: Vec<T>) -> Vec<R> {
        let q = match self.shared {
            Some(q) if tasks.len() > 1 => q,
            _ => return tasks.into_iter().map(self.work).collect(),
        };
        use std::sync::atomic::Ordering::SeqCst;
        let n = tasks.len();
        {
            let mut st = lock(&q.state);
            st.tasks.extend(tasks.into_iter().enumerate());
            q.pending.fetch_add(n, SeqCst);
        }
        // spinning workers pick the tasks up by themselves; wake only sleeping ones,
        // and no more than there are tasks beyond the caller's own
        let wake = (n - 1).min(q.sleepers.load(SeqCst));
        for _ in 0..wake {
            q.work_ready.notify_one();
        }
        let mut out: Vec<Option<R>> = (0..n).map(|_| None).collect();
        let mut panic = None;
        let mut received = 0;
        let mut st = lock(&q.state);
        loop {
            for (i, r) in st.results.drain(..) {
                q.finished.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                received += 1;
                match r {
                    Ok(v) => out[i] = Some(v),
                    Err(e) => panic = Some(e),
                }
            }
            if received == n {
                break;
            }
            if let Some((i, t)) = st.tasks.pop_front() {
                q.pending.fetch_sub(1, SeqCst);
                drop(st);
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (self.work)(t)));
                st = lock(&q.state);
                st.results.push((i, r));
                q.finished.fetch_add(1, SeqCst);
            } else {
                // the remaining tasks are running on workers: spin, then block
                drop(st);
                spin_until(|| q.finished.load(SeqCst) > 0);
                st = lock(&q.state);
                if st.results.is_empty() {
                    q.caller_waiting.store(true, SeqCst);
                    st = q.task_done.wait(st).unwrap_or_else(|e| e.into_inner());
                    q.caller_waiting.store(false, SeqCst);
                }
            }
        }
        drop(st);
        if let Some(e) = panic {
            std::panic::resume_unwind(e);
        }
        out.into_iter()
            .map(|v| v.expect("every task answered"))
            .collect()
    }
}

/// Closes the queue when the pool's scope ends (normally or by unwinding), so the
/// workers exit before the scope joins them.
struct CloseOnDrop<'a, T, R>(&'a PoolQueue<T, R>);

impl<T, R> Drop for CloseOnDrop<'_, T, R> {
    fn drop(&mut self) {
        lock(&self.0.state).closed = true;
        self.0.work_ready.notify_all();
    }
}

/// Run `body` with a [`Pool`] of `threads` threads executing `work`: the calling
/// thread plus `threads - 1` persistent workers. With `threads <= 1` no threads are
/// spawned and tasks run inline.
///
/// ```
/// use dsml_core::parallel::scoped_pool;
/// let data: Vec<u64> = (0..1000).collect();
/// let sums = scoped_pool(4, |(a, b): (usize, usize)| data[a..b].iter().sum::<u64>(), |pool| {
///     let first = pool.run(vec![(0, 500), (500, 1000)]);
///     let second = pool.run(vec![(0, 10)]);
///     (first, second)
/// });
/// assert_eq!(sums.0.iter().sum::<u64>(), 499_500);
/// assert_eq!(sums.1, vec![45]);
/// ```
pub fn scoped_pool<T, R, W, F, O>(threads: usize, work: W, body: F) -> O
where
    T: Send,
    R: Send,
    W: Fn(T) -> R + Sync,
    F: FnOnce(&Pool<'_, T, R>) -> O,
{
    let threads = threads.max(1);
    if threads == 1 {
        return body(&Pool {
            work: &work,
            shared: None,
            threads: 1,
        });
    }
    let work = &work;
    let queue = PoolQueue {
        state: std::sync::Mutex::new(QueueState {
            tasks: std::collections::VecDeque::new(),
            results: Vec::new(),
            closed: false,
        }),
        work_ready: std::sync::Condvar::new(),
        task_done: std::sync::Condvar::new(),
        pending: std::sync::atomic::AtomicUsize::new(0),
        finished: std::sync::atomic::AtomicUsize::new(0),
        sleepers: std::sync::atomic::AtomicUsize::new(0),
        caller_waiting: std::sync::atomic::AtomicBool::new(false),
    };
    let q = &queue;
    std::thread::scope(move |s| {
        let _close = CloseOnDrop(q);
        for _ in 1..threads {
            s.spawn(move || {
                mark_worker();
                use std::sync::atomic::Ordering::SeqCst;
                let mut st = lock(&q.state);
                loop {
                    if let Some((i, t)) = st.tasks.pop_front() {
                        q.pending.fetch_sub(1, SeqCst);
                        drop(st);
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(t)));
                        st = lock(&q.state);
                        st.results.push((i, r));
                        q.finished.fetch_add(1, SeqCst);
                        if q.caller_waiting.load(SeqCst) {
                            q.task_done.notify_one();
                        }
                    } else if st.closed {
                        return;
                    } else {
                        // spin briefly for the next `run`, then block
                        drop(st);
                        spin_until(|| q.pending.load(SeqCst) > 0);
                        st = lock(&q.state);
                        if st.tasks.is_empty() && !st.closed {
                            q.sleepers.fetch_add(1, SeqCst);
                            st = q.work_ready.wait(st).unwrap_or_else(|e| e.into_inner());
                            q.sleepers.fetch_sub(1, SeqCst);
                        }
                    }
                }
            });
        }
        body(&Pool {
            work,
            shared: Some(q),
            threads,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pool_map_keeps_order_runs_nested_and_reraises_panics() {
        let out = pool_map((0..100u64).collect(), |i| i * i);
        assert_eq!(out, (0..100u64).map(|i| i * i).collect::<Vec<_>>());
        // a nested call from a pool worker runs inline instead of waiting on the busy pool
        let nested = pool_map(vec![3usize, 4, 5], |n| {
            pool_map((0..n).collect(), |j| j + 1).iter().sum::<usize>()
        });
        assert_eq!(nested, vec![6, 10, 15]);
        let r = std::panic::catch_unwind(|| {
            pool_map(vec![1, 2, 3], |x| if x == 2 { panic!("boom") } else { x })
        });
        assert!(r.is_err());
        // the pool still works after a job panicked
        assert_eq!(pool_map(vec![1, 2], |x| x + 1), vec![2, 3]);
    }
    #[test]
    fn order_is_preserved() {
        let v: Vec<u64> = (0..1000).collect();
        let out = par_map(&v, 8, |x| x * 2);
        assert_eq!(out, v.iter().map(|x| x * 2).collect::<Vec<_>>());
        let mut d = vec![0.0; 100];
        par_chunks_mut(&mut d, 10, |i, c| c.iter_mut().for_each(|x| *x = i as f64));
        assert_eq!(d[95], 9.0);
    }
    #[test]
    fn pool_runs_in_order_and_reraises_panics() {
        let data: Vec<u64> = (0..10_000).collect();
        for threads in [1, 4] {
            let out = scoped_pool(
                threads,
                |i: usize| data[i * 100..(i + 1) * 100].iter().sum::<u64>(),
                |p| {
                    let a = p.run((0..100).collect());
                    let b = p.run((0..100).rev().collect());
                    (a, b)
                },
            );
            assert_eq!(out.0.iter().sum::<u64>(), data.iter().sum::<u64>());
            assert_eq!(out.0[3], out.1[96]);
        }
        let r = std::panic::catch_unwind(|| {
            scoped_pool(
                3,
                |i: usize| {
                    assert!(i != 5, "boom");
                    i
                },
                |p| p.run((0..10).collect()),
            )
        });
        assert!(r.is_err());
    }
}
