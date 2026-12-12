//! Elastic, fault-tolerant synchronous data-parallel training over authenticated TCP.
//!
//! A coordinator holds the parameters; workers connect (and may leave or join) at any time.
//! Each step the coordinator splits the data into one shard per live worker, sends every worker
//! the parameters and its shard index, and averages the returned gradients weighted by the number
//! of samples behind each. Then it applies the update.
//!
//! * **Elastic membership.** New workers are admitted between steps. The shard count follows
//!   the live membership, so the full dataset is covered every step whatever the world size.
//! * **Fault tolerance.** A worker that disconnects, times out or sends a malformed reply is
//!   dropped, and its shard is reassigned to a surviving worker in the same step, so no data is
//!   skipped. If every worker is gone, the coordinator waits (up to `join_timeout`) for new ones.
//! * **Checkpoint/restart.** With `checkpoint` set, the step counter and parameters are written
//!   atomically (temporary file, then rename) every `checkpoint_every` steps and at the end.
//!   A restarted coordinator resumes from the checkpoint, and workers simply reconnect.
//! * **Security.** Connections use the same handshake and encrypted framing as [`crate::net`]:
//!   mutual authentication with a shared key, X25519 forward secrecy and ChaCha20-Poly1305
//!   frames. A client with the wrong key is rejected without disturbing training.
//!
//! Workers compute gradients in parallel; the coordinator is a single process (it is not
//! replicated). The update rule is supplied by the caller (for example SGD or Adam).

use crate::net::{accept_handshake, client_handshake, AuthStream};
use dsml_core::{DsmlError, Result};
use std::collections::BTreeMap;
use std::net::{SocketAddr, TcpListener};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const COORDINATOR: u32 = 0;
/// The handshake binds a world size; the elastic protocol uses this fixed marker instead.
const ELASTIC_WORLD: u32 = u32::MAX;

const MSG_STEP: u8 = 1;
const MSG_GRAD: u8 = 2;
const MSG_DONE: u8 = 3;

/// Coordinator settings.
#[derive(Clone, Debug)]
pub struct ElasticConfig {
    /// Shared secret (at least 16 bytes).
    pub key: Vec<u8>,
    /// Total optimisation steps (a resumed run continues up to this count).
    pub steps: u64,
    /// Workers required before a step starts.
    pub min_workers: usize,
    /// Per-message socket timeout; a worker slower than this is dropped.
    pub step_timeout: Duration,
    /// How long to wait for enough workers before giving up.
    pub join_timeout: Duration,
    /// Checkpoint file (parameters and step counter).
    pub checkpoint: Option<PathBuf>,
    pub checkpoint_every: u64,
    /// Largest accepted message in bytes.
    pub max_message: usize,
}

impl ElasticConfig {
    pub fn new(key: Vec<u8>, steps: u64) -> Self {
        ElasticConfig {
            key,
            steps,
            min_workers: 1,
            step_timeout: Duration::from_secs(30),
            join_timeout: Duration::from_secs(60),
            checkpoint: None,
            checkpoint_every: 10,
            max_message: 1 << 28,
        }
    }
}

/// What happened during a run.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ElasticReport {
    /// Step the run started from (non-zero after a resume).
    pub resumed_from: u64,
    pub steps_run: u64,
    /// Workers admitted, dropped after a failure, and rejected at the handshake.
    pub joined: usize,
    pub dropped: usize,
    pub rejected: usize,
    /// Shards recomputed on another worker after a failure.
    pub reassigned: usize,
    /// Live-worker count at each step.
    pub world_sizes: Vec<usize>,
}

fn f64s_to_bytes(v: &[f64], out: &mut Vec<u8>) {
    out.extend((v.len() as u64).to_le_bytes());
    for x in v {
        out.extend(x.to_le_bytes());
    }
}

fn read_u64(b: &[u8], p: &mut usize) -> Result<u64> {
    let x = b
        .get(*p..*p + 8)
        .ok_or_else(|| DsmlError::serialization("truncated elastic message"))?;
    *p += 8;
    Ok(u64::from_le_bytes(x.try_into().expect("8")))
}

fn read_f64s(b: &[u8], p: &mut usize, max: usize) -> Result<Vec<f64>> {
    let n = read_u64(b, p)? as usize;
    if n > max {
        return Err(DsmlError::serialization("elastic message vector too long"));
    }
    (0..n).map(|_| read_u64(b, p).map(f64::from_bits)).collect()
}

/// Write `step` and `params` atomically.
fn save_checkpoint(path: &PathBuf, step: u64, params: &[f64]) -> Result<()> {
    let mut b = b"DSMLELC1".to_vec();
    b.extend(step.to_le_bytes());
    f64s_to_bytes(params, &mut b);
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, &b)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn load_checkpoint(path: &PathBuf, dim: usize) -> Result<Option<(u64, Vec<f64>)>> {
    let b = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    if b.get(..8) != Some(b"DSMLELC1".as_slice()) {
        return Err(DsmlError::serialization("not an elastic checkpoint"));
    }
    let mut p = 8;
    let step = read_u64(&b, &mut p)?;
    let params = read_f64s(&b, &mut p, dim)?;
    if params.len() != dim {
        return Err(DsmlError::invalid(format!(
            "checkpoint has {} parameters, the model has {dim}",
            params.len()
        )));
    }
    Ok(Some((step, params)))
}

/// The coordinator: owns the parameters and drives the steps.
pub struct ElasticCoordinator {
    listener: TcpListener,
    cfg: ElasticConfig,
    workers: BTreeMap<u32, AuthStream>,
}

impl ElasticCoordinator {
    pub fn new(listener: TcpListener, cfg: ElasticConfig) -> Result<Self> {
        if cfg.key.len() < 16 {
            return Err(DsmlError::security("elastic key must be at least 16 bytes"));
        }
        listener
            .set_nonblocking(true)
            .map_err(|e| DsmlError::Io(e.to_string()))?;
        Ok(ElasticCoordinator {
            listener,
            cfg,
            workers: BTreeMap::new(),
        })
    }

    pub fn local_addr(&self) -> Result<SocketAddr> {
        self.listener
            .local_addr()
            .map_err(|e| DsmlError::Io(e.to_string()))
    }

    /// Admit every pending connection that authenticates.
    fn admit(&mut self, report: &mut ElasticReport) {
        while let Ok((s, _)) = self.listener.accept() {
            match accept_handshake(
                s,
                COORDINATOR,
                None,
                ELASTIC_WORLD,
                &self.cfg.key,
                self.cfg.step_timeout,
                self.cfg.max_message,
            ) {
                Ok((stream, id)) if id != COORDINATOR => {
                    // a reconnecting worker replaces its old connection
                    self.workers.insert(id, stream);
                    report.joined += 1;
                }
                _ => report.rejected += 1,
            }
        }
    }

    fn wait_for_workers(&mut self, report: &mut ElasticReport) -> Result<()> {
        let deadline = Instant::now() + self.cfg.join_timeout;
        loop {
            self.admit(report);
            if self.workers.len() >= self.cfg.min_workers.max(1) {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(DsmlError::resource(format!(
                    "elastic training: only {} of {} required workers joined",
                    self.workers.len(),
                    self.cfg.min_workers.max(1)
                )));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Run until `cfg.steps`. `update(params, mean_gradient, step)` applies the optimiser.
    pub fn run(
        &mut self,
        mut params: Vec<f64>,
        mut update: impl FnMut(&mut [f64], &[f64], u64),
    ) -> Result<(Vec<f64>, ElasticReport)> {
        let dim = params.len();
        let mut report = ElasticReport::default();
        let mut step = 0u64;
        if let Some(path) = &self.cfg.checkpoint {
            if let Some((s, p)) = load_checkpoint(path, dim)? {
                step = s;
                params = p;
                report.resumed_from = s;
            }
        }
        while step < self.cfg.steps {
            self.wait_for_workers(&mut report)?;
            let n_shards = self.workers.len();
            report.world_sizes.push(n_shards);
            let mut grad = vec![0f64; dim];
            let mut weight = 0f64;
            let mut pending: Vec<u64> = (0..n_shards as u64).collect();
            let mut attempt = 0;
            while !pending.is_empty() {
                if attempt > 0 {
                    report.reassigned += pending.len();
                    self.wait_for_workers(&mut report)?;
                }
                attempt += 1;
                // assign pending shards round-robin to live workers
                let ids: Vec<u32> = self.workers.keys().copied().collect();
                let mut assigned: Vec<(u32, u64)> = vec![];
                for (i, &shard) in pending.iter().enumerate() {
                    assigned.push((ids[i % ids.len()], shard));
                }
                let mut failed_workers = vec![];
                for &(id, shard) in &assigned {
                    let mut msg = vec![MSG_STEP];
                    msg.extend(step.to_le_bytes());
                    msg.extend(shard.to_le_bytes());
                    msg.extend((n_shards as u64).to_le_bytes());
                    f64s_to_bytes(&params, &mut msg);
                    let ok = self
                        .workers
                        .get_mut(&id)
                        .map(|w| w.send(&msg).is_ok())
                        .unwrap_or(false);
                    if !ok {
                        failed_workers.push(id);
                    }
                }
                let mut still = vec![];
                for &(id, shard) in &assigned {
                    if failed_workers.contains(&id) {
                        still.push(shard);
                        continue;
                    }
                    let reply = self.workers.get_mut(&id).map(|w| w.recv());
                    let parsed = match reply {
                        Some(Ok(b)) => parse_grad(&b, step, shard, dim),
                        _ => Err(DsmlError::Io("worker lost".into())),
                    };
                    match parsed {
                        Ok((g, w)) => {
                            for (a, b) in grad.iter_mut().zip(&g) {
                                *a += w * b;
                            }
                            weight += w;
                        }
                        Err(_) => {
                            failed_workers.push(id);
                            still.push(shard);
                        }
                    }
                }
                failed_workers.sort_unstable();
                failed_workers.dedup();
                for id in failed_workers {
                    self.workers.remove(&id);
                    report.dropped += 1;
                }
                pending = still;
            }
            if weight > 0.0 {
                grad.iter_mut().for_each(|g| *g /= weight);
            }
            update(&mut params, &grad, step);
            step += 1;
            report.steps_run += 1;
            if let Some(path) = &self.cfg.checkpoint {
                if step % self.cfg.checkpoint_every.max(1) == 0 || step == self.cfg.steps {
                    save_checkpoint(path, step, &params)?;
                }
            }
            // admit workers that arrived during the step
            self.admit(&mut report);
        }
        for w in self.workers.values_mut() {
            let _ = w.send(&[MSG_DONE]);
        }
        Ok((params, report))
    }
}

fn parse_grad(b: &[u8], step: u64, shard: u64, dim: usize) -> Result<(Vec<f64>, f64)> {
    if b.first() != Some(&MSG_GRAD) {
        return Err(DsmlError::serialization("expected a gradient message"));
    }
    let mut p = 1;
    let s = read_u64(b, &mut p)?;
    let sh = read_u64(b, &mut p)?;
    let w = f64::from_bits(read_u64(b, &mut p)?);
    let g = read_f64s(b, &mut p, dim)?;
    if s != step || sh != shard || g.len() != dim || !w.is_finite() || w < 0.0 {
        return Err(DsmlError::serialization(
            "gradient for the wrong step, shard or size",
        ));
    }
    if g.iter().any(|v| !v.is_finite()) {
        return Err(DsmlError::numerical("worker sent a non-finite gradient"));
    }
    Ok((g, w))
}

/// Worker settings.
#[derive(Clone, Debug)]
pub struct WorkerConfig {
    pub coordinator: SocketAddr,
    /// Worker id (non-zero, unique among live workers).
    pub id: u32,
    pub key: Vec<u8>,
    pub timeout: Duration,
    pub max_message: usize,
}

/// Run a worker until the coordinator says it is done. `grad(params, shard, n_shards)` returns
/// the mean gradient over the shard and the number of samples it covers. Returns the number of
/// gradients computed.
pub fn run_worker(
    cfg: &WorkerConfig,
    mut grad: impl FnMut(&[f64], usize, usize) -> (Vec<f64>, f64),
) -> Result<u64> {
    if cfg.id == COORDINATOR {
        return Err(DsmlError::invalid(
            "worker id 0 is reserved for the coordinator",
        ));
    }
    let mut s = client_handshake(
        cfg.coordinator,
        cfg.id,
        COORDINATOR,
        ELASTIC_WORLD,
        &cfg.key,
        cfg.timeout,
        cfg.max_message,
    )?;
    let mut done = 0u64;
    loop {
        let msg = s.recv()?;
        match msg.first() {
            Some(&MSG_DONE) => return Ok(done),
            Some(&MSG_STEP) => {
                let mut p = 1;
                let step = read_u64(&msg, &mut p)?;
                let shard = read_u64(&msg, &mut p)?;
                let n = read_u64(&msg, &mut p)?;
                let params = read_f64s(&msg, &mut p, cfg.max_message / 8)?;
                if n == 0 || shard >= n {
                    return Err(DsmlError::serialization("bad shard assignment"));
                }
                let (g, w) = grad(&params, shard as usize, n as usize);
                let mut out = vec![MSG_GRAD];
                out.extend(step.to_le_bytes());
                out.extend(shard.to_le_bytes());
                out.extend(w.to_bits().to_le_bytes());
                f64s_to_bytes(&g, &mut out);
                s.send(&out)?;
                done += 1;
            }
            _ => return Err(DsmlError::serialization("unknown elastic message")),
        }
    }
}

/// Run a worker that gives up after `max_grads` gradients (simulates a crash; for tests and demos).
pub fn run_worker_for(
    cfg: &WorkerConfig,
    max_grads: u64,
    mut grad: impl FnMut(&[f64], usize, usize) -> (Vec<f64>, f64),
) -> Result<u64> {
    let mut n = 0u64;
    let mut s = client_handshake(
        cfg.coordinator,
        cfg.id,
        COORDINATOR,
        ELASTIC_WORLD,
        &cfg.key,
        cfg.timeout,
        cfg.max_message,
    )?;
    loop {
        let msg = s.recv()?;
        if msg.first() != Some(&MSG_STEP) {
            return Ok(n);
        }
        if n == max_grads {
            // drop the connection mid-step, as a crashed process would
            return Ok(n);
        }
        let mut p = 1;
        let step = read_u64(&msg, &mut p)?;
        let shard = read_u64(&msg, &mut p)?;
        let k = read_u64(&msg, &mut p)?;
        let params = read_f64s(&msg, &mut p, cfg.max_message / 8)?;
        let (g, w) = grad(&params, shard as usize, k as usize);
        let mut out = vec![MSG_GRAD];
        out.extend(step.to_le_bytes());
        out.extend(shard.to_le_bytes());
        out.extend(w.to_bits().to_le_bytes());
        f64s_to_bytes(&g, &mut out);
        s.send(&out)?;
        n += 1;
    }
}

/// Mean-squared-error gradient of a linear model `y ≈ X w` over rows `[lo, hi)` (helper for
/// examples and tests).
pub fn linear_mse_grad(x: &[Vec<f64>], y: &[f64], w: &[f64], lo: usize, hi: usize) -> Vec<f64> {
    let mut g = vec![0f64; w.len()];
    for i in lo..hi {
        let pred: f64 = x[i].iter().zip(w).map(|(a, b)| a * b).sum();
        let e = pred - y[i];
        for (gj, xj) in g.iter_mut().zip(&x[i]) {
            *gj += 2.0 * e * xj;
        }
    }
    let n = (hi - lo).max(1) as f64;
    g.iter_mut().for_each(|v| *v /= n);
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sharding::shard_ranges;
    use std::sync::Arc;

    const KEY: &[u8] = b"elastic-test-key-0123456789";

    fn data() -> (Arc<Vec<Vec<f64>>>, Arc<Vec<f64>>, Vec<f64>) {
        let w_true = vec![1.5, -2.0, 0.5];
        let mut rng = dsml_core::Rng::new(3);
        let x: Vec<Vec<f64>> = (0..300)
            .map(|_| (0..3).map(|_| rng.next_f64() * 2.0 - 1.0).collect())
            .collect();
        let y = x
            .iter()
            .map(|r| r.iter().zip(&w_true).map(|(a, b)| a * b).sum())
            .collect();
        (Arc::new(x), Arc::new(y), w_true)
    }

    fn worker_cfg(addr: SocketAddr, id: u32, key: &[u8]) -> WorkerConfig {
        WorkerConfig {
            coordinator: addr,
            id,
            key: key.to_vec(),
            timeout: Duration::from_secs(10),
            max_message: 1 << 20,
        }
    }

    fn grad_fn(
        x: Arc<Vec<Vec<f64>>>,
        y: Arc<Vec<f64>>,
        delay_ms: u64,
    ) -> impl FnMut(&[f64], usize, usize) -> (Vec<f64>, f64) {
        move |w, shard, n| {
            if delay_ms > 0 {
                std::thread::sleep(Duration::from_millis(delay_ms));
            }
            let (lo, hi) = shard_ranges(x.len(), n)[shard];
            (linear_mse_grad(&x, &y, w, lo, hi), (hi - lo) as f64)
        }
    }

    fn sgd(lr: f64) -> impl FnMut(&mut [f64], &[f64], u64) {
        move |p, g, _| {
            for (a, b) in p.iter_mut().zip(g) {
                *a -= lr * b;
            }
        }
    }

    #[test]
    fn survives_crashes_and_admits_late_workers() {
        let (x, y, w_true) = data();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut cfg = ElasticConfig::new(KEY.to_vec(), 80);
        cfg.min_workers = 2;
        cfg.step_timeout = Duration::from_secs(10);
        let mut coord = ElasticCoordinator::new(listener, cfg).unwrap();
        let addr = coord.local_addr().unwrap();
        let mut hs = vec![];
        // two steady workers, one that crashes after 5 gradients
        for id in [1u32, 2] {
            let (x, y) = (x.clone(), y.clone());
            hs.push(std::thread::spawn(move || {
                run_worker(&worker_cfg(addr, id, KEY), grad_fn(x, y, 1)).map(|_| ())
            }));
        }
        {
            let (x, y) = (x.clone(), y.clone());
            hs.push(std::thread::spawn(move || {
                run_worker_for(&worker_cfg(addr, 3, KEY), 5, grad_fn(x, y, 1)).map(|_| ())
            }));
        }
        // a late joiner (once training is under way), and an attacker with the wrong key
        let progress = Arc::new(std::sync::atomic::AtomicU64::new(0));
        {
            let (x, y) = (x.clone(), y.clone());
            let progress = progress.clone();
            hs.push(std::thread::spawn(move || {
                while progress.load(std::sync::atomic::Ordering::SeqCst) < 10 {
                    std::thread::sleep(Duration::from_millis(2));
                }
                run_worker(&worker_cfg(addr, 4, KEY), grad_fn(x, y, 1)).map(|_| ())
            }));
        }
        let bad = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            run_worker(
                &worker_cfg(addr, 9, b"wrong-key-wrong-key-wrong"),
                |_, _, _| (vec![], 0.0),
            )
        });
        let mut step_sgd = sgd(0.3);
        let p2 = progress.clone();
        let (w, rep) = coord
            .run(vec![0.0; 3], move |p, g, step| {
                step_sgd(p, g, step);
                p2.store(step + 1, std::sync::atomic::Ordering::SeqCst);
                // keep steps long enough for the late joiner to connect mid-run
                std::thread::sleep(Duration::from_millis(3));
            })
            .unwrap();
        for h in hs {
            h.join().unwrap().unwrap();
        }
        assert!(bad.join().unwrap().is_err());
        for (a, b) in w.iter().zip(&w_true) {
            assert!((a - b).abs() < 1e-3, "{w:?} vs {w_true:?}");
        }
        assert_eq!(rep.steps_run, 80);
        assert!(rep.dropped >= 1, "{rep:?}");
        assert!(rep.reassigned >= 1, "{rep:?}");
        assert!(rep.rejected >= 1, "{rep:?}");
        assert!(rep.joined >= 4, "{rep:?}");
        assert!(rep.world_sizes.iter().any(|&n| n >= 3), "{rep:?}");
    }

    #[test]
    fn resumes_from_checkpoint() {
        let (x, y, w_true) = data();
        let dir = std::env::temp_dir().join(format!("dsml-elastic-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ck = dir.join("ckpt.bin");
        let _ = std::fs::remove_file(&ck);
        let run = |steps: u64| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut cfg = ElasticConfig::new(KEY.to_vec(), steps);
            cfg.checkpoint = Some(ck.clone());
            cfg.checkpoint_every = 5;
            let mut coord = ElasticCoordinator::new(listener, cfg).unwrap();
            let addr = coord.local_addr().unwrap();
            let (x, y) = (x.clone(), y.clone());
            let h = std::thread::spawn(move || {
                run_worker(&worker_cfg(addr, 1, KEY), grad_fn(x, y, 0)).unwrap()
            });
            let out = coord.run(vec![0.0; 3], sgd(0.3)).unwrap();
            h.join().unwrap();
            out
        };
        let (w1, r1) = run(30);
        assert_eq!((r1.resumed_from, r1.steps_run), (0, 30));
        let (w2, r2) = run(60);
        assert_eq!((r2.resumed_from, r2.steps_run), (30, 30));
        let e1: f64 = w1.iter().zip(&w_true).map(|(a, b)| (a - b).abs()).sum();
        let e2: f64 = w2.iter().zip(&w_true).map(|(a, b)| (a - b).abs()).sum();
        assert!(e2 < e1 && e2 < 1e-3, "{e1} {e2}");
        // a checkpoint for a different model size is refused
        assert!(load_checkpoint(&ck, 4).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
