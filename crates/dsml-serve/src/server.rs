//! The inference server.
//!
//! Endpoints (JSON unless noted), and the scope an API key needs:
//!
//! | Method | Path | Scope | Purpose |
//! |---|---|---|---|
//! | GET  | `/healthz` | none | liveness |
//! | GET  | `/readyz` | none | readiness (503 while draining) |
//! | GET  | `/metrics` | read | Prometheus text format |
//! | GET  | `/v1/models` | read | deployed models, versions, traffic split, shadow |
//! | POST | `/v1/models/{name}/predict` | predict | `{"instances": [[..], ..]}` or `{"inputs": {"col": [..]}}`; `"proba": true` adds probabilities |
//! | GET  | `/v1/models/{name}/drift` | read | per-feature PSI / KS of recent traffic against the registered reference data |
//! | POST | `/v1/models/{name}/reload` | admin | re-read the registry (picks up promotions and rollbacks) |
//! | POST | `/v1/admin/shutdown` | admin | stop accepting connections, drain, exit |
//!
//! Clients authenticate with the one shared `token`, which may do everything, or with an
//! [API key](dsml_security::apikeys) that expires and is limited to some actions and models. Without
//! any authentication, the two admin endpoints answer only to the machine itself.
//!
//! Requests to one model version are micro-batched: concurrent requests are merged into one
//! `predict` call of up to `max_batch_rows` rows, waiting at most `batch_wait` for company.
//! Traffic can be split between versions by weight (A/B), sticky per `X-Variant-Key` header,
//! and a shadow version can receive a copy of every request; its answers are compared with the
//! primary's and counted in the metrics, never returned.

use crate::conn::{Accepted, Acceptor, Connection};
use crate::http::{read_request, respond, ReadError, Request};
use crate::registry::{ModelRegistry, Stage};
use dsml::backend::{MLBackend, RustBackend};
use dsml_core::json::Json;
use dsml_core::{DsmlError, Matrix, Result};
use dsml_evaluation::drift::DriftMonitor;
use dsml_security::access::RateLimiter;
use dsml_security::apikeys::{ApiKey, KeyFile, KeyStore, Scope};
use dsml_security::envelope::KeyWrapper;
use dsml_security::extraction::{ExtractionConfig, ExtractionMonitor};
use dsml_security::Signer;
use std::collections::{BTreeMap, VecDeque};
use std::net::{IpAddr, TcpListener};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

/// Server settings.
#[derive(Clone)]
pub struct ServeConfig {
    /// Bearer token with full access. When neither this nor `api_keys` is set, no token is needed.
    pub token: Option<String>,
    /// API keys with scopes, expiry and their own rate limits. A running server follows changes to
    /// the file.
    pub api_keys: Option<Arc<KeyFile>>,
    /// Rows per second allowed per client (bursts of ten seconds' worth), for clients whose key has no
    /// limit of its own. 0 means no limit. Clients are told apart by key, client certificate or
    /// else network address.
    pub rows_per_sec: f64,
    /// Watch for clients that try to copy a model.
    pub extraction: Option<ExtractionConfig>,
    /// Refuse such clients until the window ends, instead of only reporting them.
    pub block_extraction: bool,
    /// Encrypts connections; see the `dsml-tls` integration. Without it, put a TLS proxy in front.
    pub acceptor: Option<Acceptor>,
    /// Decrypts models that are encrypted at rest.
    pub model_keys: Option<Arc<dyn KeyWrapper + Send + Sync>>,
    /// Largest request body in bytes.
    pub max_body: usize,
    /// Largest number of rows in one request.
    pub max_rows: usize,
    /// Largest merged batch handed to a model.
    pub max_batch_rows: usize,
    /// How long the first request in a batch waits for others.
    pub batch_wait: Duration,
    /// Concurrent connection limit (excess connections get 429).
    pub max_connections: usize,
    /// Longest wait for a single read or write, and for a prediction.
    pub io_timeout: Duration,
    /// Time in which a client must deliver its whole request, and later collect the whole answer.
    pub request_timeout: Duration,
    /// Rows of recent traffic kept per model for drift monitoring.
    pub drift_window: usize,
    /// Verify artifact signatures on load.
    pub signer: Option<Signer>,
    /// Write one JSON access-log line per request to stderr.
    pub access_log: bool,
    /// Custom authorisation (e.g. OIDC/JWT validation from the `dsml-identity` integration):
    /// called with the `Authorization` header value (if any) and the request path; return
    /// `true` to allow. Checked in addition to `token` when both are set.
    pub authorizer: Option<Authorizer>,
}

/// See [`ServeConfig::authorizer`].
pub type Authorizer = Arc<dyn Fn(Option<&str>, &str) -> bool + Send + Sync>;

impl Default for ServeConfig {
    fn default() -> Self {
        ServeConfig {
            token: None,
            api_keys: None,
            rows_per_sec: 0.0,
            extraction: None,
            block_extraction: false,
            acceptor: None,
            model_keys: None,
            max_body: 8 << 20,
            max_rows: 10_000,
            max_batch_rows: 256,
            batch_wait: Duration::from_millis(2),
            max_connections: 256,
            io_timeout: Duration::from_secs(30),
            request_timeout: Duration::from_secs(60),
            drift_window: 2_000,
            signer: None,
            access_log: false,
            authorizer: None,
        }
    }
}

/// What to serve for one model.
#[derive(Clone, Debug, PartialEq)]
pub struct Deployment {
    pub model: String,
    /// `(version, weight)` pairs. Empty means "the production version, all traffic".
    pub routes: Vec<(u32, u32)>,
    /// Version that receives a copy of all traffic for comparison.
    pub shadow: Option<u32>,
}

impl Deployment {
    /// Serve the registry's production version.
    pub fn production(model: &str) -> Self {
        Deployment {
            model: model.to_string(),
            routes: vec![],
            shadow: None,
        }
    }
    /// Parse `name=1:90,2:10` (A/B split by weight).
    pub fn parse_split(spec: &str) -> Result<Self> {
        let (name, routes) = spec.split_once('=').ok_or_else(|| {
            DsmlError::invalid(format!("bad split '{spec}': use name=v:weight,..."))
        })?;
        let routes = routes
            .split(',')
            .map(|r| {
                let (v, w) = r.split_once(':').unwrap_or((r, "1"));
                Ok((
                    v.trim()
                        .trim_start_matches('v')
                        .parse()
                        .map_err(|_| DsmlError::invalid(format!("bad version in '{r}'")))?,
                    w.trim()
                        .parse()
                        .map_err(|_| DsmlError::invalid(format!("bad weight in '{r}'")))?,
                ))
            })
            .collect::<Result<Vec<(u32, u32)>>>()?;
        if routes.iter().all(|r| r.1 == 0) {
            return Err(DsmlError::invalid(
                "a split needs at least one non-zero weight",
            ));
        }
        Ok(Deployment {
            model: name.to_string(),
            routes,
            shadow: None,
        })
    }
}

// ---------------------------------------------------------------- batching

type Reply = Box<dyn FnOnce(Result<Vec<f64>>) + Send>;

struct Job {
    x: Matrix,
    reply: Reply,
}

struct Queue {
    jobs: Vec<Job>,
    rows: usize,
    closed: bool,
}

/// Merges concurrent requests for one model version into larger `predict` calls.
struct Batcher {
    q: Arc<(Mutex<Queue>, Condvar)>,
}

impl Batcher {
    fn new(
        model: Arc<RustBackend>,
        max_rows: usize,
        wait: Duration,
        stats: Arc<VariantStats>,
    ) -> Self {
        let q = Arc::new((
            Mutex::new(Queue {
                jobs: vec![],
                rows: 0,
                closed: false,
            }),
            Condvar::new(),
        ));
        let wq = q.clone();
        std::thread::spawn(move || batch_worker(&wq, &model, max_rows, wait, &stats));
        Batcher { q }
    }
    fn submit(&self, x: Matrix, reply: Reply) {
        let (m, cv) = &*self.q;
        match m.lock() {
            Ok(mut g) if !g.closed => {
                g.rows += x.nrows();
                g.jobs.push(Job { x, reply });
                cv.notify_one();
            }
            _ => reply(Err(DsmlError::invalid("model is being unloaded"))),
        }
    }
}

impl Drop for Batcher {
    fn drop(&mut self) {
        let (m, cv) = &*self.q;
        if let Ok(mut g) = m.lock() {
            g.closed = true;
        }
        cv.notify_all();
    }
}

fn batch_worker(
    q: &(Mutex<Queue>, Condvar),
    model: &RustBackend,
    max_rows: usize,
    wait: Duration,
    stats: &VariantStats,
) {
    let (m, cv) = q;
    loop {
        let jobs = {
            let Ok(mut g) = m.lock() else { return };
            while g.jobs.is_empty() && !g.closed {
                g = match cv.wait(g) {
                    Ok(g) => g,
                    Err(_) => return,
                };
            }
            if g.jobs.is_empty() && g.closed {
                return;
            }
            let deadline = Instant::now() + wait;
            while g.rows < max_rows && !g.closed {
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                g = match cv.wait_timeout(g, left) {
                    Ok((g, _)) => g,
                    Err(_) => return,
                };
            }
            // take whole jobs up to max_rows (always at least one)
            let mut take = 0;
            let mut rows = 0;
            for j in &g.jobs {
                if take > 0 && rows + j.x.nrows() > max_rows {
                    break;
                }
                rows += j.x.nrows();
                take += 1;
            }
            g.rows -= rows;
            g.jobs.drain(..take).collect::<Vec<_>>()
        };
        run_batch(model, jobs, stats);
    }
}

fn run_batch(model: &RustBackend, jobs: Vec<Job>, stats: &VariantStats) {
    stats.batches.fetch_add(1, Ordering::Relaxed);
    let cols = jobs[0].x.ncols();
    if jobs.len() == 1 || jobs.iter().any(|j| j.x.ncols() != cols) {
        for j in jobs {
            let r = model.predict(&j.x);
            (j.reply)(r);
        }
        return;
    }
    let total: usize = jobs.iter().map(|j| j.x.nrows()).sum();
    let mut data = Vec::with_capacity(total * cols);
    for j in &jobs {
        data.extend_from_slice(j.x.as_slice());
    }
    let merged = Matrix::from_vec(total, cols, data).and_then(|x| model.predict(&x));
    match merged {
        Ok(p) if p.len() == total => {
            let mut at = 0;
            for j in jobs {
                let n = j.x.nrows();
                (j.reply)(Ok(p[at..at + n].to_vec()));
                at += n;
            }
        }
        // on a batch failure, retry one by one so one bad request cannot fail the others
        _ => {
            for j in jobs {
                let r = model.predict(&j.x);
                (j.reply)(r);
            }
        }
    }
}

// ---------------------------------------------------------------- metrics

const BUCKETS: [f64; 12] = [
    0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5,
];

#[derive(Default)]
struct VariantStats {
    requests: AtomicU64,
    errors: AtomicU64,
    rows: AtomicU64,
    batches: AtomicU64,
    latency_micros: AtomicU64,
    buckets: [AtomicU64; 12],
}

impl VariantStats {
    fn observe(&self, secs: f64) {
        self.latency_micros
            .fetch_add((secs * 1e6) as u64, Ordering::Relaxed);
        for (i, b) in BUCKETS.iter().enumerate() {
            if secs <= *b {
                self.buckets[i].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

#[derive(Default)]
struct ShadowStats {
    rows: AtomicU64,
    mismatches: AtomicU64,
    errors: AtomicU64,
    abs_diff_micros: AtomicU64,
}

// ---------------------------------------------------------------- endpoints

struct Variant {
    version: u32,
    weight: u32,
    stage: Stage,
    backend: Arc<RustBackend>,
    batcher: Batcher,
    stats: Arc<VariantStats>,
}

struct Endpoint {
    name: String,
    variants: Vec<Variant>,
    shadow: Option<Variant>,
    shadow_stats: Arc<ShadowStats>,
    features: Option<Vec<String>>,
    reference: Option<Matrix>,
    window: Mutex<VecDeque<Vec<f64>>>,
    rr: AtomicU64,
}

fn load_variant(
    reg: &ModelRegistry,
    name: &str,
    version: u32,
    weight: u32,
    cfg: &ServeConfig,
) -> Result<Variant> {
    let info = reg.version(name, version)?;
    let backend = Arc::new(reg.load(name, version, cfg.signer.as_ref())?);
    let stats = Arc::new(VariantStats::default());
    Ok(Variant {
        version,
        weight,
        stage: info.stage,
        batcher: Batcher::new(
            backend.clone(),
            cfg.max_batch_rows,
            cfg.batch_wait,
            stats.clone(),
        ),
        backend,
        stats,
    })
}

fn build_endpoint(reg: &ModelRegistry, d: &Deployment, cfg: &ServeConfig) -> Result<Endpoint> {
    let routes = if d.routes.is_empty() {
        let p = reg.production(&d.model)?.ok_or_else(|| {
            DsmlError::invalid(format!(
                "{} has no production version (promote one, or give an explicit split)",
                d.model
            ))
        })?;
        vec![(p.version, 1)]
    } else {
        d.routes.clone()
    };
    let variants = routes
        .iter()
        .map(|&(v, w)| load_variant(reg, &d.model, v, w, cfg))
        .collect::<Result<Vec<_>>>()?;
    let shadow = d
        .shadow
        .map(|v| load_variant(reg, &d.model, v, 0, cfg))
        .transpose()?;
    // drift reference: from the heaviest-weighted version that has one
    let mut by_weight: Vec<&(u32, u32)> = routes.iter().collect();
    by_weight.sort_by_key(|r| std::cmp::Reverse(r.1));
    let mut reference = None;
    for &&(v, _) in &by_weight {
        if let Some(r) = reg.reference(&d.model, v)? {
            reference = Some(r);
            break;
        }
    }
    Ok(Endpoint {
        name: d.model.clone(),
        features: variants[0].backend.feature_names.clone(),
        variants,
        shadow,
        shadow_stats: Arc::new(ShadowStats::default()),
        reference,
        window: Mutex::new(VecDeque::new()),
        rr: AtomicU64::new(0),
    })
}

impl Endpoint {
    /// Pick a variant by weight: sticky on `key` when given, otherwise round-robin.
    fn pick(&self, key: Option<&str>) -> &Variant {
        let total: u64 = self.variants.iter().map(|v| v.weight as u64).sum();
        if self.variants.len() == 1 || total == 0 {
            return &self.variants[0];
        }
        let ticket = match key {
            Some(k) => fnv1a(k.as_bytes()) % total,
            None => self.rr.fetch_add(1, Ordering::Relaxed) % total,
        };
        let mut acc = 0u64;
        for v in &self.variants {
            acc += v.weight as u64;
            if ticket < acc {
                return v;
            }
        }
        &self.variants[0]
    }

    fn record(&self, x: &Matrix, cap: usize) {
        if cap == 0 {
            return;
        }
        if let Ok(mut w) = self.window.lock() {
            for r in 0..x.nrows() {
                if w.len() == cap {
                    w.pop_front();
                }
                w.push_back(x.row(r).to_vec());
            }
        }
    }

    fn drift(&self) -> Json {
        let Some(reference) = &self.reference else {
            return Json::object()
                .with("model", self.name.as_str())
                .with("status", "no reference data registered for this model");
        };
        let rows: Vec<Vec<f64>> = self
            .window
            .lock()
            .map(|w| w.iter().cloned().collect())
            .unwrap_or_default();
        if rows.len() < 50 {
            return Json::object()
                .with("model", self.name.as_str())
                .with("status", "collecting")
                .with("rows", rows.len());
        }
        let Ok(current) = Matrix::from_rows(rows) else {
            return Json::object().with("status", "inconsistent row widths in recent traffic");
        };
        match DriftMonitor::new(reference.clone()).check(&current) {
            Ok(fs) => {
                let drifted = fs.iter().filter(|f| f.drifted).count();
                let names = self.features.clone().unwrap_or_default();
                Json::object()
                    .with("model", self.name.as_str())
                    .with("status", if drifted > 0 { "drift" } else { "ok" })
                    .with("rows", current.nrows())
                    .with("drifted_features", drifted)
                    .with(
                        "features",
                        fs.iter()
                            .map(|f| {
                                Json::object()
                                    .with(
                                        "feature",
                                        names
                                            .get(f.feature)
                                            .cloned()
                                            .unwrap_or_else(|| f.feature.to_string()),
                                    )
                                    .with("psi", f.psi)
                                    .with("ks_statistic", f.ks_statistic)
                                    .with("ks_p_value", f.ks_p_value)
                                    .with("drifted", f.drifted)
                            })
                            .collect::<Vec<Json>>(),
                    )
            }
            Err(e) => Json::object()
                .with("model", self.name.as_str())
                .with("status", format!("drift check failed: {e}")),
        }
    }
}

fn fnv1a(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

// ---------------------------------------------------------------- server

struct State {
    cfg: ServeConfig,
    registry: ModelRegistry,
    deployments: Vec<Deployment>,
    endpoints: RwLock<BTreeMap<String, Arc<Endpoint>>>,
    shutdown: Arc<AtomicBool>,
    active: AtomicUsize,
    started: Instant,
    limiter: Option<RateLimiter>,
    monitors: BTreeMap<String, Monitor>,
    /// Requests refused for lack of authentication or permission, and for exceeding a rate.
    denied: AtomicU64,
    limited: AtomicU64,
}

struct Monitor {
    watch: ExtractionMonitor,
    alerts: AtomicU64,
}

/// Counts a connection until it is dropped, also when its handler panics.
struct Active(Arc<State>);
impl Drop for Active {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A running (or ready-to-run) inference server.
pub struct Server {
    st: Arc<State>,
}

impl Server {
    /// Load every deployment from the registry at `root`.
    pub fn new(root: &Path, deployments: Vec<Deployment>, cfg: ServeConfig) -> Result<Self> {
        if deployments.is_empty() {
            return Err(DsmlError::invalid(
                "nothing to serve: give at least one model",
            ));
        }
        if !(cfg.rows_per_sec >= 0.0 && cfg.rows_per_sec.is_finite()) {
            return Err(DsmlError::invalid("rows_per_sec must be 0 or more"));
        }
        let mut registry = ModelRegistry::open(root)?;
        if let Some(k) = &cfg.model_keys {
            registry = registry.with_keys(k.clone());
        }
        let monitors = match cfg.extraction {
            Some(c) => deployments
                .iter()
                .map(|d| {
                    let m = Monitor {
                        watch: ExtractionMonitor::new(c),
                        alerts: AtomicU64::new(0),
                    };
                    (d.model.clone(), m)
                })
                .collect(),
            None => BTreeMap::new(),
        };
        let limiter = (cfg.rows_per_sec > 0.0).then(|| RateLimiter::with_burst(cfg.rows_per_sec));
        let mut endpoints = BTreeMap::new();
        for d in &deployments {
            if endpoints.contains_key(&d.model) {
                return Err(DsmlError::invalid(format!("{} is deployed twice", d.model)));
            }
            endpoints.insert(
                d.model.clone(),
                Arc::new(build_endpoint(&registry, d, &cfg)?),
            );
        }
        Ok(Server {
            st: Arc::new(State {
                cfg,
                registry,
                deployments,
                endpoints: RwLock::new(endpoints),
                shutdown: Arc::new(AtomicBool::new(false)),
                active: AtomicUsize::new(0),
                started: Instant::now(),
                limiter,
                monitors,
                denied: AtomicU64::new(0),
                limited: AtomicU64::new(0),
            }),
        })
    }

    /// A flag that stops [`Server::serve`] when set (it then drains open connections).
    pub fn shutdown_flag(&self) -> Arc<AtomicBool> {
        self.st.shutdown.clone()
    }

    /// Accept connections until shut down, then wait up to 10 s for in-flight requests.
    pub fn serve(&self, listener: TcpListener) -> Result<()> {
        listener
            .set_nonblocking(true)
            .map_err(|e| DsmlError::Io(e.to_string()))?;
        while !self.st.shutdown.load(Ordering::SeqCst) {
            match listener.accept() {
                Ok((s, peer)) => {
                    let _ = s.set_nonblocking(false);
                    let _ = s.set_nodelay(true);
                    let cfg = &self.st.cfg;
                    let mut c = Connection::new(s, cfg.io_timeout, cfg.request_timeout);
                    if self.st.active.load(Ordering::SeqCst) >= cfg.max_connections {
                        // a TLS client could not read a plain answer; closing tells it enough
                        if cfg.acceptor.is_none() {
                            c.deadline().restart(Duration::from_millis(100));
                            respond(
                                &mut c,
                                429,
                                "application/json",
                                br#"{"error":"server busy"}"#,
                                &[("Retry-After", "1".into())],
                            );
                        }
                        continue;
                    }
                    self.st.active.fetch_add(1, Ordering::SeqCst);
                    let active = Active(self.st.clone());
                    std::thread::spawn(move || handle(&active.0, c, peer.ip()));
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(e) => return Err(DsmlError::Io(e.to_string())),
            }
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        while self.st.active.load(Ordering::SeqCst) > 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(())
    }
}

fn json_reply(status: u16, j: &Json) -> Answer {
    (
        status,
        "application/json",
        j.to_string_compact().into_bytes(),
    )
}

fn err(status: u16, msg: impl Into<String>) -> Answer {
    json_reply(status, &Json::object().with("error", msg.into()))
}

fn handle(st: &State, c: Connection, peer: IpAddr) {
    let t0 = Instant::now();
    let deadline = c.deadline();
    let (mut s, cert) = match &st.cfg.acceptor {
        None => (Box::new(c) as Box<dyn crate::conn::Stream>, None),
        Some(accept) => match accept(c) {
            Ok(Accepted { stream, client }) => (stream, client),
            Err(e) => {
                if st.cfg.access_log {
                    let j = Json::object()
                        .with("event", "handshake_failed")
                        .with("peer", peer.to_string())
                        .with("error", e.to_string());
                    eprintln!("{}", j.to_string_compact());
                }
                return;
            }
        },
    };
    let req = match read_request(&mut *s, st.cfg.max_body) {
        Ok(r) => r,
        Err(ReadError::Closed) => return,
        Err(ReadError::Reject(code, msg)) => {
            let (c, ct, b) = err(code, msg);
            return respond(&mut *s, c, ct, &b, &[]);
        }
    };
    let mut log = Json::object();
    let from = Origin { peer, cert };
    let (status, ct, body) = route(st, &req, &from, &mut log);
    let request_id = req
        .header("x-request-id")
        .filter(|v| v.len() <= 128 && v.chars().all(|c| c.is_ascii_graphic()))
        .map(str::to_string)
        .unwrap_or_else(|| {
            format!(
                "{:016x}",
                fnv1a(format!("{:?}{}", t0, st.started.elapsed().as_nanos()).as_bytes())
            )
        });
    let mut extra = vec![("X-Request-Id", request_id.clone())];
    if status == 429 {
        extra.push(("Retry-After", "1".into()));
    }
    deadline.restart(st.cfg.request_timeout);
    respond(&mut *s, status, ct, &body, &extra);
    drop(s);
    if st.cfg.access_log {
        log.insert(
            "ts",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0),
        );
        log.insert("request_id", request_id);
        log.insert("method", req.method.as_str());
        log.insert("path", req.path.as_str());
        log.insert("status", status as usize);
        log.insert("ms", t0.elapsed().as_secs_f64() * 1e3);
        eprintln!("{}", log.to_string_compact());
    }
}

/// Where a request came from.
struct Origin {
    peer: IpAddr,
    /// Verified identity from the TLS layer.
    cert: Option<String>,
}

/// Who is asking.
struct Caller {
    /// Name for logs, rate limits and extraction monitoring.
    id: String,
    key: Option<(ApiKey, Arc<KeyStore>)>,
    admin: bool,
}

impl Caller {
    fn may(&self, scope: Scope, model: Option<&str>) -> bool {
        match &self.key {
            Some((k, _)) => k.allows(scope, model),
            None => scope != Scope::Admin || self.admin,
        }
    }
}

/// Identify the caller, or `None` if authentication failed.
fn authenticate(st: &State, req: &Request, from: &Origin) -> Option<Caller> {
    let header = req.header("authorization");
    if let Some(f) = &st.cfg.authorizer {
        if !f(header, &req.path) {
            return None;
        }
    }
    let caller = |id: String, admin: bool| Caller {
        id,
        key: None,
        admin,
    };
    if st.cfg.token.is_none() && st.cfg.api_keys.is_none() {
        let known = st.cfg.authorizer.is_some() || from.cert.is_some();
        let id = from.cert.clone().unwrap_or_else(|| from.peer.to_string());
        return Some(caller(id, known || from.peer.is_loopback()));
    }
    let given = header?.strip_prefix("Bearer ")?;
    if let Some(tok) = &st.cfg.token {
        if dsml_security::crypto::constant_time_eq(given.as_bytes(), tok.as_bytes()) {
            return Some(caller("token".into(), true));
        }
    }
    let store = st.cfg.api_keys.as_ref()?.current();
    let key = store.authenticate(given).ok()?.clone();
    Some(Caller {
        id: key.id.clone(),
        key: Some((key, store)),
        admin: false,
    })
}

/// Charge the caller's rate limit for a request with `rows` rows, of which `paid` were charged before.
/// `Err` holds the answer to send.
fn charge(st: &State, who: &Caller, rows: usize, paid: usize) -> std::result::Result<(), Answer> {
    let own = who.key.as_ref().and_then(|(k, s)| s.limiter(k));
    let Some(l) = own.or(st.limiter.as_ref()) else {
        return Ok(());
    };
    if rows as f64 > l.capacity() {
        let most = l.capacity().floor();
        return Err(err(
            413,
            format!("this client may send at most {most} rows at once"),
        ));
    }
    l.check(&who.id, (rows - paid) as f64).map_err(|_| {
        st.limited.fetch_add(1, Ordering::Relaxed);
        err(429, "rate limit exceeded")
    })
}

type Answer = (u16, &'static str, Vec<u8>);

fn route(st: &State, req: &Request, from: &Origin, log: &mut Json) -> Answer {
    let parts: Vec<&str> = req.path.trim_matches('/').split('/').collect();
    match (req.method.as_str(), parts.as_slice()) {
        ("GET", ["healthz"]) => return json_reply(200, &Json::object().with("status", "ok")),
        ("GET", ["readyz"]) => {
            return if st.shutdown.load(Ordering::SeqCst) {
                err(503, "draining")
            } else {
                json_reply(200, &Json::object().with("status", "ready"))
            }
        }
        _ => {}
    }
    let Some(who) = authenticate(st, req, from) else {
        st.denied.fetch_add(1, Ordering::Relaxed);
        return err(401, "missing, wrong or expired credentials");
    };
    log.insert("client", who.id.as_str());
    let (scope, model) = match parts.as_slice() {
        ["v1", "models", name, "predict"] => (Scope::Predict, Some(*name)),
        ["v1", "models", name, "reload"] => (Scope::Admin, Some(*name)),
        ["v1", "admin", ..] => (Scope::Admin, None),
        ["v1", "models", name, ..] => (Scope::Read, Some(*name)),
        _ => (Scope::Read, None),
    };
    // metrics describe every model, so a key for some models may not read them
    let all_models = parts != ["metrics"] || who.may(Scope::Read, Some("*"));
    if !who.may(scope, model) || !all_models {
        st.denied.fetch_add(1, Ordering::Relaxed);
        return err(403, "these credentials do not allow this");
    }
    let endpoint = |name: &str| st.endpoints.read().ok().and_then(|m| m.get(name).cloned());
    match (req.method.as_str(), parts.as_slice()) {
        ("GET", ["metrics"]) => (200, "text/plain; version=0.0.4", metrics(st).into_bytes()),
        ("GET", ["v1", "models"]) => {
            let eps: Vec<Arc<Endpoint>> = st
                .endpoints
                .read()
                .map(|m| m.values().cloned().collect())
                .unwrap_or_default();
            json_reply(
                200,
                &Json::Array(
                    eps.iter()
                        .filter(|e| who.may(Scope::Read, Some(&e.name)))
                        .map(|e| endpoint_json(e))
                        .collect(),
                ),
            )
        }
        ("POST", ["v1", "models", name, "predict"]) => match endpoint(name) {
            Some(e) => predict(st, &e, req, &who, log).unwrap_or_else(|refused| refused),
            None => err(404, format!("no deployed model named '{name}'")),
        },
        ("GET", ["v1", "models", name, "drift"]) => match endpoint(name) {
            Some(e) => json_reply(200, &e.drift()),
            None => err(404, format!("no deployed model named '{name}'")),
        },
        ("POST", ["v1", "models", name, "reload"]) => {
            let Some(d) = st.deployments.iter().find(|d| d.model == *name) else {
                return err(404, format!("no deployed model named '{name}'"));
            };
            match build_endpoint(&st.registry, d, &st.cfg) {
                Ok(e) => {
                    let j = endpoint_json(&e);
                    if let Ok(mut m) = st.endpoints.write() {
                        m.insert(d.model.clone(), Arc::new(e));
                    }
                    json_reply(200, &j)
                }
                Err(e) => err(
                    422,
                    format!("reload failed, still serving the old version: {e}"),
                ),
            }
        }
        ("POST", ["v1", "admin", "shutdown"]) => {
            st.shutdown.store(true, Ordering::SeqCst);
            json_reply(200, &Json::object().with("status", "draining"))
        }
        (_, ["v1", ..]) | (_, ["metrics"]) => err(405, "method not allowed"),
        _ => err(404, "not found"),
    }
}

fn endpoint_json(e: &Endpoint) -> Json {
    let variant = |v: &Variant| {
        Json::object()
            .with("version", v.version as usize)
            .with("weight", v.weight as usize)
            .with("stage", v.stage.as_str())
            .with("model_type", v.backend.model_name.as_str())
    };
    let mut j = Json::object()
        .with("model", e.name.as_str())
        .with(
            "variants",
            e.variants.iter().map(variant).collect::<Vec<Json>>(),
        )
        .with("drift_reference", e.reference.is_some());
    if let Some(f) = &e.features {
        j.insert("features", f.clone());
    }
    if let Some(s) = &e.shadow {
        j.insert("shadow", variant(s));
    }
    j
}

/// Parse `instances` (rows) or `inputs` (named columns, in the model's feature order).
fn parse_inputs(body: &Json, features: Option<&[String]>, max_rows: usize) -> Result<Matrix> {
    let num = |v: &Json| -> Result<f64> {
        match v {
            Json::Number(x) => Ok(*x),
            Json::Null => Ok(f64::NAN),
            _ => Err(DsmlError::invalid("feature values must be numbers or null")),
        }
    };
    if let Some(rows) = body.get("instances").and_then(Json::as_array) {
        if rows.is_empty() || rows.len() > max_rows {
            return Err(DsmlError::invalid(format!(
                "send between 1 and {max_rows} instances"
            )));
        }
        let rows = rows
            .iter()
            .map(|r| {
                r.as_array()
                    .ok_or_else(|| DsmlError::invalid("each instance must be an array of numbers"))?
                    .iter()
                    .map(num)
                    .collect::<Result<Vec<f64>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        return Matrix::from_rows(rows);
    }
    if let Some(cols) = body.get("inputs").and_then(Json::as_object) {
        let names: Vec<String> = match features {
            Some(f) => f.to_vec(),
            None => {
                return Err(DsmlError::invalid(
                    "this model has no stored feature names: send \"instances\" (rows) instead",
                ))
            }
        };
        let mut columns = vec![];
        for n in &names {
            let c = cols
                .get(n)
                .and_then(Json::as_array)
                .ok_or_else(|| DsmlError::invalid(format!("missing input column '{n}'")))?;
            columns.push(c.iter().map(num).collect::<Result<Vec<f64>>>()?);
        }
        let n = columns.first().map_or(0, Vec::len);
        if n == 0 || n > max_rows || columns.iter().any(|c| c.len() != n) {
            return Err(DsmlError::invalid(format!(
                "input columns must all have the same length, between 1 and {max_rows}"
            )));
        }
        let mut data = Vec::with_capacity(n * columns.len());
        for r in 0..n {
            for c in &columns {
                data.push(c[r]);
            }
        }
        return Matrix::from_vec(n, columns.len(), data);
    }
    Err(DsmlError::invalid(
        "send {\"instances\": [[...], ...]} or {\"inputs\": {\"column\": [...]}}",
    ))
}

fn predict(
    st: &State,
    e: &Arc<Endpoint>,
    req: &Request,
    who: &Caller,
    log: &mut Json,
) -> std::result::Result<Answer, Answer> {
    let t0 = Instant::now();
    // before parsing, which costs time as well
    charge(st, who, 1, 0)?;
    let monitor = st.monitors.get(&e.name);
    let known = monitor.and_then(|m| m.watch.status(&who.id));
    if known.is_some() && st.cfg.block_extraction {
        st.limited.fetch_add(1, Ordering::Relaxed);
        return Err(err(429, "unusual query volume; contact the operator"));
    }
    let body = match std::str::from_utf8(&req.body)
        .ok()
        .and_then(|t| Json::parse(t).ok())
    {
        Some(b) => b,
        None => return Err(err(400, "body is not JSON")),
    };
    let x = match parse_inputs(&body, e.features.as_deref(), st.cfg.max_rows) {
        Ok(x) => x,
        Err(m) => return Err(err(400, m.to_string())),
    };
    charge(st, who, x.nrows(), 1)?;
    let v = e.pick(req.header("x-variant-key"));
    log.insert("model", e.name.as_str());
    log.insert("version", v.version as usize);
    log.insert("rows", x.nrows());
    v.stats.requests.fetch_add(1, Ordering::Relaxed);
    let want_proba = matches!(body.get("proba"), Some(Json::Bool(true)));
    let (tx, rx) = mpsc::channel();
    v.batcher.submit(
        x.clone(),
        Box::new(move |r| {
            let _ = tx.send(r);
        }),
    );
    let preds = match rx.recv_timeout(st.cfg.io_timeout) {
        Ok(Ok(p)) => p,
        Ok(Err(m)) => {
            v.stats.errors.fetch_add(1, Ordering::Relaxed);
            return Err(err(422, m.to_string()));
        }
        Err(_) => {
            v.stats.errors.fetch_add(1, Ordering::Relaxed);
            return Err(err(503, "prediction timed out"));
        }
    };
    let mut out = Json::object()
        .with("model", e.name.as_str())
        .with("version", v.version as usize)
        .with("predictions", preds.clone());
    let proba = (want_proba || monitor.is_some()).then(|| v.backend.predict_proba(&x));
    if let Some(m) = monitor {
        let p = proba.as_ref().and_then(|p| p.as_ref().ok());
        if let Some(alert) = m.watch.observe(&who.id, &x, p) {
            log.insert("extraction_alert", alert.to_string());
            if known.is_none() {
                m.alerts.fetch_add(1, Ordering::Relaxed);
                let j = Json::object()
                    .with("event", "extraction_alert")
                    .with("model", e.name.as_str())
                    .with("client", who.id.as_str())
                    .with("reason", alert.to_string());
                eprintln!("{}", j.to_string_compact());
            }
        }
    }
    match proba.filter(|_| want_proba) {
        Some(Ok(p)) => out.insert(
            "proba",
            (0..p.nrows())
                .map(|r| Json::from(p.row(r)))
                .collect::<Vec<Json>>(),
        ),
        Some(Err(m)) => out.insert("proba_error", m.to_string()),
        None => {}
    }
    v.stats.rows.fetch_add(x.nrows() as u64, Ordering::Relaxed);
    v.stats.observe(t0.elapsed().as_secs_f64());
    e.record(&x, st.cfg.drift_window);
    if let Some(sh) = &e.shadow {
        let stats = e.shadow_stats.clone();
        sh.batcher.submit(
            x,
            Box::new(move |r| match r {
                Ok(sp) if sp.len() == preds.len() => {
                    let mut mism = 0;
                    let mut diff = 0.0;
                    for (a, b) in preds.iter().zip(&sp) {
                        let d = (a - b).abs();
                        if d > 1e-9 * a.abs().max(1.0) {
                            mism += 1;
                        }
                        if d.is_finite() {
                            diff += d;
                        }
                    }
                    stats.rows.fetch_add(sp.len() as u64, Ordering::Relaxed);
                    stats.mismatches.fetch_add(mism, Ordering::Relaxed);
                    stats
                        .abs_diff_micros
                        .fetch_add((diff * 1e6) as u64, Ordering::Relaxed);
                }
                _ => {
                    stats.errors.fetch_add(1, Ordering::Relaxed);
                }
            }),
        );
    }
    Ok(json_reply(200, &out))
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

fn metrics(st: &State) -> String {
    let eps: Vec<Arc<Endpoint>> = st
        .endpoints
        .read()
        .map(|m| m.values().cloned().collect())
        .unwrap_or_default();
    let mut o = String::new();
    let mut family = |name: &str, kind: &str, help: &str, lines: Vec<String>| {
        o.push_str(&format!("# HELP {name} {help}\n# TYPE {name} {kind}\n"));
        for l in lines {
            o.push_str(&l);
            o.push('\n');
        }
    };
    family(
        "dsml_up",
        "gauge",
        "1 while the server is running.",
        vec!["dsml_up 1".into()],
    );
    family(
        "dsml_uptime_seconds",
        "gauge",
        "Seconds since the server started.",
        vec![format!(
            "dsml_uptime_seconds {}",
            st.started.elapsed().as_secs_f64()
        )],
    );
    family(
        "dsml_inflight_connections",
        "gauge",
        "Connections being handled.",
        vec![format!(
            "dsml_inflight_connections {}",
            st.active.load(Ordering::Relaxed)
        )],
    );
    family(
        "dsml_refused_requests_total",
        "counter",
        "Requests refused by access control or rate limits.",
        [("denied", &st.denied), ("rate", &st.limited)]
            .iter()
            .map(|(why, n)| {
                let n = n.load(Ordering::Relaxed);
                format!("dsml_refused_requests_total{{reason=\"{why}\"}} {n}")
            })
            .collect(),
    );
    if !st.monitors.is_empty() {
        family(
            "dsml_extraction_alerts_total",
            "counter",
            "Clients suspected of copying a model.",
            st.monitors
                .iter()
                .map(|(name, m)| {
                    let n = m.alerts.load(Ordering::Relaxed);
                    format!(
                        "dsml_extraction_alerts_total{{model=\"{}\"}} {n}",
                        esc(name)
                    )
                })
                .collect(),
        );
    }
    let all: Vec<(&Endpoint, &Variant)> = eps
        .iter()
        .flat_map(|e| {
            e.variants
                .iter()
                .chain(e.shadow.iter())
                .map(move |v| (e.as_ref(), v))
        })
        .collect();
    let lbl =
        |e: &Endpoint, v: &Variant| format!("model=\"{}\",version=\"{}\"", esc(&e.name), v.version);
    let counter = |f: fn(&VariantStats) -> u64, metric: &str| -> Vec<String> {
        all.iter()
            .map(|(e, v)| format!("{metric}{{{}}} {}", lbl(e, v), f(&v.stats)))
            .collect()
    };
    family(
        "dsml_model_info",
        "gauge",
        "Deployed model versions.",
        all.iter()
            .map(|(e, v)| {
                let role = if e.shadow.as_ref().is_some_and(|s| std::ptr::eq(s, *v)) { "shadow" } else { "primary" };
                format!(
                    "dsml_model_info{{{},model_type=\"{}\",stage=\"{}\",role=\"{role}\",weight=\"{}\"}} 1",
                    lbl(e, v),
                    esc(&v.backend.model_name),
                    v.stage.as_str(),
                    v.weight
                )
            })
            .collect(),
    );
    family(
        "dsml_requests_total",
        "counter",
        "Prediction requests.",
        counter(
            |s| s.requests.load(Ordering::Relaxed),
            "dsml_requests_total",
        ),
    );
    family(
        "dsml_request_errors_total",
        "counter",
        "Failed prediction requests.",
        counter(
            |s| s.errors.load(Ordering::Relaxed),
            "dsml_request_errors_total",
        ),
    );
    family(
        "dsml_predicted_rows_total",
        "counter",
        "Rows predicted.",
        counter(
            |s| s.rows.load(Ordering::Relaxed),
            "dsml_predicted_rows_total",
        ),
    );
    family(
        "dsml_batches_total",
        "counter",
        "Model calls after micro-batching.",
        counter(|s| s.batches.load(Ordering::Relaxed), "dsml_batches_total"),
    );
    let mut hist = vec![];
    for (e, v) in &all {
        let l = lbl(e, v);
        for (i, b) in BUCKETS.iter().enumerate() {
            hist.push(format!(
                "dsml_request_duration_seconds_bucket{{{l},le=\"{b}\"}} {}",
                v.stats.buckets[i].load(Ordering::Relaxed)
            ));
        }
        let n = v.stats.requests.load(Ordering::Relaxed) - v.stats.errors.load(Ordering::Relaxed);
        hist.push(format!(
            "dsml_request_duration_seconds_bucket{{{l},le=\"+Inf\"}} {n}"
        ));
        hist.push(format!(
            "dsml_request_duration_seconds_sum{{{l}}} {}",
            v.stats.latency_micros.load(Ordering::Relaxed) as f64 / 1e6
        ));
        hist.push(format!("dsml_request_duration_seconds_count{{{l}}} {n}"));
    }
    family(
        "dsml_request_duration_seconds",
        "histogram",
        "Successful prediction latency.",
        hist,
    );
    let shadows: Vec<&Arc<Endpoint>> = eps.iter().filter(|e| e.shadow.is_some()).collect();
    if !shadows.is_empty() {
        let sl = |e: &Endpoint| {
            format!(
                "model=\"{}\",version=\"{}\"",
                esc(&e.name),
                e.shadow.as_ref().map_or(0, |s| s.version)
            )
        };
        family(
            "dsml_shadow_rows_total",
            "counter",
            "Rows compared between primary and shadow.",
            shadows
                .iter()
                .map(|e| {
                    format!(
                        "dsml_shadow_rows_total{{{}}} {}",
                        sl(e),
                        e.shadow_stats.rows.load(Ordering::Relaxed)
                    )
                })
                .collect(),
        );
        family(
            "dsml_shadow_mismatches_total",
            "counter",
            "Rows where the shadow disagreed with the primary.",
            shadows
                .iter()
                .map(|e| {
                    format!(
                        "dsml_shadow_mismatches_total{{{}}} {}",
                        sl(e),
                        e.shadow_stats.mismatches.load(Ordering::Relaxed)
                    )
                })
                .collect(),
        );
        family(
            "dsml_shadow_abs_diff_sum",
            "counter",
            "Sum of |primary - shadow| over compared rows.",
            shadows
                .iter()
                .map(|e| {
                    format!(
                        "dsml_shadow_abs_diff_sum{{{}}} {}",
                        sl(e),
                        e.shadow_stats.abs_diff_micros.load(Ordering::Relaxed) as f64 / 1e6
                    )
                })
                .collect(),
        );
        family(
            "dsml_shadow_errors_total",
            "counter",
            "Shadow predictions that failed.",
            shadows
                .iter()
                .map(|e| {
                    format!(
                        "dsml_shadow_errors_total{{{}}} {}",
                        sl(e),
                        e.shadow_stats.errors.load(Ordering::Relaxed)
                    )
                })
                .collect(),
        );
    }
    let mut psi = vec![];
    let mut drifted = vec![];
    for e in &eps {
        let d = e.drift();
        if let Some(fs) = d.get("features").and_then(Json::as_array) {
            for f in fs {
                let name = match f.get("feature") {
                    Some(Json::String(s)) => s.clone(),
                    _ => String::new(),
                };
                psi.push(format!(
                    "dsml_feature_drift_psi{{model=\"{}\",feature=\"{}\"}} {}",
                    esc(&e.name),
                    esc(&name),
                    f.get("psi").and_then(Json::as_f64).unwrap_or(f64::NAN)
                ));
            }
            drifted.push(format!(
                "dsml_drifted_features{{model=\"{}\"}} {}",
                esc(&e.name),
                d.get("drifted_features")
                    .and_then(Json::as_f64)
                    .unwrap_or(0.0)
            ));
        }
    }
    if !psi.is_empty() {
        family(
            "dsml_feature_drift_psi",
            "gauge",
            "Population stability index of recent traffic vs the reference data.",
            psi,
        );
        family(
            "dsml_drifted_features",
            "gauge",
            "Features flagged as drifted.",
            drifted,
        );
    }
    o
}
