//! Access control, rate limits, extraction monitoring, encryption at rest and slow clients, over real
//! sockets.

use dsml::backend::{MLBackend, RustBackend};
use dsml_core::json::Json;
use dsml_core::{Matrix, Params};
use dsml_security::apikeys::{KeyFile, KeySpec, KeyStore, Scope};
use dsml_security::envelope::{is_encrypted, LocalKey};
use dsml_security::extraction::ExtractionConfig;
use dsml_serve::{Deployment, ModelRegistry, Policy, ServeConfig, Server, Stage};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("dsml-serve-sec-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A registry with the models `a` and `b` in production.
fn registry(dir: &std::path::Path, keys: Option<Arc<LocalKey>>) -> PathBuf {
    let x = Matrix::from_fn(80, 2, |i, j| ((i * (j + 1)) % 80) as f64);
    let y: Vec<f64> = (0..80).map(|i| f64::from(i > 40)).collect();
    let mut m = RustBackend::new("LogisticRegression", &Params::new()).unwrap();
    m.fit(&x, &y).unwrap();
    let file = dir.join("m.dsmf");
    m.save(&file, None).unwrap();
    let root = dir.join("reg");
    let policy = Policy {
        required_approvals: 0,
        ..Policy::default()
    };
    let mut reg = ModelRegistry::init(&root, policy).unwrap();
    if let Some(k) = keys {
        reg = reg.with_keys(k);
    }
    for name in ["a", "b"] {
        reg.register(name, &file, Some(&x), None, "ann", "")
            .unwrap();
        reg.transition(name, 1, Stage::Production, "bob").unwrap();
    }
    root
}

struct Running {
    addr: SocketAddr,
    stop: Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}
impl Drop for Running {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
fn start(root: &std::path::Path, cfg: ServeConfig) -> Running {
    let d = vec![Deployment::production("a"), Deployment::production("b")];
    let server = Server::new(root, d, cfg).unwrap();
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    Running {
        addr: l.local_addr().unwrap(),
        stop: server.shutdown_flag(),
        thread: Some(std::thread::spawn(move || server.serve(l).unwrap())),
    }
}
impl Running {
    fn call(&self, method: &str, path: &str, body: &str, key: &str) -> (u16, String) {
        let mut s = TcpStream::connect(self.addr).unwrap();
        write!(
            s,
            "{method} {path} HTTP/1.1\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        (out[9..12].parse().unwrap(), out)
    }
    fn predict(&self, model: &str, from: usize, rows: usize, key: &str) -> u16 {
        let rows: Vec<Json> = (from..from + rows)
            .map(|i| Json::from(vec![i as f64, 1.0]))
            .collect();
        let body = Json::object().with("instances", rows).to_string_compact();
        self.call("POST", &format!("/v1/models/{model}/predict"), &body, key)
            .0
    }
}

#[test]
fn keys_are_limited_to_scopes_models_and_rates() {
    let dir = tmp("keys");
    let root = registry(&dir, None);
    let file = dir.join("keys.json");
    let mut store = KeyStore::new();
    let mut app = KeySpec::new("app");
    app.models = vec!["a".into()];
    app.rows_per_sec = 0.5; // a burst of 5 rows
    let (id, app) = store.issue(&app).unwrap();
    let mut ops = KeySpec::new("ops");
    ops.scopes = vec![Scope::Read, Scope::Admin];
    let ops = store.issue(&ops).unwrap().1;
    let mut watcher = KeySpec::new("watcher");
    watcher.scopes = vec![Scope::Read];
    watcher.models = vec!["b".into()];
    let watcher = store.issue(&watcher).unwrap().1;
    store.save(&file).unwrap();
    let cfg = ServeConfig {
        api_keys: Some(Arc::new(KeyFile::open(&file).unwrap())),
        ..ServeConfig::default()
    };
    let s = start(&root, cfg);
    assert_eq!(s.call("GET", "/healthz", "", "").0, 200);
    assert_eq!(s.predict("a", 0, 1, "nonsense"), 401);
    assert_eq!(s.predict("a", 0, 3, &app), 200);
    assert_eq!(s.predict("b", 0, 1, &app), 403);
    assert_eq!(s.call("GET", "/metrics", "", &app).0, 403);
    assert_eq!(s.call("POST", "/v1/admin/shutdown", "", &app).0, 403);
    assert_eq!(s.predict("a", 0, 3, &app), 429, "burst used up");
    assert_eq!(s.predict("a", 0, 6, &app), 413, "never possible");
    assert_eq!(s.predict("a", 0, 1, &ops), 403);
    assert_eq!(s.call("POST", "/v1/models/a/reload", "", &ops).0, 200);
    let m = s.call("GET", "/metrics", "", &ops).1;
    assert!(
        m.contains("refused_requests_total{reason=\"rate\"} 1"),
        "{m}"
    );
    // a key for one model sees that model only
    let list = s.call("GET", "/v1/models", "", &watcher).1;
    assert!(
        list.contains("\"model\":\"b\"") && !list.contains("\"model\":\"a\""),
        "{list}"
    );
    assert_eq!(s.call("GET", "/v1/models/a/drift", "", &watcher).0, 403);
    assert_eq!(s.call("GET", "/metrics", "", &watcher).0, 403);
    // revocation reaches the running server
    store.revoke(&id.id);
    store.save(&file).unwrap();
    assert_eq!(s.predict("a", 0, 1, &app), 401);
    drop(s);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn copying_a_model_is_noticed_and_stopped() {
    let dir = tmp("copy");
    let root = registry(&dir, None);
    let cfg = ServeConfig {
        token: Some("0123456789abcdef".into()),
        extraction: Some(ExtractionConfig {
            max_distinct_rows: 500,
            max_boundary_share: 1.0,
            ..ExtractionConfig::default()
        }),
        block_extraction: true,
        rows_per_sec: 200.0,
        ..ServeConfig::default()
    };
    let s = start(&root, cfg);
    let t = "0123456789abcdef";
    for _ in 0..3 {
        assert_eq!(s.predict("a", 0, 100, t), 200, "repeated rows are fine");
    }
    assert_eq!(
        s.predict("a", 1000, 600, t),
        200,
        "the alert comes with this one"
    );
    assert_eq!(s.predict("a", 5000, 1, t), 429);
    assert_eq!(s.predict("b", 0, 1, t), 200, "other models are unaffected");
    let m = s.call("GET", "/metrics", "", t).1;
    assert!(m.contains("extraction_alerts_total{model=\"a\"} 1"), "{m}");
    assert!(m.contains("extraction_alerts_total{model=\"b\"} 0"), "{m}");
    drop(s);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn encrypted_registry() {
    let dir = tmp("enc");
    let key = Arc::new(LocalKey::new("k", [7; 32]));
    let root = registry(&dir, Some(key.clone()));
    for f in ["model.dsmf", "reference.npy"] {
        let bytes = std::fs::read(root.join("a/v1").join(f)).unwrap();
        assert!(is_encrypted(&bytes), "{f}");
    }
    let d = || vec![Deployment::production("a")];
    assert!(Server::new(&root, d(), ServeConfig::default()).is_err());
    let with = |k: LocalKey| ServeConfig {
        model_keys: Some(Arc::new(k)),
        ..ServeConfig::default()
    };
    assert!(Server::new(&root, d(), with(LocalKey::new("k", [8; 32]))).is_err());
    let s = start(&root, with(LocalKey::new("k", [7; 32])));
    assert_eq!(s.predict("a", 0, 2, ""), 200);
    // without any authentication, this machine may administer the server
    assert_eq!(s.call("POST", "/v1/models/a/reload", "", "").0, 200);
    drop(s);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_dripping_client_is_cut_off() {
    let dir = tmp("slow");
    let root = registry(&dir, None);
    let cfg = ServeConfig {
        request_timeout: Duration::from_millis(600),
        ..ServeConfig::default()
    };
    let s = start(&root, cfg);
    let mut c = TcpStream::connect(s.addr).unwrap();
    let t = Instant::now();
    c.write_all(b"GET /healthz HTTP/1.1\r\nX: ").unwrap();
    // every byte arrives well within the limit for one read
    while t.elapsed() < Duration::from_secs(5) && c.write_all(b"a").is_ok() {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    assert_eq!(s.call("GET", "/healthz", "", "").0, 200);
    drop(s);
    let _ = std::fs::remove_dir_all(&dir);
}
