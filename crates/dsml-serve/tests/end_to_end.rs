//! Registry governance and the HTTP server, end to end over real sockets.

use dsml::backend::{MLBackend, RustBackend};
use dsml_core::json::Json;
use dsml_core::{Matrix, Params};
use dsml_security::Signer;
use dsml_serve::{Deployment, ModelRegistry, Policy, ServeConfig, Server, Stage};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("dsml-serve-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// y = slope * x0 + x1, saved with feature names.
fn train(dir: &Path, file: &str, slope: f64, signer: Option<&Signer>) -> PathBuf {
    let x = Matrix::from_fn(60, 2, |i, j| if j == 0 { i as f64 } else { (i % 7) as f64 });
    let y: Vec<f64> = (0..60).map(|i| slope * i as f64 + (i % 7) as f64).collect();
    let mut b = RustBackend::new("LinearRegression", &Params::new()).unwrap();
    b.fit(&x, &y).unwrap();
    b.feature_names = Some(vec!["a".into(), "b".into()]);
    let p = dir.join(file);
    b.save(&p, signer).unwrap();
    p
}

fn call(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: &str,
    token: Option<&str>,
    extra: &str,
) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let auth = token
        .map(|t| format!("Authorization: Bearer {t}\r\n"))
        .unwrap_or_default();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: x\r\n{auth}{extra}Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    let status = out[9..12].parse().unwrap();
    let body = out
        .split_once("\r\n\r\n")
        .map(|x| x.1.to_string())
        .unwrap_or_default();
    (status, body)
}

#[test]
fn registry_enforces_approvals_separation_of_duties_and_rollback() {
    let dir = tmp("gov");
    let root = dir.join("reg");
    let reg = ModelRegistry::init(
        &root,
        Policy {
            required_approvals: 2,
            ..Policy::default()
        },
    )
    .unwrap();
    assert!(
        ModelRegistry::init(&root, Policy::default()).is_err(),
        "init twice must fail"
    );
    let a1 = train(&dir, "m1.dsmf", 2.0, None);
    let v1 = reg
        .register("price", &a1, None, None, "alice", "first")
        .unwrap();
    assert_eq!(v1, 1);
    assert!(
        reg.register("../evil", &a1, None, None, "alice", "")
            .is_err(),
        "path traversal in name"
    );
    // production needs two approvals, and alice cannot approve her own model
    assert!(reg
        .transition("price", 1, Stage::Production, "alice")
        .is_err());
    assert!(reg.approve("price", 1, "alice", "").is_err());
    reg.approve("price", 1, "bob", "metrics ok").unwrap();
    assert!(
        reg.approve("price", 1, "bob", "again").is_err(),
        "duplicate approval"
    );
    assert!(
        reg.transition("price", 1, Stage::Production, "bob")
            .is_err(),
        "one approval is not enough"
    );
    reg.approve("price", 1, "carol", "").unwrap();
    reg.transition("price", 1, Stage::Production, "carol")
        .unwrap();
    // v2 replaces v1; v1 is archived; rollback restores v1
    let v2 = reg
        .register(
            "price",
            &train(&dir, "m2.dsmf", 3.0, None),
            None,
            None,
            "alice",
            "",
        )
        .unwrap();
    reg.approve("price", v2, "bob", "").unwrap();
    reg.approve("price", v2, "carol", "").unwrap();
    reg.transition("price", v2, Stage::Production, "bob")
        .unwrap();
    assert_eq!(reg.version("price", 1).unwrap().stage, Stage::Archived);
    assert_eq!(reg.rollback("price", "oncall").unwrap(), 1);
    assert_eq!(reg.production("price").unwrap().unwrap().version, 1);
    assert_eq!(reg.version("price", 2).unwrap().stage, Stage::Archived);
    let actions: Vec<String> = reg
        .history("price")
        .unwrap()
        .into_iter()
        .map(|e| e.action)
        .collect();
    assert_eq!(actions.last().unwrap(), "rollback");
    assert_eq!(actions.iter().filter(|a| *a == "approve").count(), 4);
    // the index survives a reopen
    let again = ModelRegistry::open(&root).unwrap();
    assert_eq!(again.versions("price").unwrap().len(), 2);
    // tampering with a stored artifact is detected through the pinned SHA-256
    let p = again.artifact_path("price", 1);
    let mut bytes = std::fs::read(&p).unwrap();
    let n = bytes.len();
    bytes[n / 2] ^= 1;
    std::fs::write(&p, bytes).unwrap();
    let e = again
        .load("price", 1, None)
        .err()
        .expect("tampered artifact must not load");
    assert!(e.to_string().contains("SHA-256"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn signature_policy_rejects_unsigned_and_wrongly_signed_models() {
    let dir = tmp("sig");
    let root = dir.join("reg");
    let reg = ModelRegistry::init(
        &root,
        Policy {
            require_signature: true,
            ..Policy::default()
        },
    )
    .unwrap();
    let key = Signer::ed25519("k1", &[7u8; 32]).unwrap();
    let other = Signer::ed25519("k1", &[8u8; 32]).unwrap();
    let signed = train(&dir, "s.dsmf", 2.0, Some(&key));
    assert!(
        reg.register("m", &signed, None, None, "alice", "").is_err(),
        "unsigned registration under signature policy"
    );
    assert!(
        reg.register("m", &signed, None, Some(&other), "alice", "")
            .is_err(),
        "wrong key"
    );
    assert_eq!(
        reg.register("m", &signed, None, Some(&key), "alice", "")
            .unwrap(),
        1
    );
    assert!(
        reg.load("m", 1, None).is_err(),
        "load without verification under signature policy"
    );
    assert!(reg.load("m", 1, Some(&key)).is_ok());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn server_predicts_batches_splits_shadows_monitors_drift_and_reloads() {
    let dir = tmp("srv");
    let root = dir.join("reg");
    let reg = ModelRegistry::init(
        &root,
        Policy {
            required_approvals: 1,
            ..Policy::default()
        },
    )
    .unwrap();
    let reference = Matrix::from_fn(400, 2, |i, j| {
        if j == 0 {
            (i % 60) as f64
        } else {
            (i % 7) as f64
        }
    });
    reg.register(
        "price",
        &train(&dir, "m1.dsmf", 2.0, None),
        Some(&reference),
        None,
        "alice",
        "",
    )
    .unwrap();
    reg.register(
        "price",
        &train(&dir, "m2.dsmf", 3.0, None),
        Some(&reference),
        None,
        "alice",
        "",
    )
    .unwrap();
    reg.approve("price", 1, "bob", "").unwrap();
    reg.transition("price", 1, Stage::Production, "bob")
        .unwrap();

    let token = "test-token-0123456789";
    let mut d = Deployment::parse_split("price=1:50,2:50").unwrap();
    d.shadow = Some(2);
    let cfg = ServeConfig {
        token: Some(token.into()),
        max_rows: 1000,
        ..ServeConfig::default()
    };
    let server = Server::new(&root, vec![d], cfg).unwrap();
    let stop = server.shutdown_flag();
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let h = std::thread::spawn(move || server.serve(l));
    let t = Some(token);

    // health is public; everything else needs the token
    assert_eq!(call(addr, "GET", "/healthz", "", None, "").0, 200);
    assert_eq!(call(addr, "GET", "/readyz", "", None, "").0, 200);
    assert_eq!(call(addr, "GET", "/v1/models", "", None, "").0, 401);
    assert_eq!(
        call(
            addr,
            "GET",
            "/v1/models",
            "",
            Some("wrong-token-xxxxxxxx"),
            ""
        )
        .0,
        401
    );
    let (s, models) = call(addr, "GET", "/v1/models", "", t, "");
    assert_eq!(s, 200);
    assert!(models.contains("\"shadow\""), "{models}");

    // row and column inputs give the same answer; sticky key pins the variant
    let key = "X-Variant-Key: customer-42\r\n";
    let (s, r1) = call(
        addr,
        "POST",
        "/v1/models/price/predict",
        r#"{"instances": [[10, 3], [20, 0]]}"#,
        t,
        key,
    );
    assert_eq!(s, 200, "{r1}");
    let (_, r2) = call(
        addr,
        "POST",
        "/v1/models/price/predict",
        r#"{"inputs": {"a": [10, 20], "b": [3, 0]}}"#,
        t,
        key,
    );
    let j1 = Json::parse(&r1).unwrap();
    let j2 = Json::parse(&r2).unwrap();
    assert_eq!(j1.get("version"), j2.get("version"));
    let p: Vec<f64> = j1.req_vec_f64("predictions").unwrap();
    let slope = if j1.req_f64("version").unwrap() == 1.0 {
        2.0
    } else {
        3.0
    };
    assert!(
        (p[0] - (slope * 10.0 + 3.0)).abs() < 1e-6 && (p[1] - slope * 20.0).abs() < 1e-6,
        "{p:?}"
    );

    // bad inputs are client errors, not crashes
    assert_eq!(
        call(addr, "POST", "/v1/models/price/predict", "not json", t, "").0,
        400
    );
    assert_eq!(
        call(
            addr,
            "POST",
            "/v1/models/price/predict",
            r#"{"instances": [["x"]]}"#,
            t,
            ""
        )
        .0,
        400
    );
    assert_eq!(
        call(
            addr,
            "POST",
            "/v1/models/price/predict",
            r#"{"inputs": {"a": [1]}}"#,
            t,
            ""
        )
        .0,
        400
    );
    assert_eq!(
        call(
            addr,
            "POST",
            "/v1/models/price/predict",
            r#"{"instances": [[1, 2, 3]]}"#,
            t,
            ""
        )
        .0,
        422
    );
    assert_eq!(
        call(addr, "POST", "/v1/models/nope/predict", "{}", t, "").0,
        404
    );
    let big = format!("{{\"instances\": [{}]}}", vec!["[1,2]"; 1001].join(","));
    assert_eq!(
        call(addr, "POST", "/v1/models/price/predict", &big, t, "").0,
        400
    );

    // concurrent load: all succeed, both variants get traffic, batching merges requests
    let threads: Vec<_> = (0..16)
        .map(|i| {
            std::thread::spawn(move || {
                for k in 0..8 {
                    let body = format!("{{\"instances\": [[{}, {}]]}}", (i * 8 + k) % 60, k % 7);
                    let (s, b) = call(
                        addr,
                        "POST",
                        "/v1/models/price/predict",
                        &body,
                        Some("test-token-0123456789"),
                        "",
                    );
                    assert_eq!(s, 200, "{b}");
                }
            })
        })
        .collect();
    for th in threads {
        th.join().unwrap();
    }
    std::thread::sleep(std::time::Duration::from_millis(200)); // let shadow comparisons land
    let (s, m) = call(addr, "GET", "/metrics", "", t, "");
    assert_eq!(s, 200);
    let metric = |needle: &str| -> f64 {
        m.lines()
            .find(|l| l.starts_with(needle))
            .and_then(|l| l.rsplit(' ').next())
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| panic!("{needle} missing in\n{m}"))
    };
    let r1 = metric("dsml_requests_total{model=\"price\",version=\"1\"}");
    let r2 = metric("dsml_requests_total{model=\"price\",version=\"2\"}");
    assert!(r1 >= 30.0 && r2 >= 30.0, "split 50/50 but got {r1}/{r2}");
    assert!(metric("dsml_shadow_rows_total") >= 130.0);
    assert!(
        metric("dsml_shadow_mismatches_total") > 0.0,
        "shadow v2 differs from v1 on most rows"
    );
    assert!(m.contains("dsml_request_duration_seconds_bucket"));
    assert!(
        m.contains("dsml_feature_drift_psi{model=\"price\",feature=\"a\"}"),
        "{m}"
    );

    // drift: traffic so far resembles the reference; a shifted stream is flagged
    let (_, dj) = call(addr, "GET", "/v1/models/price/drift", "", t, "");
    let dj = Json::parse(&dj).unwrap();
    assert_eq!(
        dj.req_str("status").unwrap(),
        "ok",
        "{}",
        dj.to_string_compact()
    );
    let shifted = format!(
        "{{\"instances\": [{}]}}",
        (0..500)
            .map(|i| format!("[{}, 3]", 500 + i))
            .collect::<Vec<_>>()
            .join(",")
    );
    assert_eq!(
        call(addr, "POST", "/v1/models/price/predict", &shifted, t, "").0,
        200
    );
    let (_, dj) = call(addr, "GET", "/v1/models/price/drift", "", t, "");
    let dj = Json::parse(&dj).unwrap();
    assert_eq!(
        dj.req_str("status").unwrap(),
        "drift",
        "{}",
        dj.to_string_compact()
    );

    // hot reload keeps serving
    let (s, body) = call(addr, "POST", "/v1/models/price/reload", "", t, "");
    assert_eq!(s, 200, "{body}");
    assert_eq!(
        call(
            addr,
            "POST",
            "/v1/models/price/predict",
            r#"{"instances": [[1, 1]]}"#,
            t,
            ""
        )
        .0,
        200
    );

    // graceful shutdown
    assert_eq!(call(addr, "POST", "/v1/admin/shutdown", "", t, "").0, 200);
    h.join().unwrap().unwrap();
    assert!(stop.load(std::sync::atomic::Ordering::SeqCst));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn production_deployment_follows_promotion_and_rollback_on_reload() {
    let dir = tmp("reload");
    let root = dir.join("reg");
    let reg = ModelRegistry::init(
        &root,
        Policy {
            required_approvals: 0,
            ..Policy::default()
        },
    )
    .unwrap();
    reg.register(
        "m",
        &train(&dir, "a.dsmf", 2.0, None),
        None,
        None,
        "alice",
        "",
    )
    .unwrap();
    reg.register(
        "m",
        &train(&dir, "b.dsmf", 3.0, None),
        None,
        None,
        "alice",
        "",
    )
    .unwrap();
    reg.transition("m", 1, Stage::Production, "alice").unwrap();
    let server = Server::new(
        &root,
        vec![Deployment::production("m")],
        ServeConfig::default(),
    )
    .unwrap();
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    let h = std::thread::spawn(move || server.serve(l));
    let version = || {
        let (_, b) = call(
            addr,
            "POST",
            "/v1/models/m/predict",
            r#"{"instances": [[1, 0]]}"#,
            None,
            "",
        );
        Json::parse(&b).unwrap().req_f64("version").unwrap()
    };
    assert_eq!(version(), 1.0);
    reg.transition("m", 2, Stage::Production, "alice").unwrap();
    assert_eq!(version(), 1.0, "no change until reload");
    assert_eq!(
        call(addr, "POST", "/v1/models/m/reload", "", None, "").0,
        200
    );
    assert_eq!(version(), 2.0);
    reg.rollback("m", "oncall").unwrap();
    call(addr, "POST", "/v1/models/m/reload", "", None, "");
    assert_eq!(version(), 1.0);
    call(addr, "POST", "/v1/admin/shutdown", "", None, "");
    h.join().unwrap().unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}
