//! `dsml` command-line interface. Every command prints one JSON document on stdout
//! (errors: `{"ok": false, "error": ...}` and exit code 1), so MLPilot and other tools can drive it.
//!
//! ```text
//! dsml info
//! dsml models
//! dsml train       --config mlpilot.yaml
//! dsml fit         --model NAME [--params JSON] --train CSV --target COL --out MODEL.dsmf [--sign]
//! dsml predict     --artifact MODEL.dsmf --data CSV [--proba] [--verify]
//! dsml fit-predict --model NAME [--params JSON] --train CSV --target COL --test CSV [--proba]
//! dsml export-onnx --artifact MODEL.dsmf --out MODEL.onnx [--verify]
//! dsml validate-config --config mlpilot.yaml
//! dsml keygen      --out publisher.seed        (Ed25519; prints the public key)
//! dsml sbom        --lock Cargo.lock [--format cyclonedx|spdx] [--name dsml] [--version 0.1.0]
//! dsml gym-serve   [--host 127.0.0.1] [--port 5000] [--token-env VAR] [--max-instances 64]
//! ```
//!
//! `gym-serve` runs the Gym-compatible environment server (`dsml_rl::gym_server`). It prints
//! `{"ok": true, "listening": "HOST:PORT"}` as soon as it is listening (port 0 picks a free
//! port), then serves until `POST /v1/shutdown/`. With `--token-env VAR` every request must
//! send `Authorization: Bearer $VAR`. Binding a non-loopback host requires a token.
//!
//! Signing keys come from the environment (key id: `DSML_KEY_ID`, default `dsml-cli`):
//! * `DSML_ED25519_SEED_FILE`: a file holding a 64-hex-character Ed25519 seed (signs and verifies);
//! * `DSML_ED25519_PUBLIC`: a 64-hex-character Ed25519 public key (verify only);
//! * `DSML_SIGNING_KEY`: a shared HMAC-SHA256 secret of at least 32 bytes.

use dsml::backend::{MLBackend, RustBackend};
use dsml::config::{BackendKind, MlPilotConfig};
use dsml_core::json::Json;
use dsml_core::{DsmlError, Matrix, ParamValue, Params, Result};
use dsml_data::csv::{read_csv, CsvOptions};
use dsml_data::frame::DataFrame;
use dsml_security::Signer;
use std::collections::BTreeMap;
use std::path::Path;

/// Options that never take a value. A value after one of them is an error rather than being
/// swallowed, so `--verify key.seed` cannot silently turn signature verification off.
const BOOL_FLAGS: [&str; 3] = ["sign", "verify", "proba"];

fn args_map(args: &[String]) -> Result<(BTreeMap<String, String>, Vec<String>)> {
    let mut kv = BTreeMap::new();
    let mut flags = vec![];
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let key = a
            .strip_prefix("--")
            .ok_or_else(|| DsmlError::invalid(format!("unexpected argument '{a}'")))?;
        if BOOL_FLAGS.contains(&key) {
            if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                return Err(DsmlError::invalid(format!(
                    "--{key} takes no value (got '{}'); signing keys come from the environment",
                    args[i + 1]
                )));
            }
            flags.push(key.to_string());
            i += 1;
        } else if i + 1 < args.len() && !args[i + 1].starts_with("--") {
            kv.insert(key.to_string(), args[i + 1].clone());
            i += 2;
        } else {
            flags.push(key.to_string());
            i += 1;
        }
    }
    Ok((kv, flags))
}

fn req<'a>(kv: &'a BTreeMap<String, String>, k: &str) -> Result<&'a str> {
    kv.get(k)
        .map(|s| s.as_str())
        .ok_or_else(|| DsmlError::invalid(format!("missing --{k}")))
}

fn signer() -> Result<Signer> {
    let id = std::env::var("DSML_KEY_ID").unwrap_or_else(|_| "dsml-cli".to_string());
    if let Ok(path) = std::env::var("DSML_ED25519_SEED_FILE") {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| DsmlError::security(format!("cannot read {path}: {e}")))?;
        let seed = Signer::parse_public_key(&text)
            .map_err(|_| DsmlError::security("the seed file must hold 64 hex characters"))?;
        return Signer::ed25519(&id, &seed);
    }
    if let Ok(pk) = std::env::var("DSML_ED25519_PUBLIC") {
        return Signer::ed25519_verifier(&id, &Signer::parse_public_key(&pk)?);
    }
    let key = std::env::var("DSML_SIGNING_KEY").map_err(|_| {
        DsmlError::security(
            "no signing key: set DSML_ED25519_SEED_FILE, DSML_ED25519_PUBLIC or DSML_SIGNING_KEY",
        )
    })?;
    Signer::new(&id, key.as_bytes())
}

fn parse_params(s: Option<&String>) -> Result<Params> {
    let mut p = Params::new();
    if let Some(s) = s {
        let j = Json::parse(s)?;
        let obj = j
            .as_object()
            .ok_or_else(|| DsmlError::invalid("--params must be a JSON object"))?;
        for (k, v) in obj {
            let pv = match v {
                Json::Null => ParamValue::None,
                Json::Bool(b) => ParamValue::Bool(*b),
                Json::Number(n) if n.fract() == 0.0 && n.abs() < 9e15 => ParamValue::Int(*n as i64),
                Json::Number(n) => ParamValue::Float(*n),
                Json::String(s) => ParamValue::Str(s.clone()),
                _ => return Err(DsmlError::invalid(format!("param '{k}' must be a scalar"))),
            };
            p.insert(k.clone(), pv);
        }
    }
    Ok(p)
}

/// Numeric feature matrix + names; categorical columns are reported, not silently used.
fn features(
    df: &DataFrame,
    wanted: Option<&[String]>,
) -> Result<(Matrix, Vec<String>, Vec<String>)> {
    let names: Vec<String> = match wanted {
        Some(w) => w.to_vec(),
        None => df
            .names()
            .iter()
            .zip(df.columns())
            .filter(|(_, c)| c.is_numeric())
            .map(|(n, _)| n.clone())
            .collect(),
    };
    let dropped: Vec<String> = df
        .names()
        .iter()
        .zip(df.columns())
        .filter(|(n, c)| !c.is_numeric() && !names.contains(n))
        .map(|(n, _)| n.clone())
        .collect();
    let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    Ok((df.to_matrix(Some(&refs))?, names, dropped))
}

fn load_xy(
    path: &str,
    target: &str,
) -> Result<(
    Matrix,
    Vec<f64>,
    Vec<String>,
    Vec<String>,
    Option<Vec<String>>,
)> {
    let df = read_csv(path, &CsvOptions::default())?;
    let (xdf, y, classes) = df.split_target(target)?;
    let (x, names, dropped) = features(&xdf, None)?;
    Ok((x, y, names, dropped, classes))
}

/// Write a card: `.md` paths get Markdown, anything else JSON; without --out return the JSON.
fn write_card(out: Option<&String>, json: Json, markdown: String) -> Result<Json> {
    match out {
        Some(p) if p.ends_with(".md") && !markdown.is_empty() => {
            std::fs::write(p, markdown)?;
            Ok(Json::object().with("ok", true).with("out", p.as_str()))
        }
        Some(p) => {
            std::fs::write(p, json.to_string_compact())?;
            Ok(Json::object().with("ok", true).with("out", p.as_str()))
        }
        None => Ok(json),
    }
}

fn strs(v: &[String]) -> Json {
    Json::Array(v.iter().map(|s| Json::String(s.clone())).collect())
}
fn nums(v: &[f64]) -> Json {
    Json::Array(v.iter().map(|x| Json::Number(*x)).collect())
}
fn matrix_json(m: &Matrix) -> Json {
    Json::Array((0..m.nrows()).map(|r| nums(m.row(r))).collect())
}

fn run(args: &[String]) -> Result<Json> {
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("help");
    let (kv, flags) = args_map(&args[1.min(args.len())..])?;
    let has = |f: &str| flags.iter().any(|x| x == f);
    match cmd {
        "info" => Ok(Json::object().with("name", "dsml").with("version", dsml::VERSION).with("domains", strs(&dsml::domains().iter().map(|s| s.to_string()).collect::<Vec<_>>())).with("persistable", "all")),
        "models" => Ok(Json::Array(
            dsml::estimator_names().into_iter().map(|(n, c, r)| Json::object().with("name", n).with("classifier", c).with("regressor", r).with("persistable", true)).collect(),
        )),
        "keygen" => {
            let out = req(&kv, "out")?;
            if Path::new(out).exists() {
                return Err(DsmlError::invalid(format!("{out} already exists; refusing to overwrite a key")));
            }
            let seed = dsml_security::ed25519::generate_seed();
            std::fs::write(out, dsml_security::to_hex(&seed))?;
            let pk = dsml_security::ed25519::public_key(&seed);
            Ok(Json::object()
                .with("seed_file", out)
                .with("public_key", dsml_security::to_hex(&pk))
                .with("note", "keep the seed file secret; distribute the public key to verifiers"))
        }
        "sbom" => {
            use dsml_security::supply_chain::{parse_cargo_lock, sbom_json, spdx_json, utc_timestamp};
            let lock = std::fs::read_to_string(req(&kv, "lock")?)?;
            let comps = parse_cargo_lock(&lock);
            let name = kv.get("name").map(String::as_str).unwrap_or("dsml");
            let version = kv.get("version").map(String::as_str).unwrap_or(dsml::VERSION);
            match kv.get("format").map(String::as_str).unwrap_or("cyclonedx") {
                "cyclonedx" => Ok(sbom_json(&comps, name, version)),
                "spdx" => {
                    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
                    Ok(spdx_json(&comps, name, version, &utc_timestamp(now)))
                }
                f => Err(DsmlError::invalid(format!("unknown SBOM format `{f}` (cyclonedx | spdx)"))),
            }
        }
        "validate-config" => {
            let cfg = MlPilotConfig::from_yaml(&std::fs::read_to_string(req(&kv, "config")?)?)?;
            Ok(Json::object().with("project", cfg.project.as_str()).with("backend", if cfg.backend == BackendKind::Dsml { "dsml" } else { "sklearn" }).with("model", cfg.model.as_str()))
        }
        "train" => {
            let cfg_path = req(&kv, "config")?;
            let cfg = MlPilotConfig::from_yaml(&std::fs::read_to_string(cfg_path)?)?;
            if cfg.backend != BackendKind::Dsml {
                return Err(DsmlError::invalid("config selects the sklearn backend; run it through the Python MLPilot package"));
            }
            let base = Path::new(cfg_path).parent().unwrap_or(Path::new("."));
            let data = base.join(&cfg.data_path);
            let (x, y, names, dropped, classes) = load_xy(&data.to_string_lossy(), &cfg.target)?;
            let mut b = RustBackend::new(&cfg.model, &cfg.params)?;
            let clf = b.estimator().is_classifier();
            let scoring = cfg.scoring.clone().unwrap_or_else(|| if clf { "accuracy".into() } else { "r2".into() });
            let scores = if cfg.cv_folds >= 2 { b.evaluate(&x, &y, cfg.cv_folds, &scoring)? } else { vec![] };
            b.fit(&x, &y)?;
            b.feature_names = Some(names.clone());
            let mut out = Json::object().with("ok", true).with("project", cfg.project.as_str()).with("model", b.model_name.as_str()).with("n_samples", x.nrows() as f64).with("features", strs(&names)).with("dropped_categorical", strs(&dropped)).with("scoring", scoring.as_str()).with("cv_scores", nums(&scores));
            if !scores.is_empty() {
                out.insert("cv_mean", scores.iter().sum::<f64>() / scores.len() as f64);
            }
            if let Some(c) = classes {
                out.insert("classes", strs(&c));
            }
            if let Some(mp) = &cfg.model_path {
                let p = base.join(mp);
                if let Some(dir) = p.parent() {
                    std::fs::create_dir_all(dir)?;
                }
                let s = if cfg.sign { Some(signer()?) } else { None };
                b.save(&p, s.as_ref())?;
                out.insert("model_path", p.to_string_lossy().to_string());
                out.insert("signed", cfg.sign);
            }
            Ok(out)
        }
        "fit" => {
            let (x, y, names, dropped, classes) = load_xy(req(&kv, "train")?, req(&kv, "target")?)?;
            let mut b = RustBackend::new(req(&kv, "model")?, &parse_params(kv.get("params"))?)?;
            b.fit(&x, &y)?;
            b.feature_names = Some(names.clone());
            let s = if has("sign") { Some(signer()?) } else { None };
            let out = req(&kv, "out")?;
            b.save(Path::new(out), s.as_ref())?;
            let mut j = Json::object().with("ok", true).with("model", b.model_name.as_str()).with("artifact", out).with("signed", s.is_some()).with("features", strs(&names)).with("dropped_categorical", strs(&dropped));
            if let Some(c) = classes {
                j.insert("classes", strs(&c));
            }
            Ok(j)
        }
        "predict" => {
            let s = if has("verify") { Some(signer()?) } else { None };
            let b = RustBackend::load(Path::new(req(&kv, "artifact")?), s.as_ref())?;
            let df = read_csv(req(&kv, "data")?, &CsvOptions::default())?;
            let (x, _, _) = features(&df, b.feature_names.as_deref())?;
            let mut j = Json::object().with("ok", true).with("model", b.model_name.as_str()).with("predictions", nums(&b.predict(&x)?));
            if has("proba") {
                j.insert("proba", matrix_json(&b.predict_proba(&x)?));
            }
            Ok(j)
        }
        "export-onnx" => {
            let s = if has("verify") { Some(signer()?) } else { None };
            let b = RustBackend::load(Path::new(req(&kv, "artifact")?), s.as_ref())?;
            let bytes = dsml::onnx::export_onnx(b.estimator())?;
            let out = req(&kv, "out")?;
            std::fs::write(out, &bytes)?;
            Ok(Json::object().with("ok", true).with("model", b.model_name.as_str()).with("onnx", out).with("bytes", bytes.len() as f64))
        }
        "fit-predict" => {
            let (x, y, names, _, classes) = load_xy(req(&kv, "train")?, req(&kv, "target")?)?;
            let mut b = RustBackend::new(req(&kv, "model")?, &parse_params(kv.get("params"))?)?;
            b.fit(&x, &y)?;
            let df = read_csv(req(&kv, "test")?, &CsvOptions::default())?;
            let (xt, _, _) = features(&df, Some(&names))?;
            let mut j = Json::object().with("ok", true).with("model", b.model_name.as_str()).with("predictions", nums(&b.predict(&xt)?));
            if has("proba") {
                j.insert("proba", matrix_json(&b.predict_proba(&xt)?));
            }
            if let Some(c) = classes {
                j.insert("classes", strs(&c));
            }
            Ok(j)
        }
        "fit-stream" => {
            use dsml::stream::{Source, StreamConfig};
            let mut b = RustBackend::new(req(&kv, "model")?, &parse_params(kv.get("params"))?)?;
            let mut cfg = StreamConfig::new(req(&kv, "target")?);
            let num = |k: &str, d: usize| -> Result<usize> {
                kv.get(k).map(|v| v.parse().map_err(|_| DsmlError::invalid(format!("--{k} must be a number")))).transpose().map(|v| v.unwrap_or(d))
            };
            cfg.batch_rows = num("batch-rows", 10_000)?;
            cfg.epochs = num("epochs", 1)?;
            if let Some(sh) = kv.get("shard") {
                let (r, w) = sh.split_once('/').ok_or_else(|| DsmlError::invalid("--shard takes RANK/WORLD"))?;
                cfg.shard = Some((r.parse().map_err(|_| DsmlError::invalid("bad shard rank"))?, w.parse().map_err(|_| DsmlError::invalid("bad shard world"))?));
            }
            let report = b.fit_stream(&Source::from_path(req(&kv, "train")?), &cfg)?;
            let s = if has("sign") { Some(signer()?) } else { None };
            let out = req(&kv, "out")?;
            b.save(Path::new(out), s.as_ref())?;
            Ok(Json::object()
                .with("ok", true)
                .with("model", b.model_name.as_str())
                .with("artifact", out)
                .with("features", strs(&report.features))
                .with("batches", report.batches)
                .with("rows", report.rows)
                .with("epochs", report.epochs)
                .with("class_seed_rows", report.class_seed_rows))
        }
        "data-card" => {
            use dsml::governance::DataCard;
            let path = req(&kv, "data")?;
            let df = read_csv(path, &CsvOptions::default())?;
            let name = kv.get("name").map(String::as_str).unwrap_or(path);
            let mut card = DataCard::from_frame(name, path, &df, kv.get("target").map(String::as_str))?;
            for k in ["licence", "collection", "consent", "retention", "owner"] {
                if let Some(v) = kv.get(k) {
                    card = card.with_note(k, v);
                }
            }
            write_card(kv.get("out"), card.to_json(), card.to_markdown())
        }
        "model-card" => {
            use dsml::governance::{CardContext, ModelCard, ModelCardInput};
            let s = if has("verify") { Some(signer()?) } else { None };
            let art = req(&kv, "artifact")?;
            let b = RustBackend::load(Path::new(art), s.as_ref())?;
            let target = req(&kv, "target")?;
            let load = |path: &str| -> Result<(Matrix, Vec<f64>, Vec<String>, DataFrame)> {
                let df = read_csv(path, &CsvOptions::default())?;
                let (xdf, y, _) = df.split_target(target)?;
                let (x, names, _) = features(&xdf, b.feature_names.as_deref())?;
                Ok((x, y, names, df))
            };
            let (xe, ye, names, dfe) = load(req(&kv, "data")?)?;
            let (xt, yt) = match kv.get("train") {
                Some(t) => {
                    let (x, y, _, _) = load(t)?;
                    (x, y)
                }
                None => (xe.clone(), ye.clone()),
            };
            let mut sensitive = vec![];
            for col in kv.get("sensitive").map(|s| s.split(',').collect::<Vec<_>>()).unwrap_or_default() {
                let groups: Vec<String> = match dfe.column(col.trim())? {
                    dsml_data::Column::Categorical(v) => v.iter().map(|g| g.clone().unwrap_or_else(|| "(missing)".into())).collect(),
                    dsml_data::Column::Numeric(v) => v.iter().map(|g| g.to_string()).collect(),
                };
                sensitive.push((col.trim().to_string(), groups));
            }
            let text = |k: &str| kv.get(k).cloned().unwrap_or_default();
            let bytes = std::fs::read(art)?;
            let card = ModelCard::build(ModelCardInput {
                name: kv.get("name").map(String::as_str).unwrap_or(b.model_name.as_str()),
                model: b.estimator(),
                features: &names,
                x_train: &xt,
                y_train: &yt,
                x_eval: &xe,
                y_eval: &ye,
                sensitive: &sensitive,
                artifact: Some(&bytes),
                context: CardContext {
                    owner: text("owner"),
                    intended_use: text("intended-use"),
                    out_of_scope_use: text("out-of-scope"),
                    limitations: text("limitations"),
                    ethical_considerations: text("ethics"),
                    risk_level: text("risk-level"),
                },
                seed: kv.get("seed").and_then(|v| v.parse().ok()).unwrap_or(0),
            })?;
            write_card(kv.get("out"), card.to_json(), card.to_markdown())
        }
        "explain" => {
            let s = if has("verify") { Some(signer()?) } else { None };
            let b = RustBackend::load(Path::new(req(&kv, "artifact")?), s.as_ref())?;
            let df = read_csv(req(&kv, "data")?, &CsvOptions::default())?;
            let (x, names, _) = features(&df, b.feature_names.as_deref())?;
            let row: usize = kv.get("row").map(|r| r.parse()).transpose().map_err(|_| DsmlError::invalid("--row must be a row index"))?.unwrap_or(0);
            if row >= x.nrows() {
                return Err(DsmlError::invalid(format!("--row {row} is past the {} data rows", x.nrows())));
            }
            let bg_rows = x.nrows().min(200);
            let background = Matrix::from_fn(bg_rows, x.ncols(), |i, j| x.get(i * x.nrows() / bg_rows, j));
            let e = dsml::governance::explain_prediction(b.estimator(), &names, x.row(row), &background, 0)?;
            Ok(e.to_json().with("ok", true).with("row", row))
        }
        "manifest" => {
            let art = req(&kv, "artifact")?;
            let b = RustBackend::load(Path::new(art), None)?;
            let (x, y, _, _, _) = load_xy(req(&kv, "train")?, req(&kv, "target")?)?;
            let seed: u64 = kv.get("seed").and_then(|v| v.parse().ok()).unwrap_or(0);
            let m = dsml::governance::ReproManifest::record(b.estimator(), seed, &std::fs::read(art)?, &[("train", &x, Some(&y))]);
            write_card(kv.get("out"), m.to_json(), String::new())
        }
        "verify-manifest" => {
            let m = dsml::governance::ReproManifest::from_json(&Json::parse(&std::fs::read_to_string(req(&kv, "manifest")?)?)?)?;
            let (x, y, _, _, _) = load_xy(req(&kv, "train")?, req(&kv, "target")?)?;
            let problems = m.verify(&std::fs::read(req(&kv, "artifact")?)?, &[("train", &x, Some(&y))]);
            if problems.is_empty() {
                Ok(Json::object().with("ok", true).with("verified", true))
            } else {
                Err(DsmlError::security(format!("manifest mismatch: {}", problems.join("; "))))
            }
        }
        "gym-serve" => {
            let host = kv.get("host").map(|s| s.as_str()).unwrap_or("127.0.0.1");
            let port: u16 = kv.get("port").map(|p| p.parse()).transpose().map_err(|_| DsmlError::invalid("--port must be 0-65535"))?.unwrap_or(5000);
            let token = match kv.get("token-env") {
                Some(var) => Some(std::env::var(var).map_err(|_| DsmlError::invalid(format!("environment variable {var} is not set")))?),
                None => None,
            };
            if token.as_ref().is_some_and(|t| t.len() < 16) {
                return Err(DsmlError::security("the gym-serve token must be at least 16 characters"));
            }
            let listener = std::net::TcpListener::bind((host, port))?;
            let addr = listener.local_addr()?;
            if !addr.ip().is_loopback() && token.is_none() {
                return Err(DsmlError::security("binding a non-loopback address requires --token-env"));
            }
            let mut cfg = dsml::rl::gym_server::GymServerConfig { token, ..Default::default() };
            if let Some(m) = kv.get("max-instances") {
                cfg.max_instances = m.parse().map_err(|_| DsmlError::invalid("--max-instances must be a number"))?;
            }
            {
                use std::io::Write;
                println!("{}", Json::object().with("ok", true).with("listening", addr.to_string()).to_string_compact());
                let _ = std::io::stdout().flush();
            }
            dsml::rl::gym_server::serve(listener, cfg)?;
            Ok(Json::object().with("ok", true).with("stopped", true))
        }
        _ => Err(DsmlError::invalid("usage: dsml <info|models|train|fit|predict|fit-predict|export-onnx|validate-config|keygen|sbom|fit-stream|data-card|model-card|explain|manifest|verify-manifest|gym-serve> [--options]  (see crate docs)")),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(j) => println!("{}", j.to_string_compact()),
        Err(e) => {
            println!(
                "{}",
                Json::object()
                    .with("ok", false)
                    .with("error", e.to_string())
                    .to_string_compact()
            );
            std::process::exit(1);
        }
    }
}
