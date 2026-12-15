//! `dsml-serve`: model registry management and the inference server.
//!
//! ```text
//! dsml-serve registry init      --root DIR [--approvals N] [--require-signature] [--allow-self-approval]
//! dsml-serve registry register  --root DIR --name NAME --artifact FILE --by USER [--reference CSV|NPY] [--description TEXT] [--verify]
//! dsml-serve registry approve   --root DIR --name NAME --version N --by USER [--note TEXT]
//! dsml-serve registry promote   --root DIR --name NAME --version N --stage STAGE --by USER
//! dsml-serve registry rollback  --root DIR --name NAME --by USER
//! dsml-serve registry list      --root DIR [--name NAME]
//! dsml-serve registry history   --root DIR --name NAME
//! dsml-serve hub keygen  --seed-out FILE
//! dsml-serve hub publish --hub DIR --name NAME --artifact FILE [--card MD] --seed-file FILE [--key-id ID]
//! dsml-serve hub verify  --hub DIR --public-key HEX
//! dsml-serve hub pull    --hub DIR --name NAME [--version N] --public-key HEX --out FILE
//! dsml-serve serve --root DIR --model NAME [--model NAME ...] [--split NAME=V:W,V:W] [--shadow NAME=V]
//!                  [--host 0.0.0.0] [--port 8080] [--token-env VAR] [--verify] [--max-batch 256]
//!                  [--batch-wait-ms 2] [--max-rows 10000] [--access-log]
//! ```
//!
//! Keys for `--verify` come from the environment, like the `dsml` CLI: `DSML_ED25519_PUBLIC`
//! (hex public key), `DSML_ED25519_SEED_FILE` or `DSML_SIGNING_KEY` (HMAC), and `DSML_KEY_ID`.

use dsml_core::json::Json;
use dsml_core::{DsmlError, Matrix, Result};
use dsml_security::Signer;
use dsml_serve::registry::{event_json, version_json};
use dsml_serve::{Deployment, ModelRegistry, Policy, ServeConfig, Server, Stage};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

struct Args {
    kv: BTreeMap<String, Vec<String>>,
}

impl Args {
    fn parse(raw: &[String]) -> Result<Args> {
        let mut kv: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut i = 0;
        while i < raw.len() {
            let k = raw[i]
                .strip_prefix("--")
                .ok_or_else(|| DsmlError::invalid(format!("unexpected argument '{}'", raw[i])))?;
            let v = match raw.get(i + 1) {
                Some(v) if !v.starts_with("--") => {
                    i += 1;
                    v.clone()
                }
                _ => String::new(),
            };
            kv.entry(k.to_string()).or_default().push(v);
            i += 1;
        }
        Ok(Args { kv })
    }
    fn get(&self, k: &str) -> Option<&str> {
        self.kv.get(k).and_then(|v| v.last()).map(String::as_str)
    }
    fn req(&self, k: &str) -> Result<&str> {
        self.get(k)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| DsmlError::invalid(format!("--{k} is required")))
    }
    fn all(&self, k: &str) -> Vec<&str> {
        self.kv
            .get(k)
            .map(|v| v.iter().map(String::as_str).collect())
            .unwrap_or_default()
    }
    fn has(&self, k: &str) -> bool {
        self.kv.contains_key(k)
    }
    fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> Result<T> {
        match self.get(k) {
            None => Ok(default),
            Some(v) => v
                .parse()
                .map_err(|_| DsmlError::invalid(format!("--{k}: bad number '{v}'"))),
        }
    }
}

fn signer() -> Result<Signer> {
    let id = std::env::var("DSML_KEY_ID").unwrap_or_else(|_| "dsml-cli".to_string());
    if let Ok(pk) = std::env::var("DSML_ED25519_PUBLIC") {
        return Signer::ed25519_verifier(&id, &Signer::parse_public_key(&pk)?);
    }
    if let Ok(path) = std::env::var("DSML_ED25519_SEED_FILE") {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| DsmlError::security(format!("cannot read {path}: {e}")))?;
        return Signer::ed25519(&id, &Signer::parse_public_key(&text)?);
    }
    let key = std::env::var("DSML_SIGNING_KEY").map_err(|_| {
        DsmlError::security(
            "--verify needs DSML_ED25519_PUBLIC, DSML_ED25519_SEED_FILE or DSML_SIGNING_KEY",
        )
    })?;
    Signer::new(&id, key.as_bytes())
}

fn read_reference(path: &str) -> Result<Matrix> {
    if path.ends_with(".npy") {
        return dsml_serialization::npy::from_npy(&std::fs::read(path)?);
    }
    let df = dsml_data::read_csv(path, &dsml_data::CsvOptions::default())?;
    df.to_matrix(None)
}

fn registry_cmd(sub: &str, a: &Args) -> Result<Json> {
    let root = Path::new(a.req("root")?);
    let maybe_signer = || {
        if a.has("verify") {
            signer().map(Some)
        } else {
            Ok(None)
        }
    };
    match sub {
        "init" => {
            let policy = Policy {
                required_approvals: a.num("approvals", 1)?,
                require_signature: a.has("require-signature"),
                forbid_self_approval: !a.has("allow-self-approval"),
            };
            ModelRegistry::init(root, policy.clone())?;
            Ok(Json::object()
                .with("ok", true)
                .with("root", root.display().to_string())
                .with("required_approvals", policy.required_approvals)
                .with("require_signature", policy.require_signature))
        }
        "register" => {
            let reg = ModelRegistry::open(root)?;
            let reference = a.get("reference").map(read_reference).transpose()?;
            let s = maybe_signer()?;
            let name = a.req("name")?;
            let v = reg.register(
                name,
                Path::new(a.req("artifact")?),
                reference.as_ref(),
                s.as_ref(),
                a.req("by")?,
                a.get("description").unwrap_or(""),
            )?;
            Ok(version_json(&reg.version(name, v)?)
                .with("ok", true)
                .with("model", name))
        }
        "approve" => {
            let reg = ModelRegistry::open(root)?;
            let (name, v) = (a.req("name")?, a.num("version", 0u32)?);
            reg.approve(name, v, a.req("by")?, a.get("note").unwrap_or(""))?;
            Ok(version_json(&reg.version(name, v)?).with("ok", true))
        }
        "promote" => {
            let reg = ModelRegistry::open(root)?;
            let (name, v) = (a.req("name")?, a.num("version", 0u32)?);
            reg.transition(name, v, Stage::parse(a.req("stage")?)?, a.req("by")?)?;
            Ok(version_json(&reg.version(name, v)?).with("ok", true))
        }
        "rollback" => {
            let reg = ModelRegistry::open(root)?;
            let name = a.req("name")?;
            let v = reg.rollback(name, a.req("by")?)?;
            Ok(Json::object()
                .with("ok", true)
                .with("model", name)
                .with("production", v as usize))
        }
        "list" => {
            let reg = ModelRegistry::open(root)?;
            let names = match a.get("name") {
                Some(n) => vec![n.to_string()],
                None => reg.models()?,
            };
            let mut out = vec![];
            for n in names {
                out.push(
                    Json::object().with("model", n.as_str()).with(
                        "versions",
                        reg.versions(&n)?
                            .iter()
                            .map(version_json)
                            .collect::<Vec<Json>>(),
                    ),
                );
            }
            Ok(Json::Array(out))
        }
        "history" => {
            let reg = ModelRegistry::open(root)?;
            Ok(Json::Array(
                reg.history(a.req("name")?)?
                    .iter()
                    .map(event_json)
                    .collect(),
            ))
        }
        _ => Err(DsmlError::invalid(format!(
            "unknown registry command '{sub}'"
        ))),
    }
}

fn serve_cmd(a: &Args) -> Result<Json> {
    let root = Path::new(a.req("root")?);
    let mut deployments: Vec<Deployment> = a
        .all("model")
        .into_iter()
        .map(Deployment::production)
        .collect();
    for s in a.all("split") {
        let d = Deployment::parse_split(s)?;
        deployments.retain(|x| x.model != d.model);
        deployments.push(d);
    }
    for s in a.all("shadow") {
        let (name, v) = s
            .split_once('=')
            .ok_or_else(|| DsmlError::invalid("--shadow takes NAME=VERSION"))?;
        let v: u32 = v
            .trim_start_matches('v')
            .parse()
            .map_err(|_| DsmlError::invalid("--shadow: bad version"))?;
        match deployments.iter_mut().find(|d| d.model == name) {
            Some(d) => d.shadow = Some(v),
            None => {
                let mut d = Deployment::production(name);
                d.shadow = Some(v);
                deployments.push(d);
            }
        }
    }
    let token =
        match a.get("token-env") {
            Some(var) => Some(std::env::var(var).map_err(|_| {
                DsmlError::invalid(format!("environment variable {var} is not set"))
            })?),
            None => None,
        };
    if token.as_ref().is_some_and(|t| t.len() < 16) {
        return Err(DsmlError::security(
            "the API token must be at least 16 characters",
        ));
    }
    let cfg = ServeConfig {
        token,
        max_rows: a.num("max-rows", 10_000)?,
        max_batch_rows: a.num("max-batch", 256)?,
        batch_wait: Duration::from_millis(a.num("batch-wait-ms", 2)?),
        max_connections: a.num("max-connections", 256)?,
        signer: if a.has("verify") {
            Some(signer()?)
        } else {
            None
        },
        access_log: a.has("access-log"),
        ..ServeConfig::default()
    };
    let host = a.get("host").unwrap_or("127.0.0.1");
    let port: u16 = a.num("port", 8080)?;
    if cfg.token.is_none() && host != "127.0.0.1" && host != "localhost" {
        eprintln!("warning: serving on {host} without --token-env; anyone who can reach the port can use the models");
    }
    let server = Server::new(root, deployments, cfg)?;
    let listener = std::net::TcpListener::bind((host, port))
        .map_err(|e| DsmlError::Io(format!("cannot bind {host}:{port}: {e}")))?;
    eprintln!(
        "{}",
        Json::object()
            .with("event", "listening")
            .with(
                "address",
                listener
                    .local_addr()
                    .map(|a| a.to_string())
                    .unwrap_or_default()
            )
            .to_string_compact()
    );
    server.serve(listener)?;
    Ok(Json::object().with("ok", true).with("event", "stopped"))
}

fn hub_cmd(sub: &str, a: &Args) -> Result<Json> {
    use dsml_serve::hub;
    let entry = |e: &hub::HubEntry| {
        Json::object()
            .with("name", e.name.as_str())
            .with("version", e.version as f64)
            .with("sha256", e.sha256.as_str())
            .with("size", e.size as f64)
            .with("model_type", e.model_type.as_str())
    };
    match sub {
        "keygen" => {
            let out = Path::new(a.req("seed-out")?);
            if out.exists() {
                return Err(DsmlError::invalid(format!(
                    "{} already exists; refusing to overwrite a key",
                    out.display()
                )));
            }
            let (seed, public) = hub::keygen();
            std::fs::write(out, &seed)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(out, std::fs::Permissions::from_mode(0o600))?;
            }
            Ok(Json::object()
                .with("ok", true)
                .with("public_key", public)
                .with("seed_file", out.display().to_string()))
        }
        "publish" => {
            let seed = hub::parse_key(&std::fs::read_to_string(a.req("seed-file")?)?)?;
            let e = hub::publish(
                Path::new(a.req("hub")?),
                a.req("name")?,
                Path::new(a.req("artifact")?),
                a.get("card").map(Path::new),
                &seed,
                a.get("key-id").unwrap_or("hub"),
            )?;
            Ok(entry(&e).with("ok", true))
        }
        "verify" => {
            let all = hub::verify(
                Path::new(a.req("hub")?),
                &hub::parse_key(a.req("public-key")?)?,
            )?;
            Ok(Json::object()
                .with("ok", true)
                .with("models", Json::Array(all.iter().map(entry).collect())))
        }
        "pull" => {
            let version = a
                .get("version")
                .map(|v| {
                    v.parse::<u32>()
                        .map_err(|_| DsmlError::invalid("--version must be a number"))
                })
                .transpose()?;
            let e = hub::pull(
                Path::new(a.req("hub")?),
                a.req("name")?,
                version,
                &hub::parse_key(a.req("public-key")?)?,
                Path::new(a.req("out")?),
            )?;
            Ok(entry(&e).with("ok", true).with("out", a.req("out")?))
        }
        other => Err(DsmlError::invalid(format!("unknown hub command '{other}'"))),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("registry") if args.len() >= 2 => {
            Args::parse(&args[2..]).and_then(|a| registry_cmd(&args[1], &a))
        }
        Some("hub") if args.len() >= 2 => {
            Args::parse(&args[2..]).and_then(|a| hub_cmd(&args[1], &a))
        }
        Some("serve") => Args::parse(&args[1..]).and_then(|a| serve_cmd(&a)),
        Some("--version") => Ok(Json::object().with("dsml-serve", dsml::VERSION)),
        _ => {
            eprintln!("usage: dsml-serve registry <init|register|approve|promote|rollback|list|history> ... | dsml-serve hub <keygen|publish|verify|pull> ... | dsml-serve serve ...");
            std::process::exit(2);
        }
    };
    match result {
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
