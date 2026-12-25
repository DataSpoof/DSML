//! The command line of `dsml-serve`: model registry management and the inference server. The
//! `dsml-tls` integration uses it for its `dsml-serve-tls` program.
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
//! dsml-serve hub pull    --hub DIR --name NAME [--version N] --public-key HEX --out FILE [--state FILE]
//! dsml-serve keys issue  --file FILE --owner NAME [--scope predict|read|admin ...] [--model NAME ...]
//!                        [--days 90] [--rows-per-sec N]
//! dsml-serve keys revoke --file FILE --id ID
//! dsml-serve keys list   --file FILE
//! dsml-serve serve --root DIR --model NAME [--model NAME ...] [--split NAME=V:W,V:W] [--shadow NAME=V]
//!                  [--host 0.0.0.0] [--port 8080] [--token-env VAR] [--verify] [--max-batch 256]
//!                  [--batch-wait-ms 2] [--max-rows 10000] [--access-log] [--api-keys FILE]
//!                  [--rows-per-sec N] [--watch-extraction ROWS] [--block-extraction]
//!                  [--tls-cert PEM --tls-key PEM [--tls-client-ca PEM]]      (dsml-serve-tls only)
//! ```
//!
//! `hub pull --state FILE` refuses a hub older than the newest one seen before. `keys issue` prints the
//! key once; the file holds only its hash. A running server follows changes to the `--api-keys`
//! file. `--watch-extraction ROWS` reports clients that ask about more than ROWS different rows per
//! day, or mostly about rows near the decision boundary; `--block-extraction` refuses them.
//!
//! Signing and encryption keys come from the environment; see [`dsml::keys`]. With
//! `DSML_ENCRYPTION_KEY_FILE` set, registered models are stored encrypted.

use crate::registry::{event_json, version_json};
use crate::{hub, Acceptor, Deployment, ModelRegistry, Policy, ServeConfig, Server, Stage};
use dsml::keys::{encryption_key, verifier};
use dsml_core::json::Json;
use dsml_core::{DsmlError, Matrix, Result};
use dsml_security::apikeys::{ApiKey, KeyFile, KeySpec, KeyStore, Scope};
use dsml_security::extraction::ExtractionConfig;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

/// Command-line options.
pub struct Args {
    kv: BTreeMap<String, Vec<String>>,
}

impl Args {
    /// `known` lists the options of this command, `switches` those that take no value. Anything else is an
    /// error: a misspelt `--verfy` must not start a server that checks nothing.
    fn parse(raw: &[String], known: &str, switches: &str) -> Result<Args> {
        let has = |list: &str, k: &str| list.split_whitespace().any(|x| x == k);
        let mut kv: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut i = 0;
        while i < raw.len() {
            let k = raw[i]
                .strip_prefix("--")
                .ok_or_else(|| DsmlError::invalid(format!("unexpected argument '{}'", raw[i])))?;
            let value = raw.get(i + 1).filter(|v| !v.starts_with("--"));
            let v = match value {
                None if has(switches, k) => String::new(),
                Some(v) if has(known, k) => {
                    i += 1;
                    v.clone()
                }
                Some(_) if has(switches, k) => {
                    return Err(DsmlError::invalid(format!("--{k} takes no value")))
                }
                None if has(known, k) => {
                    return Err(DsmlError::invalid(format!("--{k} needs a value")))
                }
                _ => return Err(DsmlError::invalid(format!("unknown option --{k}"))),
            };
            kv.entry(k.to_string()).or_default().push(v);
            i += 1;
        }
        Ok(Args { kv })
    }
    /// The last value given for an option.
    pub fn get(&self, k: &str) -> Option<&str> {
        self.kv.get(k).and_then(|v| v.last()).map(String::as_str)
    }
    /// A value that must be given.
    pub fn req(&self, k: &str) -> Result<&str> {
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
    pub fn has(&self, k: &str) -> bool {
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

/// Open the registry, with the encryption key from the environment if there is one.
fn open_registry(root: &Path) -> Result<ModelRegistry> {
    let reg = ModelRegistry::open(root)?;
    Ok(match encryption_key()? {
        Some(k) => reg.with_keys(Arc::new(k)),
        None => reg,
    })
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
            verifier().map(Some)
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
            let reg = open_registry(root)?;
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
            let reg = open_registry(root)?;
            let (name, v) = (a.req("name")?, a.num("version", 0u32)?);
            reg.approve(name, v, a.req("by")?, a.get("note").unwrap_or(""))?;
            Ok(version_json(&reg.version(name, v)?).with("ok", true))
        }
        "promote" => {
            let reg = open_registry(root)?;
            let (name, v) = (a.req("name")?, a.num("version", 0u32)?);
            reg.transition(name, v, Stage::parse(a.req("stage")?)?, a.req("by")?)?;
            Ok(version_json(&reg.version(name, v)?).with("ok", true))
        }
        "rollback" => {
            let reg = open_registry(root)?;
            let name = a.req("name")?;
            let v = reg.rollback(name, a.req("by")?)?;
            Ok(Json::object()
                .with("ok", true)
                .with("model", name)
                .with("production", v as usize))
        }
        "list" => {
            let reg = open_registry(root)?;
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
            let reg = open_registry(root)?;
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

fn serve_cmd(a: &Args, tls: Option<TlsSetup>) -> Result<Json> {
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
    let acceptor = match (
        a.has("tls-cert") || a.has("tls-key") || a.has("tls-client-ca"),
        tls,
    ) {
        (false, _) => None,
        (true, Some(setup)) => Some(setup(a)?),
        (true, None) => {
            return Err(DsmlError::invalid(
                "this program has no TLS support: use dsml-serve-tls (integrations/dsml-tls)",
            ))
        }
    };
    let extraction = match a.get("watch-extraction") {
        Some(_) => Some(ExtractionConfig {
            max_distinct_rows: a.num("watch-extraction", 0)?,
            ..ExtractionConfig::default()
        }),
        None if a.has("block-extraction") => {
            return Err(DsmlError::invalid(
                "--block-extraction needs --watch-extraction ROWS",
            ))
        }
        None => None,
    };
    let encrypted = acceptor.is_some();
    let cfg = ServeConfig {
        token,
        api_keys: match a.get("api-keys") {
            Some(f) => Some(Arc::new(KeyFile::open(Path::new(f))?)),
            None => None,
        },
        rows_per_sec: a.num("rows-per-sec", 0.0)?,
        extraction,
        block_extraction: a.has("block-extraction"),
        acceptor,
        model_keys: match encryption_key()? {
            Some(k) => Some(Arc::new(k)),
            None => None,
        },
        max_rows: a.num("max-rows", 10_000)?,
        max_batch_rows: a.num("max-batch", 256)?,
        batch_wait: Duration::from_millis(a.num("batch-wait-ms", 2)?),
        max_connections: a.num("max-connections", 256)?,
        signer: if a.has("verify") {
            Some(verifier()?)
        } else {
            None
        },
        access_log: a.has("access-log"),
        ..ServeConfig::default()
    };
    let host = a.get("host").unwrap_or("127.0.0.1");
    let port: u16 = a.num("port", 8080)?;
    if host != "127.0.0.1" && host != "localhost" {
        let open = cfg.token.is_none() && cfg.api_keys.is_none() && !a.has("tls-client-ca");
        if open {
            eprintln!("warning: serving on {host} without --token-env or --api-keys; anyone who can reach the port can use the models");
        } else if !encrypted {
            eprintln!("warning: serving on {host} without TLS; keys and data can be read on the network unless a TLS proxy is in front");
        }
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
            let (seed, public) = hub::keygen();
            dsml::keys::write_secret(out, &seed)?;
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
            let (dir, name) = (Path::new(a.req("hub")?), a.req("name")?);
            let key = hub::parse_key(a.req("public-key")?)?;
            let out = Path::new(a.req("out")?);
            let e = match a.get("state") {
                Some(s) => hub::pull_newest(dir, name, version, &key, out, Path::new(s))?,
                None => hub::pull(dir, name, version, &key, out)?,
            };
            Ok(entry(&e).with("ok", true).with("out", a.req("out")?))
        }
        other => Err(DsmlError::invalid(format!("unknown hub command '{other}'"))),
    }
}

fn key_json(k: &ApiKey) -> Json {
    let scopes: Vec<Json> = k.scopes.iter().map(|s| s.as_str().into()).collect();
    Json::object()
        .with("id", k.id.as_str())
        .with("owner", k.owner.as_str())
        .with("scopes", scopes)
        .with("models", k.models.clone())
        .with("expires", k.expires)
        .with("rows_per_sec", k.rows_per_sec)
        .with("revoked", k.revoked)
}

fn keys_cmd(sub: &str, a: &Args) -> Result<Json> {
    let file = Path::new(a.req("file")?);
    match sub {
        "issue" => {
            let mut store = match file.exists() {
                true => KeyStore::load(file)?,
                false => KeyStore::new(),
            };
            let mut spec = KeySpec::new(a.req("owner")?);
            if a.has("scope") {
                spec.scopes = a
                    .all("scope")
                    .into_iter()
                    .map(Scope::parse)
                    .collect::<Result<_>>()?;
            }
            spec.models = a.all("model").into_iter().map(str::to_string).collect();
            spec.valid_days = a.num("days", 90)?;
            spec.rows_per_sec = a.num("rows-per-sec", 0.0)?;
            let (key, text) = store.issue(&spec)?;
            store.save(file)?;
            Ok(key_json(&key)
                .with("ok", true)
                .with("key", text)
                .with("note", "store the key now; it cannot be shown again"))
        }
        "revoke" => {
            let mut store = KeyStore::load(file)?;
            let id = a.req("id")?;
            if !store.revoke(id) {
                return Err(DsmlError::invalid(format!("no key with the id `{id}`")));
            }
            store.save(file)?;
            Ok(Json::object().with("ok", true).with("revoked", id))
        }
        "list" => Ok(Json::Array(
            KeyStore::load(file)?.keys().map(key_json).collect(),
        )),
        _ => Err(DsmlError::invalid(format!("unknown keys command '{sub}'"))),
    }
}

/// Builds the TLS acceptor from the `--tls-...` options.
pub type TlsSetup = fn(&Args) -> Result<Acceptor>;

const REGISTRY: &str = "root name artifact by reference description version note stage approvals";
const REGISTRY_SWITCHES: &str = "require-signature allow-self-approval verify";
const HUB: &str = "seed-out hub name artifact card seed-file key-id public-key version out state";
const KEYS: &str = "file owner scope model days rows-per-sec id";
const SERVE: &str = "root model split shadow host port token-env max-batch batch-wait-ms max-rows \
                     max-connections api-keys rows-per-sec watch-extraction tls-cert tls-key \
                     tls-client-ca";
const SERVE_SWITCHES: &str = "verify access-log block-extraction";

/// Run a command line (without the program name).
pub fn run(args: &[String], tls: Option<TlsSetup>) -> Result<Json> {
    match args.first().map(String::as_str) {
        Some("registry") if args.len() >= 2 => {
            registry_cmd(&args[1], &Args::parse(&args[2..], REGISTRY, REGISTRY_SWITCHES)?)
        }
        Some("hub") if args.len() >= 2 => hub_cmd(&args[1], &Args::parse(&args[2..], HUB, "")?),
        Some("keys") if args.len() >= 2 => keys_cmd(&args[1], &Args::parse(&args[2..], KEYS, "")?),
        Some("serve") => serve_cmd(&Args::parse(&args[1..], SERVE, SERVE_SWITCHES)?, tls),
        Some("--version") => Ok(Json::object().with("dsml-serve", dsml::VERSION)),
        _ => Err(DsmlError::invalid(
            "usage: dsml-serve registry <init|register|approve|promote|rollback|list|history> ... | \
             hub <keygen|publish|verify|pull> ... | keys <issue|revoke|list> ... | serve ...",
        )),
    }
}

/// The whole program: run, print one JSON document, exit with 1 on errors.
pub fn main(tls: Option<TlsSetup>) {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = run(&args, tls);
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
