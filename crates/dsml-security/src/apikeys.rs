//! API keys that expire, are limited to some actions and models, and have their own rate limit.
//!
//! A key looks like `dsml_<id>_<secret>`. The id is public (it appears in logs); of the secret only
//! the SHA-256 hash is stored, so a stolen key file does not reveal any key.

use crate::access::RateLimiter;
use crate::crypto::{constant_time_eq, from_hex, sha256, to_hex};
use crate::rng::token;
use dsml_core::{DsmlError, Json, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::SystemTime;

/// What a key may do on an inference server.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Scope {
    /// Send prediction requests.
    Predict,
    /// Read model lists, drift reports and metrics.
    Read,
    /// Reload models and shut the server down.
    Admin,
}

impl Scope {
    pub fn as_str(self) -> &'static str {
        match self {
            Scope::Predict => "predict",
            Scope::Read => "read",
            Scope::Admin => "admin",
        }
    }
    pub fn parse(s: &str) -> Result<Self> {
        [Scope::Predict, Scope::Read, Scope::Admin]
            .into_iter()
            .find(|x| x.as_str() == s)
            .ok_or_else(|| DsmlError::invalid(format!("unknown scope `{s}`: predict, read, admin")))
    }
}

/// What to put into a new key.
#[derive(Clone, Debug)]
pub struct KeySpec {
    /// Who holds the key; for logs and reviews.
    pub owner: String,
    pub scopes: Vec<Scope>,
    /// Models the key may use. Empty means all.
    pub models: Vec<String>,
    pub valid_days: u32,
    /// Rows per second (long-term average); bursts of ten seconds' worth are allowed. 0 means the
    /// server's default limit.
    pub rows_per_sec: f64,
}

impl KeySpec {
    /// A prediction-only key for every model, valid for 90 days.
    pub fn new(owner: &str) -> Self {
        KeySpec {
            owner: owner.to_string(),
            scopes: vec![Scope::Predict],
            models: vec![],
            valid_days: 90,
            rows_per_sec: 0.0,
        }
    }
}

/// A stored key, without its secret.
#[derive(Clone, Debug, PartialEq)]
pub struct ApiKey {
    pub id: String,
    pub owner: String,
    pub scopes: Vec<Scope>,
    pub models: Vec<String>,
    /// Unix seconds.
    pub expires: u64,
    pub rows_per_sec: f64,
    pub revoked: bool,
    hash: [u8; 32],
}

/// The keys of one server.
#[derive(Default)]
pub struct KeyStore {
    keys: BTreeMap<String, ApiKey>,
    limits: BTreeMap<String, Arc<RateLimiter>>,
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(u64::MAX, |d| d.as_secs())
}

impl KeyStore {
    pub fn new() -> Self {
        Self::default()
    }
    /// Create a key. The returned text is the only copy of the secret.
    pub fn issue(&mut self, spec: &KeySpec) -> Result<(ApiKey, String)> {
        if spec.owner.is_empty() || spec.scopes.is_empty() || spec.valid_days == 0 {
            return Err(DsmlError::invalid(
                "a key needs an owner, at least one scope and a validity of at least one day",
            ));
        }
        if !(spec.rows_per_sec >= 0.0 && spec.rows_per_sec.is_finite()) {
            return Err(DsmlError::invalid("rows_per_sec must be 0 or more"));
        }
        let id = token(8);
        let text = format!("dsml_{id}_{}", token(32));
        let key = ApiKey {
            id: id.clone(),
            owner: spec.owner.clone(),
            scopes: spec.scopes.clone(),
            models: spec.models.clone(),
            expires: now().saturating_add(u64::from(spec.valid_days) * 86_400),
            rows_per_sec: spec.rows_per_sec,
            revoked: false,
            hash: sha256(text.as_bytes()),
        };
        self.insert(key.clone());
        Ok((key, text))
    }
    fn insert(&mut self, k: ApiKey) {
        if k.rows_per_sec > 0.0 {
            let limiter = RateLimiter::with_burst(k.rows_per_sec);
            self.limits.insert(k.id.clone(), Arc::new(limiter));
        }
        self.keys.insert(k.id.clone(), k);
    }
    /// Disable a key at once. Returns whether it existed.
    pub fn revoke(&mut self, id: &str) -> bool {
        self.keys.get_mut(id).is_some_and(|k| {
            k.revoked = true;
            true
        })
    }
    pub fn keys(&self) -> impl Iterator<Item = &ApiKey> {
        self.keys.values()
    }
    /// The key behind `text`, if it is genuine, not revoked and not expired. All failures give the
    /// same error, so a caller learns nothing about which ids exist.
    pub fn authenticate(&self, text: &str) -> Result<&ApiKey> {
        self.authenticate_at(text, now())
    }
    fn authenticate_at(&self, text: &str, now: u64) -> Result<&ApiKey> {
        let hash = sha256(text.as_bytes());
        text.strip_prefix("dsml_")
            .and_then(|r| r.split_once('_'))
            .and_then(|(id, _)| self.keys.get(id))
            .filter(|k| constant_time_eq(&k.hash, &hash) && !k.revoked && now < k.expires)
            .ok_or_else(|| DsmlError::security("invalid, expired or revoked API key"))
    }
    /// The key's own rate limiter, if it has one.
    pub fn limiter(&self, key: &ApiKey) -> Option<&RateLimiter> {
        self.limits.get(&key.id).map(Arc::as_ref)
    }
    /// Save (secrets are not included, only their hashes).
    pub fn save(&self, path: &Path) -> Result<()> {
        let keys: Vec<Json> = self
            .keys
            .values()
            .map(|k| {
                let scopes: Vec<Json> = k.scopes.iter().map(|s| s.as_str().into()).collect();
                Json::object()
                    .with("id", k.id.as_str())
                    .with("owner", k.owner.as_str())
                    .with("scopes", scopes)
                    .with("models", k.models.clone())
                    .with("expires", k.expires)
                    .with("rows_per_sec", k.rows_per_sec)
                    .with("revoked", k.revoked)
                    .with("sha256", to_hex(&k.hash))
            })
            .collect();
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, Json::object().with("keys", keys).to_string_pretty())?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
    pub fn load(path: &Path) -> Result<Self> {
        let j = Json::parse(&std::fs::read_to_string(path)?)?;
        let bad = || DsmlError::security("the API key file is damaged");
        let mut s = KeyStore::new();
        for k in j.get("keys").and_then(Json::as_array).ok_or_else(bad)? {
            let list = |name: &str| -> Result<Vec<String>> {
                let a = k.get(name).and_then(Json::as_array).ok_or_else(bad)?;
                a.iter()
                    .map(|v| v.as_str().map(str::to_string).ok_or_else(bad))
                    .collect()
            };
            s.insert(ApiKey {
                id: k.req_str("id")?.into(),
                owner: k.req_str("owner")?.into(),
                scopes: list("scopes")?
                    .iter()
                    .map(|x| Scope::parse(x))
                    .collect::<Result<_>>()?,
                models: list("models")?,
                expires: k.req_f64("expires")? as u64,
                rows_per_sec: k.req_f64("rows_per_sec")?,
                revoked: match k.get("revoked") {
                    Some(Json::Bool(b)) => *b,
                    _ => return Err(bad()),
                },
                hash: from_hex(k.req_str("sha256")?)
                    .and_then(|h| h.try_into().ok())
                    .ok_or_else(bad)?,
            });
        }
        Ok(s)
    }
}

/// A key file that is read again when it changes, so that new and revoked keys take effect in a running
/// server at once.
pub struct KeyFile {
    path: PathBuf,
    state: RwLock<(Stamp, Arc<KeyStore>)>,
}

/// Modification time and size of a file.
type Stamp = Option<(SystemTime, u64)>;

fn stamp(path: &Path) -> Stamp {
    let m = std::fs::metadata(path).ok()?;
    Some((m.modified().ok()?, m.len()))
}

impl KeyFile {
    pub fn open(path: &Path) -> Result<Self> {
        let at = stamp(path);
        Ok(KeyFile {
            path: path.to_path_buf(),
            state: RwLock::new((at, Arc::new(KeyStore::load(path)?))),
        })
    }
    /// The keys as of now. If the file is damaged or gone, nobody is let in until it is repaired: the
    /// change could have been a revocation.
    pub fn current(&self) -> Arc<KeyStore> {
        let at = stamp(&self.path);
        if let Ok(s) = self.state.read() {
            if s.0 == at {
                return s.1.clone();
            }
        }
        let mut fresh = KeyStore::load(&self.path).unwrap_or_default();
        let Ok(mut s) = self.state.write() else {
            return Arc::default();
        };
        // keep the buckets of unchanged keys, so that editing the file does not refill them
        for (id, limiter) in &mut fresh.limits {
            let rate = |k: &KeyStore| k.keys.get(id).map(|k| k.rows_per_sec);
            if rate(&s.1).is_some_and(|r| r > 0.0)
                && rate(&s.1) == fresh.keys.get(id).map(|k| k.rows_per_sec)
            {
                if let Some(old) = s.1.limits.get(id) {
                    *limiter = old.clone();
                }
            }
        }
        *s = (at, Arc::new(fresh));
        s.1.clone()
    }
}

impl ApiKey {
    /// Whether the key has `scope`, and covers `model` if one is given.
    pub fn allows(&self, scope: Scope, model: Option<&str>) -> bool {
        self.scopes.contains(&scope)
            && (self.models.is_empty()
                || model.map_or(scope != Scope::Predict, |m| {
                    self.models.iter().any(|x| x == m)
                }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scopes_expiry_revocation_and_storage() {
        let mut s = KeyStore::new();
        let mut spec = KeySpec::new("app");
        spec.models = vec!["churn".into()];
        spec.rows_per_sec = 1.0;
        let (key, text) = s.issue(&spec).unwrap();
        let k = s.authenticate(&text).unwrap();
        assert!(k.allows(Scope::Predict, Some("churn")));
        assert!(!k.allows(Scope::Predict, Some("fraud")) && !k.allows(Scope::Predict, None));
        assert!(!k.allows(Scope::Admin, Some("churn")));
        let l = s.limiter(k).unwrap();
        assert!(l.check("x", 10.0).is_ok() && l.check("x", 5.0).is_err());
        assert!(s.authenticate(&text[..text.len() - 1]).is_err());
        assert!(s.authenticate("dsml_x_y").is_err() && s.authenticate("").is_err());
        assert!(s.authenticate_at(&text, now() + 91 * 86_400).is_err());

        let path = std::env::temp_dir().join(format!("dsml-keys-{}.json", std::process::id()));
        s.save(&path).unwrap();
        let file = std::fs::read_to_string(&path).unwrap();
        assert!(!file.contains(&text[22..]), "the secret is not stored");
        let mut s = KeyStore::load(&path).unwrap();
        assert_eq!(s.authenticate(&text).unwrap(), &key);
        assert!(s.revoke(&key.id) && !s.revoke("nope"));
        assert!(s.authenticate(&text).is_err());
        s.save(&path).unwrap();
        assert!(KeyStore::load(&path).unwrap().authenticate(&text).is_err());
        // a watched file: new keys, revocations and damage take effect at once
        let f = KeyFile::open(&path).unwrap();
        let (new, text) = s.issue(&KeySpec::new("bob")).unwrap();
        assert!(f.current().authenticate(&text).is_err());
        s.save(&path).unwrap();
        assert!(f.current().authenticate(&text).is_ok());
        std::fs::write(&path, "{").unwrap();
        assert!(f.current().authenticate(&text).is_err());
        s.revoke(&new.id);
        s.save(&path).unwrap();
        assert!(f.current().authenticate(&text).is_err());
        let _ = std::fs::remove_file(&path);
        spec.valid_days = 0;
        assert!(s.issue(&spec).is_err());
    }
}
