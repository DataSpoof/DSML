//! Signed releases with rollback protection.
//!
//! A signature proves who made a model, not that it is the *current* one: an attacker can serve last
//! year's model, still validly signed, with a flaw that has since been fixed. A [`Release`] signs
//! the name, a version number, the file hash and an expiry date together. A [`TrustStore`] on the
//! consumer's side remembers the newest version it accepted and refuses to go back. The
//! expiry date catches the opposite trick: pretending that no newer release exists.

use crate::crypto::sha256_hex;
use crate::signing::{Signature, Signer};
use dsml_core::{DsmlError, Json, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// What a publisher states about one model file.
#[derive(Clone, Debug, PartialEq)]
pub struct Release {
    pub name: String,
    /// Increases with every release of `name`.
    pub version: u64,
    pub sha256: String,
    /// Versions below this must no longer be used, for example after a security fix.
    pub min_version: u64,
    /// Unix seconds.
    pub issued: u64,
    /// Unix seconds; after this the release must be re-issued.
    pub expires: u64,
}

/// JSON numbers are exact only up to 2^53.
const MAX_EXACT: u64 = 1 << 53;

impl Release {
    /// Describe `file`, valid for `valid_days` from now.
    pub fn new(name: &str, version: u64, file: &[u8], valid_days: u32) -> Self {
        let issued = now();
        Release {
            name: name.to_string(),
            version,
            sha256: sha256_hex(file),
            min_version: 0,
            issued,
            expires: issued + u64::from(valid_days) * 86_400,
        }
    }
    fn check(&self) -> Result<()> {
        if self.name.is_empty() || self.version < self.min_version {
            return Err(DsmlError::invalid(
                "a release needs a name and a version that is at least min_version",
            ));
        }
        if [self.version, self.issued, self.expires]
            .iter()
            .any(|&v| v >= MAX_EXACT)
        {
            return Err(DsmlError::invalid("a release number is too large"));
        }
        Ok(())
    }
    /// Sign, returning the JSON document to publish next to the model.
    pub fn sign(&self, signer: &Signer) -> Result<String> {
        self.check()?;
        let body = Json::object()
            .with("type", "dsml-release/1")
            .with("name", self.name.as_str())
            .with("version", self.version)
            .with("sha256", self.sha256.as_str())
            .with("min_version", self.min_version)
            .with("issued", self.issued)
            .with("expires", self.expires)
            .to_string_compact();
        // the signed text itself is stored, so verification never depends on JSON formatting
        let signature = signer.sign(body.as_bytes())?.encode();
        Ok(Json::object()
            .with("release", body)
            .with("signature", signature)
            .to_string_pretty())
    }
    /// Check the signature only; see [`TrustStore::accept`] for the full check.
    pub fn verify_signature(document: &str, keys: &Signer) -> Result<Release> {
        let d = Json::parse(document)?;
        let body = d.req_str("release")?;
        keys.verify(
            body.as_bytes(),
            &Signature::decode(d.req_str("signature")?)?,
        )?;
        let j = Json::parse(body)?;
        if j.req_str("type")? != "dsml-release/1" {
            return Err(DsmlError::security("this is not a release document"));
        }
        let num = |k: &str| -> Result<u64> {
            let v = j.req_f64(k)?;
            if v >= 0.0 && v.fract() == 0.0 && v < MAX_EXACT as f64 {
                Ok(v as u64)
            } else {
                Err(DsmlError::security(format!("bad `{k}` in the release")))
            }
        };
        let r = Release {
            name: j.req_str("name")?.to_string(),
            version: num("version")?,
            sha256: j.req_str("sha256")?.to_string(),
            min_version: num("min_version")?,
            issued: num("issued")?,
            expires: num("expires")?,
        };
        r.check()?;
        Ok(r)
    }
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The newest release seen of every model, kept in a file that only the consumer can write.
#[derive(Debug, Default)]
pub struct TrustStore {
    path: Option<PathBuf>,
    /// name -> (version, sha256)
    seen: BTreeMap<String, (u64, String)>,
}

impl TrustStore {
    /// Open the store, or start an empty one if the file does not exist. A damaged file is an error:
    /// silently starting over would switch the protection off.
    pub fn open(path: &Path) -> Result<Self> {
        let mut seen = BTreeMap::new();
        match std::fs::read_to_string(path) {
            Ok(t) => {
                let j = Json::parse(&t)?;
                let models = j
                    .as_object()
                    .ok_or_else(|| DsmlError::security("the trust store is damaged"))?;
                for (name, v) in models {
                    let entry = (v.req_f64("version")? as u64, v.req_str("sha256")?.into());
                    seen.insert(name.clone(), entry);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        Ok(TrustStore {
            path: Some(path.to_path_buf()),
            seen,
        })
    }
    /// The newest version accepted so far.
    pub fn version(&self, name: &str) -> Option<u64> {
        self.seen.get(name).map(|s| s.0)
    }
    /// Verify `document` for the model `name` with contents `file`, then remember its version.
    pub fn accept(
        &mut self,
        name: &str,
        document: &str,
        file: &[u8],
        keys: &Signer,
    ) -> Result<Release> {
        self.accept_at(name, document, file, keys, now())
    }
    fn accept_at(
        &mut self,
        name: &str,
        document: &str,
        file: &[u8],
        keys: &Signer,
        now: u64,
    ) -> Result<Release> {
        let r = Release::verify_signature(document, keys)?;
        let refuse = |why: String| Err(DsmlError::security(format!("release of `{name}`: {why}")));
        if r.name != name {
            return refuse(format!("the document is about `{}`", r.name));
        }
        if sha256_hex(file) != r.sha256 {
            return refuse("the file does not match the signed hash".into());
        }
        if now >= r.expires {
            return refuse("it has expired; ask the publisher for a current one".into());
        }
        if let Some((seen, sha)) = self.seen.get(name) {
            if r.version < *seen {
                return refuse(format!(
                    "version {} is older than {seen}, which was already accepted (rollback)",
                    r.version
                ));
            }
            if r.version == *seen && r.sha256 != *sha {
                return refuse(format!(
                    "version {seen} was already published with other contents"
                ));
            }
        }
        let entry = (r.version, r.sha256.clone());
        self.seen.insert(name.to_string(), entry);
        self.save()?;
        Ok(r)
    }
    fn save(&self) -> Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        let mut j = Json::object();
        for (n, (v, sha)) in &self.seen {
            let e = Json::object()
                .with("version", *v)
                .with("sha256", sha.as_str());
            j.insert(n.clone(), e);
        }
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, j.to_string_pretty())?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refuses_rollback_replay_and_expiry() {
        let path = std::env::temp_dir().join(format!("dsml-trust-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&path);
        let key = Signer::ed25519("pub", &[1; 32]).unwrap();
        let ring = Signer::ed25519_verifier("pub", &key.public_key().unwrap()).unwrap();
        let v1 = Release::new("churn", 1, b"one", 30).sign(&key).unwrap();
        let v2 = Release::new("churn", 2, b"two", 30).sign(&key).unwrap();
        let mut t = TrustStore::open(&path).unwrap();
        t.accept("churn", &v1, b"one", &ring).unwrap();
        t.accept("churn", &v2, b"two", &ring).unwrap();
        t.accept("churn", &v2, b"two", &ring).unwrap();
        // the memory survives a restart
        let mut t = TrustStore::open(&path).unwrap();
        assert_eq!(t.version("churn"), Some(2));
        assert!(t.accept("churn", &v1, b"one", &ring).is_err(), "rollback");
        assert!(t.accept("churn", &v2, b"tw0", &ring).is_err(), "wrong file");
        assert!(
            t.accept("fraud", &v2, b"two", &ring).is_err(),
            "other model"
        );
        let again = Release::new("churn", 2, b"changed", 30).sign(&key).unwrap();
        assert!(t.accept("churn", &again, b"changed", &ring).is_err());
        let v3 = Release::new("churn", 3, b"three", 30).sign(&key).unwrap();
        let later = now() + 31 * 86_400;
        assert!(t.accept_at("churn", &v3, b"three", &ring, later).is_err());
        assert_eq!(
            t.version("churn"),
            Some(2),
            "a refused release leaves no trace"
        );
        let forged = v3.replace("\\\"version\\\":3", "\\\"version\\\":4");
        assert!(forged != v3 && t.accept("churn", &forged, b"three", &ring).is_err());
        std::fs::write(&path, "[").unwrap();
        assert!(TrustStore::open(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }
}
