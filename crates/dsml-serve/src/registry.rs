//! A versioned, file-based model registry with stages, approvals, rollback and an audit trail.
//!
//! Layout under the registry root:
//!
//! ```text
//! registry.json            index: policy, models, versions, stages, approvals, history
//! <name>/v<N>/model.dsmf   the artifact (copied in at registration)
//! <name>/v<N>/model.dsmf.sig   its detached signature, when one was supplied
//! <name>/v<N>/reference.npy    optional reference data for drift monitoring
//! ```
//!
//! Every version records the artifact's SHA-256; loading re-hashes the file and refuses a
//! mismatch, so a file swapped on disk after registration is caught even without signing. When
//! the policy requires signatures, registration and loading also verify the Ed25519/HMAC
//! signature. Promotion to production needs the policy's number of distinct approvals, and the
//! previous production version is archived (and can be restored with [`ModelRegistry::rollback`]).
//! The index is rewritten atomically (write to a temporary file, then rename).

use dsml::backend::{read_signature, RustBackend};
use dsml_core::json::Json;
use dsml_core::{DsmlError, Matrix, Result};
use dsml_security::envelope::{self, KeyWrapper};
use dsml_security::{sha256_hex, Signer};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Lifecycle stage of a model version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    None,
    Staging,
    Production,
    Archived,
}

impl Stage {
    pub fn as_str(self) -> &'static str {
        match self {
            Stage::None => "none",
            Stage::Staging => "staging",
            Stage::Production => "production",
            Stage::Archived => "archived",
        }
    }
    pub fn parse(s: &str) -> Result<Stage> {
        Ok(match s.to_ascii_lowercase().as_str() {
            "none" => Stage::None,
            "staging" => Stage::Staging,
            "production" | "prod" => Stage::Production,
            "archived" => Stage::Archived,
            _ => {
                return Err(DsmlError::invalid(format!(
                    "unknown stage '{s}' (none, staging, production, archived)"
                )))
            }
        })
    }
}

/// Registry-wide governance policy.
#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    /// Distinct approvers needed before a version may enter production.
    pub required_approvals: usize,
    /// Refuse to register or load artifacts without a valid signature.
    pub require_signature: bool,
    /// Approvers may not approve a version they registered (separation of duties).
    pub forbid_self_approval: bool,
}

impl Default for Policy {
    fn default() -> Self {
        Policy {
            required_approvals: 1,
            require_signature: false,
            forbid_self_approval: true,
        }
    }
}

/// One approval of a version.
#[derive(Clone, Debug, PartialEq)]
pub struct Approval {
    pub by: String,
    pub at: u64,
    pub note: String,
}

/// One registered version of a model.
#[derive(Clone, Debug, PartialEq)]
pub struct VersionInfo {
    pub version: u32,
    pub model_type: String,
    pub sha256: String,
    pub signed: bool,
    pub stage: Stage,
    pub registered_by: String,
    pub registered_at: u64,
    pub description: String,
    pub has_reference: bool,
    pub approvals: Vec<Approval>,
}

/// One audit-trail entry.
#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub at: u64,
    pub action: String,
    pub version: u32,
    pub by: String,
    pub detail: String,
}

#[derive(Clone, Debug, Default)]
struct ModelEntry {
    versions: Vec<VersionInfo>,
    history: Vec<Event>,
}

/// The registry handle. Every mutating call re-reads the index first and writes it back
/// atomically, so several CLI invocations can share a registry directory.
pub struct ModelRegistry {
    root: PathBuf,
    keys: Option<Arc<dyn KeyWrapper + Send + Sync>>,
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Model names become directory names: restrict them to a safe alphabet.
pub fn check_name(name: &str) -> Result<()> {
    let ok = !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        && !name.starts_with('-');
    if ok {
        Ok(())
    } else {
        Err(DsmlError::invalid(format!(
            "invalid model name '{name}': use 1-64 characters from A-Z a-z 0-9 - _"
        )))
    }
}

fn check_user(by: &str) -> Result<()> {
    if by.trim().is_empty() || by.len() > 128 || by.chars().any(char::is_control) {
        return Err(DsmlError::invalid("a non-empty user name is required"));
    }
    Ok(())
}

struct Index {
    policy: Policy,
    models: std::collections::BTreeMap<String, ModelEntry>,
}

impl ModelRegistry {
    /// Create a registry at `root` with `policy` (fails if one already exists there).
    pub fn init(root: &Path, policy: Policy) -> Result<Self> {
        std::fs::create_dir_all(root)?;
        let reg = ModelRegistry {
            root: root.to_path_buf(),
            keys: None,
        };
        if reg.index_path().exists() {
            return Err(DsmlError::invalid(format!(
                "a registry already exists at {}",
                root.display()
            )));
        }
        reg.write(&Index {
            policy,
            models: Default::default(),
        })?;
        Ok(reg)
    }

    /// Open an existing registry.
    pub fn open(root: &Path) -> Result<Self> {
        let reg = ModelRegistry {
            root: root.to_path_buf(),
            keys: None,
        };
        if !reg.index_path().exists() {
            return Err(DsmlError::invalid(format!(
                "no registry at {} (create one with `dsml-serve registry init`)",
                root.display()
            )));
        }
        reg.read()?;
        Ok(reg)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn index_path(&self) -> PathBuf {
        self.root.join("registry.json")
    }

    fn version_dir(&self, name: &str, version: u32) -> PathBuf {
        self.root.join(name).join(format!("v{version}"))
    }

    /// Path of a version's artifact file.
    pub fn artifact_path(&self, name: &str, version: u32) -> PathBuf {
        self.version_dir(name, version).join("model.dsmf")
    }

    pub fn policy(&self) -> Result<Policy> {
        Ok(self.read()?.policy)
    }

    /// Names of all registered models.
    pub fn models(&self) -> Result<Vec<String>> {
        Ok(self.read()?.models.keys().cloned().collect())
    }

    pub fn versions(&self, name: &str) -> Result<Vec<VersionInfo>> {
        Ok(self.entry(&self.read()?, name)?.versions.clone())
    }

    pub fn history(&self, name: &str) -> Result<Vec<Event>> {
        Ok(self.entry(&self.read()?, name)?.history.clone())
    }

    pub fn version(&self, name: &str, version: u32) -> Result<VersionInfo> {
        self.versions(name)?
            .into_iter()
            .find(|v| v.version == version)
            .ok_or_else(|| DsmlError::invalid(format!("{name} has no version {version}")))
    }

    /// The version currently in production, if any.
    pub fn production(&self, name: &str) -> Result<Option<VersionInfo>> {
        Ok(self
            .versions(name)?
            .into_iter()
            .find(|v| v.stage == Stage::Production))
    }

    fn entry<'a>(&self, idx: &'a Index, name: &str) -> Result<&'a ModelEntry> {
        idx.models
            .get(name)
            .ok_or_else(|| DsmlError::invalid(format!("no model named '{name}' in the registry")))
    }

    /// Encrypt models and reference data in this registry with `keys`, and decrypt them on loading.
    /// Versions registered earlier stay as they are.
    pub fn with_keys(mut self, keys: Arc<dyn KeyWrapper + Send + Sync>) -> Self {
        self.keys = Some(keys);
        self
    }

    fn keys(&self) -> Option<&dyn KeyWrapper> {
        self.keys.as_deref().map(|k| k as &dyn KeyWrapper)
    }

    fn protect(&self, bytes: Vec<u8>) -> Result<Vec<u8>> {
        match self.keys() {
            Some(k) if !envelope::is_encrypted(&bytes) => envelope::encrypt(&bytes, k),
            _ => Ok(bytes),
        }
    }

    /// Register a new version of `name` from the artifact at `artifact`. The artifact is
    /// parsed and loaded once to prove it is a valid DSML model. With a `signer`, its
    /// `.sig` side-car is verified and copied in. Returns the new version number.
    pub fn register(
        &self,
        name: &str,
        artifact: &Path,
        reference: Option<&Matrix>,
        signer: Option<&Signer>,
        by: &str,
        description: &str,
    ) -> Result<u32> {
        check_name(name)?;
        check_user(by)?;
        let mut idx = self.read()?;
        if idx.policy.require_signature && signer.is_none() {
            return Err(DsmlError::security(
                "this registry requires signed artifacts: supply a verification key",
            ));
        }
        // Validate before copying anything: the model must load (and verify, when signed).
        let backend = RustBackend::load_with(artifact, signer, self.keys())?;
        let bytes = self.protect(std::fs::read(artifact)?)?;
        let entry = idx.models.entry(name.to_string()).or_default();
        let version = entry.versions.iter().map(|v| v.version).max().unwrap_or(0) + 1;
        let dir = self.version_dir(name, version);
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("model.dsmf"), &bytes)?;
        if signer.is_some() {
            let mut sig = artifact.as_os_str().to_owned();
            sig.push(".sig");
            std::fs::copy(PathBuf::from(sig), dir.join("model.dsmf.sig"))?;
        }
        if let Some(r) = reference {
            std::fs::write(
                dir.join("reference.npy"),
                self.protect(dsml_serialization::npy::to_npy(r))?,
            )?;
        }
        let at = now();
        entry.versions.push(VersionInfo {
            version,
            model_type: backend.model_name.clone(),
            sha256: sha256_hex(&bytes),
            signed: signer.is_some(),
            stage: Stage::None,
            registered_by: by.to_string(),
            registered_at: at,
            description: description.to_string(),
            has_reference: reference.is_some(),
            approvals: vec![],
        });
        entry.history.push(Event {
            at,
            action: "register".into(),
            version,
            by: by.to_string(),
            detail: backend.model_name.clone(),
        });
        self.write(&idx)?;
        Ok(version)
    }

    /// Record an approval of `version` by `by`.
    pub fn approve(&self, name: &str, version: u32, by: &str, note: &str) -> Result<()> {
        check_user(by)?;
        let mut idx = self.read()?;
        let forbid_self = idx.policy.forbid_self_approval;
        let entry = idx
            .models
            .get_mut(name)
            .ok_or_else(|| DsmlError::invalid(format!("no model named '{name}'")))?;
        let v = entry
            .versions
            .iter_mut()
            .find(|v| v.version == version)
            .ok_or_else(|| DsmlError::invalid(format!("{name} has no version {version}")))?;
        if forbid_self && v.registered_by == by {
            return Err(DsmlError::security(format!(
                "{by} registered {name} v{version} and cannot also approve it"
            )));
        }
        if v.approvals.iter().any(|a| a.by == by) {
            return Err(DsmlError::invalid(format!(
                "{by} has already approved {name} v{version}"
            )));
        }
        let at = now();
        v.approvals.push(Approval {
            by: by.to_string(),
            at,
            note: note.to_string(),
        });
        entry.history.push(Event {
            at,
            action: "approve".into(),
            version,
            by: by.to_string(),
            detail: note.to_string(),
        });
        self.write(&idx)
    }

    /// Move `version` to `stage`. Entering production requires enough approvals and archives
    /// the version that was in production.
    pub fn transition(&self, name: &str, version: u32, stage: Stage, by: &str) -> Result<()> {
        check_user(by)?;
        let mut idx = self.read()?;
        let need = idx.policy.required_approvals;
        let entry = idx
            .models
            .get_mut(name)
            .ok_or_else(|| DsmlError::invalid(format!("no model named '{name}'")))?;
        let pos = entry
            .versions
            .iter()
            .position(|v| v.version == version)
            .ok_or_else(|| DsmlError::invalid(format!("{name} has no version {version}")))?;
        let from = entry.versions[pos].stage;
        if stage == Stage::Production {
            let have = entry.versions[pos].approvals.len();
            if have < need {
                return Err(DsmlError::security(format!(
                    "{name} v{version} has {have} approval(s); production needs {need}"
                )));
            }
            for v in entry.versions.iter_mut() {
                if v.stage == Stage::Production && v.version != version {
                    v.stage = Stage::Archived;
                }
            }
        }
        entry.versions[pos].stage = stage;
        entry.history.push(Event {
            at: now(),
            action: "transition".into(),
            version,
            by: by.to_string(),
            detail: format!("{} -> {}", from.as_str(), stage.as_str()),
        });
        self.write(&idx)
    }

    /// Restore the version that was in production before the current one. Returns it.
    pub fn rollback(&self, name: &str, by: &str) -> Result<u32> {
        let history = self.history(name)?;
        let current = self.production(name)?.map(|v| v.version);
        // walk production promotions newest-first and pick the first one that is not current
        let previous = history
            .iter()
            .rev()
            .filter(|e| e.action == "transition" && e.detail.ends_with("-> production"))
            .map(|e| e.version)
            .find(|&v| Some(v) != current)
            .ok_or_else(|| {
                DsmlError::invalid(format!("{name} has no earlier production version"))
            })?;
        let mut idx = self.read()?;
        let entry = idx
            .models
            .get_mut(name)
            .ok_or_else(|| DsmlError::invalid(format!("no model named '{name}'")))?;
        for v in entry.versions.iter_mut() {
            if v.version == previous {
                v.stage = Stage::Production;
            } else if v.stage == Stage::Production {
                v.stage = Stage::Archived;
            }
        }
        entry.history.push(Event {
            at: now(),
            action: "rollback".into(),
            version: previous,
            by: by.to_string(),
            detail: match current {
                Some(c) => format!("v{c} -> v{previous}"),
                None => format!("-> v{previous}"),
            },
        });
        self.write(&idx)?;
        Ok(previous)
    }

    /// Load a version for serving: checks the recorded SHA-256 and, when a signer is given
    /// (or the policy demands one), the signature.
    pub fn load(&self, name: &str, version: u32, signer: Option<&Signer>) -> Result<RustBackend> {
        let info = self.version(name, version)?;
        if self.policy()?.require_signature && signer.is_none() {
            return Err(DsmlError::security(
                "this registry requires signature verification: supply a verification key",
            ));
        }
        let path = self.artifact_path(name, version);
        let bytes = std::fs::read(&path)?;
        if sha256_hex(&bytes) != info.sha256 {
            return Err(DsmlError::security(format!(
                "{} does not match the SHA-256 recorded at registration",
                path.display()
            )));
        }
        // the very bytes that were hashed are loaded; the file may have changed since
        let sig = signer.map(|_| read_signature(&path)).transpose()?;
        RustBackend::from_bytes(&bytes, signer.zip(sig.as_deref()), self.keys())
    }

    /// Reference data stored for drift monitoring, if any.
    pub fn reference(&self, name: &str, version: u32) -> Result<Option<Matrix>> {
        let p = self.version_dir(name, version).join("reference.npy");
        if !p.exists() {
            return Ok(None);
        }
        let mut bytes = std::fs::read(p)?;
        if envelope::is_encrypted(&bytes) {
            let keys = self
                .keys()
                .ok_or_else(|| DsmlError::security("the reference data is encrypted"))?;
            bytes = envelope::decrypt(&bytes, keys)?;
        }
        Ok(Some(dsml_serialization::npy::from_npy(&bytes)?))
    }

    // ---- index (de)serialisation ----

    fn read(&self) -> Result<Index> {
        let text = std::fs::read_to_string(self.index_path())?;
        let j = Json::parse(&text)?;
        let p = j.req("policy")?;
        let policy = Policy {
            required_approvals: p.req_f64("required_approvals")? as usize,
            require_signature: matches!(p.get("require_signature"), Some(Json::Bool(true))),
            forbid_self_approval: !matches!(p.get("forbid_self_approval"), Some(Json::Bool(false))),
        };
        let mut models = std::collections::BTreeMap::new();
        if let Some(obj) = j.get("models").and_then(Json::as_object) {
            for (name, m) in obj {
                let mut e = ModelEntry::default();
                for v in m
                    .get("versions")
                    .and_then(Json::as_array)
                    .into_iter()
                    .flatten()
                {
                    e.versions.push(VersionInfo {
                        version: v.req_f64("version")? as u32,
                        model_type: v.req_str("model_type")?.to_string(),
                        sha256: v.req_str("sha256")?.to_string(),
                        signed: matches!(v.get("signed"), Some(Json::Bool(true))),
                        stage: Stage::parse(v.req_str("stage")?)?,
                        registered_by: v.req_str("registered_by")?.to_string(),
                        registered_at: v.req_f64("registered_at")? as u64,
                        description: v
                            .get("description")
                            .and_then(Json::as_str)
                            .unwrap_or("")
                            .to_string(),
                        has_reference: matches!(v.get("has_reference"), Some(Json::Bool(true))),
                        approvals: v
                            .get("approvals")
                            .and_then(Json::as_array)
                            .into_iter()
                            .flatten()
                            .map(|a| {
                                Ok(Approval {
                                    by: a.req_str("by")?.to_string(),
                                    at: a.req_f64("at")? as u64,
                                    note: a.get("note").and_then(Json::as_str).unwrap_or("").into(),
                                })
                            })
                            .collect::<Result<_>>()?,
                    });
                }
                for h in m
                    .get("history")
                    .and_then(Json::as_array)
                    .into_iter()
                    .flatten()
                {
                    e.history.push(Event {
                        at: h.req_f64("at")? as u64,
                        action: h.req_str("action")?.to_string(),
                        version: h.req_f64("version")? as u32,
                        by: h.req_str("by")?.to_string(),
                        detail: h.get("detail").and_then(Json::as_str).unwrap_or("").into(),
                    });
                }
                models.insert(name.clone(), e);
            }
        }
        Ok(Index { policy, models })
    }

    fn write(&self, idx: &Index) -> Result<()> {
        let mut models = Json::object();
        for (name, e) in &idx.models {
            let versions: Vec<Json> = e.versions.iter().map(version_json).collect();
            let history: Vec<Json> = e.history.iter().map(event_json).collect();
            models.insert(
                name.as_str(),
                Json::object()
                    .with("versions", versions)
                    .with("history", history),
            );
        }
        let j = Json::object()
            .with("format", "dsml-model-registry/1")
            .with(
                "policy",
                Json::object()
                    .with("required_approvals", idx.policy.required_approvals)
                    .with("require_signature", idx.policy.require_signature)
                    .with("forbid_self_approval", idx.policy.forbid_self_approval),
            )
            .with("models", models);
        let tmp = self.root.join("registry.json.tmp");
        std::fs::write(&tmp, j.to_string_compact())?;
        std::fs::rename(&tmp, self.index_path())?;
        Ok(())
    }
}

/// JSON view of a version (used by the CLI and the server).
pub fn version_json(v: &VersionInfo) -> Json {
    Json::object()
        .with("version", v.version as usize)
        .with("model_type", v.model_type.as_str())
        .with("sha256", v.sha256.as_str())
        .with("signed", v.signed)
        .with("stage", v.stage.as_str())
        .with("registered_by", v.registered_by.as_str())
        .with("registered_at", v.registered_at)
        .with("description", v.description.as_str())
        .with("has_reference", v.has_reference)
        .with(
            "approvals",
            v.approvals
                .iter()
                .map(|a| {
                    Json::object()
                        .with("by", a.by.as_str())
                        .with("at", a.at)
                        .with("note", a.note.as_str())
                })
                .collect::<Vec<Json>>(),
        )
}

/// JSON view of an audit event.
pub fn event_json(e: &Event) -> Json {
    Json::object()
        .with("at", e.at)
        .with("action", e.action.as_str())
        .with("version", e.version as usize)
        .with("by", e.by.as_str())
        .with("detail", e.detail.as_str())
}
