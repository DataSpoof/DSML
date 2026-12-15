//! The DSMF model artifact.

use dsml_core::json::JsonLimits;
use dsml_core::{DsmlError, Json, Matrix, Result};
use dsml_security::{sha256_hex, signing::Signature, Signer};
use std::collections::BTreeMap;
use std::path::Path;

/// Current container format version.
pub const FORMAT_VERSION: u16 = 1;
const MAGIC: &[u8; 4] = b"DSMF";

/// Limits applied while loading untrusted artifacts.
#[derive(Clone, Copy, Debug)]
pub struct LoadLimits {
    pub max_total_bytes: usize,
    pub max_header_bytes: usize,
    pub max_tensors: usize,
    pub max_json_depth: usize,
}

impl Default for LoadLimits {
    fn default() -> Self {
        LoadLimits {
            max_total_bytes: 4 * 1024 * 1024 * 1024,
            max_header_bytes: 64 * 1024 * 1024,
            max_tensors: 1_000_000,
            max_json_depth: 64,
        }
    }
}

/// A declarative model artifact: metadata + named numeric tensors + string lists.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelArtifact {
    pub model_type: String,
    /// Per-model schema version (for migrations).
    pub schema_version: u32,
    /// Free-form metadata: hyper-parameters, feature names, training info, lineage.
    pub metadata: Json,
    pub tensors: BTreeMap<String, (Vec<usize>, Vec<f64>)>,
    pub strings: BTreeMap<String, Vec<String>>,
}

impl ModelArtifact {
    pub fn new(model_type: &str, schema_version: u32) -> Self {
        ModelArtifact {
            model_type: model_type.to_string(),
            schema_version,
            metadata: Json::object(),
            tensors: BTreeMap::new(),
            strings: BTreeMap::new(),
        }
    }
    pub fn set_meta<V: Into<Json>>(&mut self, key: &str, v: V) {
        self.metadata.insert(key, v);
    }
    pub fn meta(&self, key: &str) -> Result<&Json> {
        self.metadata.get(key).ok_or_else(|| {
            DsmlError::serialization(format!(
                "artifact `{}` is missing metadata `{key}`",
                self.model_type
            ))
        })
    }
    pub fn meta_f64(&self, key: &str) -> Result<f64> {
        self.meta(key)?
            .as_f64()
            .ok_or_else(|| DsmlError::serialization(format!("metadata `{key}` must be a number")))
    }
    pub fn meta_usize(&self, key: &str) -> Result<usize> {
        let v = self.meta_f64(key)?;
        if v < 0.0 || v.fract() != 0.0 {
            return Err(DsmlError::serialization(format!(
                "metadata `{key}` must be a non-negative integer"
            )));
        }
        Ok(v as usize)
    }
    pub fn meta_str(&self, key: &str) -> Result<String> {
        self.meta(key)?
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| DsmlError::serialization(format!("metadata `{key}` must be a string")))
    }
    pub fn meta_bool(&self, key: &str) -> Result<bool> {
        self.meta(key)?
            .as_bool()
            .ok_or_else(|| DsmlError::serialization(format!("metadata `{key}` must be a bool")))
    }
    pub fn put_vec(&mut self, name: &str, v: &[f64]) {
        self.tensors
            .insert(name.to_string(), (vec![v.len()], v.to_vec()));
    }
    pub fn put_matrix(&mut self, name: &str, m: &Matrix) {
        self.tensors.insert(
            name.to_string(),
            (vec![m.nrows(), m.ncols()], m.as_slice().to_vec()),
        );
    }
    pub fn put_strings(&mut self, name: &str, v: &[String]) {
        self.strings.insert(name.to_string(), v.to_vec());
    }
    pub fn vec(&self, name: &str) -> Result<Vec<f64>> {
        self.tensors
            .get(name)
            .map(|(_, d)| d.clone())
            .ok_or_else(|| {
                DsmlError::serialization(format!(
                    "artifact `{}` is missing tensor `{name}`",
                    self.model_type
                ))
            })
    }
    pub fn matrix(&self, name: &str) -> Result<Matrix> {
        let (shape, d) = self.tensors.get(name).ok_or_else(|| {
            DsmlError::serialization(format!(
                "artifact `{}` is missing tensor `{name}`",
                self.model_type
            ))
        })?;
        match shape.as_slice() {
            [r, c] => Matrix::from_vec(*r, *c, d.clone()),
            [n] => Matrix::from_vec(1, *n, d.clone()),
            _ => Err(DsmlError::serialization(format!(
                "tensor `{name}` is not 2-D"
            ))),
        }
    }
    pub fn strings(&self, name: &str) -> Result<Vec<String>> {
        self.strings.get(name).cloned().ok_or_else(|| {
            DsmlError::serialization(format!("artifact is missing string list `{name}`"))
        })
    }
    /// Require a specific model type.
    pub fn expect_type(&self, t: &str) -> Result<()> {
        if self.model_type != t {
            return Err(DsmlError::serialization(format!(
                "artifact contains a `{}`, expected `{t}`",
                self.model_type
            )));
        }
        Ok(())
    }

    /// Serialise to DSMF bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut payload: Vec<u8> = Vec::new();
        let mut tensors = Vec::new();
        let mut offset = 0usize;
        for (name, (shape, data)) in &self.tensors {
            for v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            tensors.push(
                Json::object()
                    .with("name", name.as_str())
                    .with(
                        "shape",
                        Json::Array(shape.iter().map(|s| Json::from(*s)).collect()),
                    )
                    .with("offset", offset)
                    .with("len", data.len()),
            );
            offset += data.len();
        }
        let mut strings = Json::object();
        for (k, v) in &self.strings {
            strings.insert(k.clone(), Json::from(v.clone()));
        }
        let header = Json::object()
            .with("format", "DSMF")
            .with("model_type", self.model_type.as_str())
            .with("schema_version", self.schema_version as usize)
            .with("dsml_version", dsml_core::VERSION)
            .with("created_unix", created_unix())
            .with("metadata", self.metadata.clone())
            .with("tensors", Json::Array(tensors))
            .with("strings", strings)
            .with("payload_sha256", sha256_hex(&payload))
            .to_string_compact();
        let mut out = Vec::with_capacity(10 + header.len() + payload.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(header.len() as u32).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(&payload);
        out
    }

    /// Parse DSMF bytes with default limits.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_with_limits(bytes, LoadLimits::default())
    }

    /// Parse DSMF bytes. Every length and offset is validated; no code is executed.
    pub fn from_bytes_with_limits(bytes: &[u8], limits: LoadLimits) -> Result<Self> {
        if bytes.len() > limits.max_total_bytes {
            return Err(DsmlError::resource(format!(
                "artifact of {} bytes exceeds the load limit",
                bytes.len()
            )));
        }
        if bytes.len() < 10 || &bytes[..4] != MAGIC {
            return Err(DsmlError::serialization(
                "not a DSMF model artifact (bad magic bytes)",
            ));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version > FORMAT_VERSION {
            return Err(DsmlError::serialization(format!(
                "artifact uses DSMF format v{version}, but this DSML build supports up to v{FORMAT_VERSION}; upgrade DSML"
            )));
        }
        let hlen = u32::from_le_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]) as usize;
        if hlen > limits.max_header_bytes || 10 + hlen > bytes.len() {
            return Err(DsmlError::serialization(
                "DSMF header length is invalid or exceeds limits",
            ));
        }
        let header_str = std::str::from_utf8(&bytes[10..10 + hlen])
            .map_err(|_| DsmlError::serialization("DSMF header is not UTF-8"))?;
        let header = Json::parse_with_limits(
            header_str,
            JsonLimits {
                max_depth: limits.max_json_depth,
                ..Default::default()
            },
        )?;
        let payload = &bytes[10 + hlen..];
        if payload.len() % 8 != 0 {
            return Err(DsmlError::serialization(
                "DSMF payload is not a whole number of f64 values",
            ));
        }
        if sha256_hex(payload) != header.req_str("payload_sha256")? {
            return Err(DsmlError::security(
                "DSMF payload checksum mismatch: the artifact is corrupted or was tampered with",
            ));
        }
        let n_vals = payload.len() / 8;
        let tensor_list = header
            .req("tensors")?
            .as_array()
            .ok_or_else(|| DsmlError::serialization("`tensors` must be an array"))?;
        if tensor_list.len() > limits.max_tensors {
            return Err(DsmlError::resource("too many tensors in artifact"));
        }
        let mut tensors = BTreeMap::new();
        for t in tensor_list {
            let name = t.req_str("name")?.to_string();
            let off = t.req_f64("offset")?;
            let len = t.req_f64("len")?;
            if off < 0.0 || len < 0.0 || off.fract() != 0.0 || len.fract() != 0.0 {
                return Err(DsmlError::serialization(format!(
                    "tensor `{name}` has invalid offset/len"
                )));
            }
            let (off, len) = (off as usize, len as usize);
            let end = off
                .checked_add(len)
                .ok_or_else(|| DsmlError::serialization("tensor offset overflow"))?;
            if end > n_vals {
                return Err(DsmlError::serialization(format!(
                    "tensor `{name}` points outside the payload"
                )));
            }
            let shape: Vec<usize> = t
                .req_vec_f64("shape")?
                .into_iter()
                .map(|v| v as usize)
                .collect();
            let prod = shape
                .iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b))
                .ok_or_else(|| DsmlError::serialization("shape overflow"))?;
            if prod != len {
                return Err(DsmlError::serialization(format!(
                    "tensor `{name}` shape {shape:?} does not match length {len}"
                )));
            }
            let data: Vec<f64> = payload[off * 8..end * 8]
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().expect("8 bytes")))
                .collect();
            tensors.insert(name, (shape, data));
        }
        let mut strings = BTreeMap::new();
        if let Some(o) = header.get("strings").and_then(|s| s.as_object()) {
            for (k, v) in o {
                let arr = v
                    .as_array()
                    .ok_or_else(|| DsmlError::serialization("string lists must be arrays"))?;
                strings.insert(
                    k.clone(),
                    arr.iter()
                        .map(|s| {
                            s.as_str().map(str::to_string).ok_or_else(|| {
                                DsmlError::serialization("string list items must be strings")
                            })
                        })
                        .collect::<Result<Vec<_>>>()?,
                );
            }
        }
        Ok(ModelArtifact {
            model_type: header.req_str("model_type")?.to_string(),
            schema_version: header.req_f64("schema_version")? as u32,
            metadata: header.get("metadata").cloned().unwrap_or_else(Json::object),
            tensors,
            strings,
        })
    }

    /// Write to disk.
    pub fn save(&self, path: &Path) -> Result<()> {
        std::fs::write(path, self.to_bytes())?;
        Ok(())
    }
    /// Write to disk plus a `.sig` side-car signature (HMAC-SHA256 or Ed25519, per the signer).
    pub fn save_signed(&self, path: &Path, signer: &Signer) -> Result<()> {
        let bytes = self.to_bytes();
        std::fs::write(path, &bytes)?;
        std::fs::write(sig_path(path), signer.sign(&bytes)?.encode())?;
        Ok(())
    }
    /// Load from disk (integrity-checked, unsigned).
    pub fn load(path: &Path) -> Result<Self> {
        Self::from_bytes(&read_limited(path, LoadLimits::default().max_total_bytes)?)
    }
    /// Load and verify the `.sig` side-car before parsing.
    pub fn load_verified(path: &Path, signer: &Signer) -> Result<Self> {
        let bytes = read_limited(path, LoadLimits::default().max_total_bytes)?;
        let sig = std::fs::read_to_string(sig_path(path)).map_err(|_| {
            DsmlError::security(format!("no signature file found for {}", path.display()))
        })?;
        signer.verify(&bytes, &Signature::decode(sig.trim())?)?;
        Self::from_bytes(&bytes)
    }
}

fn sig_path(path: &Path) -> std::path::PathBuf {
    let mut p = path.as_os_str().to_owned();
    p.push(".sig");
    p.into()
}

fn read_limited(path: &Path, limit: usize) -> Result<Vec<u8>> {
    let meta = std::fs::metadata(path)?;
    if meta.len() as usize > limit {
        return Err(DsmlError::resource(format!(
            "{} is larger than the {limit} byte load limit",
            path.display()
        )));
    }
    Ok(std::fs::read(path)?)
}

/// Models that can be saved to and restored from DSMF.
pub trait Persist: Sized {
    fn to_artifact(&self) -> Result<ModelArtifact>;
    fn from_artifact(artifact: &ModelArtifact) -> Result<Self>;

    fn save(&self, path: &Path) -> Result<()> {
        self.to_artifact()?.save(path)
    }
    fn load(path: &Path) -> Result<Self> {
        Self::from_artifact(&ModelArtifact::load(path)?)
    }
    fn save_signed(&self, path: &Path, signer: &Signer) -> Result<()> {
        self.to_artifact()?.save_signed(path, signer)
    }
    fn load_verified(path: &Path, signer: &Signer) -> Result<Self> {
        Self::from_artifact(&ModelArtifact::load_verified(path, signer)?)
    }
}

type Migration = Box<dyn Fn(ModelArtifact) -> Result<ModelArtifact> + Send + Sync>;

/// Registry of per-model schema migrations (`(model_type, from_version)` → upgrade fn).
#[derive(Default)]
pub struct MigrationRegistry {
    steps: BTreeMap<(String, u32), Migration>,
}

impl MigrationRegistry {
    pub fn register<F>(&mut self, model_type: &str, from_version: u32, f: F)
    where
        F: Fn(ModelArtifact) -> Result<ModelArtifact> + Send + Sync + 'static,
    {
        self.steps
            .insert((model_type.to_string(), from_version), Box::new(f));
    }
    /// Apply migrations until `target_version` is reached.
    pub fn migrate(&self, mut a: ModelArtifact, target_version: u32) -> Result<ModelArtifact> {
        while a.schema_version < target_version {
            let step = self
                .steps
                .get(&(a.model_type.clone(), a.schema_version))
                .ok_or_else(|| {
                    DsmlError::serialization(format!(
                        "no migration registered for `{}` schema v{}",
                        a.model_type, a.schema_version
                    ))
                })?;
            let from = a.schema_version;
            a = step(a)?;
            if a.schema_version <= from {
                return Err(DsmlError::serialization(
                    "migration did not advance the schema version",
                ));
            }
        }
        Ok(a)
    }
}

/// Creation time written into DSMF headers: `SOURCE_DATE_EPOCH` when set (the
/// reproducible-builds convention, so the same model always serialises to the same bytes),
/// otherwise the current time.
fn created_unix() -> u64 {
    std::env::var("SOURCE_DATE_EPOCH")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> ModelArtifact {
        let mut a = ModelArtifact::new("LinearRegression", 1);
        a.set_meta("fit_intercept", true);
        a.set_meta("n_features", 2usize);
        a.put_vec("coef", &[1.5, -2.0]);
        a.put_matrix(
            "w",
            &Matrix::from_rows(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap(),
        );
        a.put_strings("feature_names", &["age".to_string(), "income".to_string()]);
        a
    }

    #[test]
    fn roundtrip_and_tamper_detection() {
        let a = sample();
        let bytes = a.to_bytes();
        let b = ModelArtifact::from_bytes(&bytes).unwrap();
        assert_eq!(a, b);
        let mut bad = bytes.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        assert!(matches!(
            ModelArtifact::from_bytes(&bad),
            Err(DsmlError::Security(_))
        ));
        assert!(ModelArtifact::from_bytes(b"PK\x03\x04 pickle?").is_err());
        let mut future = bytes.clone();
        future[4] = 99;
        assert!(ModelArtifact::from_bytes(&future)
            .unwrap_err()
            .to_string()
            .contains("upgrade"));
    }

    #[test]
    fn signed_files_and_migrations() {
        let dir = std::env::temp_dir().join(format!("dsml_ser_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("m.dsmf");
        let signer = Signer::new("registry", &[3u8; 32]).unwrap();
        sample().save_signed(&p, &signer).unwrap();
        assert!(ModelArtifact::load_verified(&p, &signer).is_ok());
        let other = Signer::new("registry", &[4u8; 32]).unwrap();
        assert!(ModelArtifact::load_verified(&p, &other).is_err());
        std::fs::remove_dir_all(&dir).ok();

        let mut reg = MigrationRegistry::default();
        reg.register("LinearRegression", 1, |mut a| {
            a.set_meta("positive", false);
            a.schema_version = 2;
            Ok(a)
        });
        let m = reg.migrate(sample(), 2).unwrap();
        assert_eq!(m.schema_version, 2);
        assert!(reg.migrate(sample(), 3).is_err());
    }
}
