//! The `MLBackend` contract used by MLPilot, and its native Rust implementation.
//!
//! MLPilot talks to an abstract backend (`fit`, `predict`, `predict_proba`, `evaluate`, `save`, `load`,
//! `info`). [`RustBackend`] implements it on top of DSML; the Python package in `python/dsml_mlpilot`
//! mirrors the same contract and adds a scikit-learn backend, so a project switches engines by changing
//! `backend:` in `mlpilot.yaml`.
//!
//! Persistence: **every** registered model saves to the signed, declarative DSMF format through its
//! plain-data state (`dsml_core::state`). Loading never executes code. Artifacts written by DSML 0.1's
//! per-model loaders (schema 1) still load.

use crate::registry::make_estimator;
use dsml_core::json::Json;
use dsml_core::{DsmlError, Estimator, Matrix, Params, Result};
use dsml_learn::model_selection::cross_val_score;
use dsml_security::envelope::{self, KeyWrapper};
use dsml_security::{Signature, Signer};
use dsml_serialization::state_codec::{
    estimator_from_artifact, estimator_to_artifact, is_state_artifact,
};
use dsml_serialization::ModelArtifact;
use std::path::{Path, PathBuf};

/// Backend contract shared with MLPilot.
pub trait MLBackend {
    fn backend_name(&self) -> &'static str;
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()>;
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>>;
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix>;
    /// Cross-validated scores of the configured (unfitted) model.
    fn evaluate(&self, x: &Matrix, y: &[f64], folds: usize, scoring: &str) -> Result<Vec<f64>>;
    fn save(&self, path: &Path, signer: Option<&Signer>) -> Result<()>;
    fn info(&self) -> Json;
}

/// Load a fitted estimator from any DSMF artifact (state-encoded or legacy schema 1).
pub fn load_estimator_artifact(a: &ModelArtifact) -> Result<Box<dyn Estimator>> {
    crate::register_all();
    if is_state_artifact(a) {
        estimator_from_artifact(a)
    } else {
        dsml_learn::persist::load_estimator(a)
    }
}

/// Run model code on loaded parameters, converting a panic (for example an out-of-range index in a
/// corrupted, unsigned artifact) into an error instead of aborting the host process.
pub(crate) fn guarded<T>(what: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|_| {
        Err(DsmlError::invalid(format!(
            "{what} failed on inconsistent model state (corrupt or tampered artifact?)"
        )))
    })
}

/// `path` with `suffix` appended to the file name.
pub fn sidecar(path: &Path, suffix: &str) -> PathBuf {
    let mut p = path.as_os_str().to_owned();
    p.push(suffix);
    p.into()
}

/// The text of the `.sig` side-car of a model file.
pub fn read_signature(path: &Path) -> Result<String> {
    let p = sidecar(path, ".sig");
    std::fs::read_to_string(&p)
        .map_err(|e| DsmlError::security(format!("no signature: cannot read {}: {e}", p.display())))
}

/// Native DSML backend.
#[derive(Clone)]
pub struct RustBackend {
    pub model_name: String,
    pub params: Params,
    /// Column names the model was trained on (stored in saved artifacts).
    pub feature_names: Option<Vec<String>>,
    model: Box<dyn Estimator>,
    fitted: bool,
}

impl RustBackend {
    pub fn new(model_name: &str, params: &Params) -> Result<Self> {
        let model = make_estimator(model_name, params)?;
        Ok(RustBackend {
            model_name: model.name().to_string(),
            params: params.clone(),
            feature_names: None,
            model,
            fitted: false,
        })
    }
    /// Load a fitted model; verifies the detached signature when a signer is given.
    pub fn load(path: &Path, signer: Option<&Signer>) -> Result<Self> {
        Self::load_with(path, signer, None)
    }
    /// Like [`load`](Self::load), and decrypts the file first if it is encrypted. The signature covers
    /// the decrypted model.
    pub fn load_with(
        path: &Path,
        signer: Option<&Signer>,
        keys: Option<&dyn KeyWrapper>,
    ) -> Result<Self> {
        use std::io::Read;
        let mut head = [0u8; 8];
        let encrypted = std::fs::File::open(path)?.read_exact(&mut head).is_ok()
            && envelope::is_encrypted(&head);
        if encrypted {
            let sig = signer.map(|_| read_signature(path)).transpose()?;
            let bytes = std::fs::read(path)?;
            return Self::from_bytes(&bytes, signer.zip(sig.as_deref()), keys);
        }
        Self::from_artifact(&match signer {
            Some(s) => ModelArtifact::load_verified(path, s)?,
            None => ModelArtifact::load(path)?,
        })
    }
    /// Load from memory: decrypt if necessary, check the signature if one is given with its
    /// verifier, then parse.
    pub fn from_bytes(
        bytes: &[u8],
        signature: Option<(&Signer, &str)>,
        keys: Option<&dyn KeyWrapper>,
    ) -> Result<Self> {
        let decrypted;
        let plain = if envelope::is_encrypted(bytes) {
            let keys = keys.ok_or_else(|| {
                DsmlError::security(format!(
                    "the model is encrypted with the key `{}`: supply it (command line: \
                     DSML_ENCRYPTION_KEY_FILE)",
                    envelope::key_id(bytes).unwrap_or_default()
                ))
            })?;
            decrypted = envelope::decrypt(bytes, keys)?;
            &decrypted
        } else {
            bytes
        };
        if let Some((signer, sig)) = signature {
            signer.verify(plain, &Signature::decode(sig.trim())?)?;
        }
        Self::from_artifact(&ModelArtifact::from_bytes(plain)?)
    }
    /// Save encrypted, and signed when a signer is given (`.sig` side-car over the decrypted model).
    pub fn save_encrypted(
        &self,
        path: &Path,
        signer: Option<&Signer>,
        keys: &dyn KeyWrapper,
    ) -> Result<()> {
        self.check_fitted()?;
        let plain = self.artifact()?.to_bytes();
        if let Some(s) = signer {
            std::fs::write(sidecar(path, ".sig"), s.sign(&plain)?.encode())?;
        }
        Ok(std::fs::write(path, envelope::encrypt(&plain, keys)?)?)
    }
    fn artifact(&self) -> Result<ModelArtifact> {
        let mut a = estimator_to_artifact(self.model.as_ref())?;
        if let Some(f) = &self.feature_names {
            a.strings.insert("feature_names".into(), f.clone());
        }
        Ok(a)
    }
    fn from_artifact(a: &ModelArtifact) -> Result<Self> {
        let model = load_estimator_artifact(a)?;
        Ok(RustBackend {
            model_name: a.model_type.clone(),
            params: model.get_params(),
            feature_names: a.strings.get("feature_names").cloned(),
            model,
            fitted: true,
        })
    }
    /// Whether this model's fitted state can be saved (true for every DSML estimator).
    pub fn is_persistable(&self) -> bool {
        !self.fitted || self.model.save_state().is_ok()
    }
    pub fn estimator(&self) -> &dyn Estimator {
        self.model.as_ref()
    }
    /// Out-of-core training with `partial_fit` (see [`crate::stream`]).
    pub fn fit_stream(
        &mut self,
        source: &crate::stream::Source,
        cfg: &crate::stream::StreamConfig,
    ) -> Result<crate::stream::StreamReport> {
        let r = crate::stream::fit_stream(self.model.as_mut(), source, cfg)?;
        self.fitted = true;
        self.feature_names = Some(r.features.clone());
        Ok(r)
    }
    fn check_fitted(&self) -> Result<()> {
        if self.fitted {
            Ok(())
        } else {
            Err(DsmlError::not_fitted(&self.model_name))
        }
    }
}

impl MLBackend for RustBackend {
    fn backend_name(&self) -> &'static str {
        "dsml"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        self.model.fit(x, y)?;
        self.fitted = true;
        Ok(())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        self.check_fitted()?;
        guarded("predict", || self.model.predict(x))
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.check_fitted()?;
        guarded("predict_proba", || self.model.predict_proba(x))
    }
    fn evaluate(&self, x: &Matrix, y: &[f64], folds: usize, scoring: &str) -> Result<Vec<f64>> {
        cross_val_score(self.model.as_ref(), x, y, folds, scoring)
    }
    fn save(&self, path: &Path, signer: Option<&Signer>) -> Result<()> {
        self.check_fitted()?;
        let a = self.artifact()?;
        match signer {
            Some(s) => a.save_signed(path, s),
            None => a.save(path),
        }
    }
    fn info(&self) -> Json {
        let e = self.model.as_ref();
        let mut params = Json::object();
        for (k, v) in e.get_params() {
            params.insert(k, Json::String(format!("{v:?}")));
        }
        Json::object()
            .with("backend", "dsml")
            .with("version", crate::VERSION)
            .with("model", self.model_name.as_str())
            .with("fitted", self.fitted)
            .with("persistable", self.is_persistable())
            .with("is_classifier", e.is_classifier())
            .with("params", params)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::params;
    #[test]
    fn backend_roundtrip_signed() {
        let (x, y) = dsml_data::datasets::make_classification(150, 4, 3, 2, 1.5, 0);
        let mut b = RustBackend::new(
            "randomforestclassifier",
            &params! { "n_estimators" => 15usize },
        )
        .unwrap();
        assert!(b.predict(&x).is_err());
        let cv = b.evaluate(&x, &y, 3, "accuracy").unwrap();
        assert_eq!(cv.len(), 3);
        b.fit(&x, &y).unwrap();
        b.feature_names = Some((0..4).map(|i| format!("f{i}")).collect());
        let p = b.predict(&x).unwrap();
        let dir = std::env::temp_dir().join(format!("dsml_backend_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.dsmf");
        let signer = Signer::new("test", &[7u8; 32]).unwrap();
        b.save(&path, Some(&signer)).unwrap();
        let l = RustBackend::load(&path, Some(&signer)).unwrap();
        assert_eq!(l.predict(&x).unwrap(), p);
        assert_eq!(l.feature_names.as_ref().unwrap()[3], "f3");
        let other = Signer::new("test", &[8u8; 32]).unwrap();
        assert!(
            RustBackend::load(&path, Some(&other)).is_err(),
            "wrong key must fail verification"
        );
        // models outside dsml-learn persist too (neural network weights, nested AutoML models)
        let mut mlp =
            RustBackend::new("MLPClassifier", &params! { "max_iter" => 30usize }).unwrap();
        mlp.fit(&x, &y).unwrap();
        assert!(mlp.is_persistable());
        mlp.save(&path, None).unwrap();
        let back = RustBackend::load(&path, None).unwrap();
        assert_eq!(back.predict(&x).unwrap(), mlp.predict(&x).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(b.info().get("fitted").unwrap().as_bool(), Some(true));
    }
}
