//! Cloud object storage for DSML models and datasets.
//!
//! ```no_run
//! # fn main() -> dsml_core::Result<()> {
//! let store = dsml_cloud::CloudStore::from_url("s3://ml-models/prod")?;
//! store.upload_artifact(std::path::Path::new("model.dsmf"), "price/v3/model.dsmf")?;
//! let model = store.load_model("price/v3/model.dsmf", None)?; // verify with Some(&signer)
//! let train = store.read_frame("datasets/train.parquet")?;
//! # Ok(()) }
//! ```
//!
//! URLs: `s3://bucket/prefix`, `az://container/prefix` (or `abfss://`), `gs://bucket/prefix`,
//! `file:///absolute/dir` and `memory://`. Credentials come from the provider's standard
//! environment variables and instance/workload identity (`AWS_*`, `AZURE_STORAGE_*`,
//! `GOOGLE_*` / `GOOGLE_APPLICATION_CREDENTIALS`); none are read from or written to DSML files.
//! Downloads are size-limited and models are loaded through DSML's integrity-checked (and,
//! with a signer, signature-verified) loader.

use dsml::backend::RustBackend;
use dsml_core::{DsmlError, Result};
use dsml_data::DataFrame;
use dsml_security::Signer;
use futures::TryStreamExt;
use object_store::{path::Path as ObjPath, ObjectStore, PutPayload};
use std::path::Path;
use std::sync::Arc;

/// Largest object `get` will download (1 GiB).
pub const MAX_OBJECT_BYTES: usize = 1 << 30;

fn err(e: impl std::fmt::Display) -> DsmlError {
    DsmlError::Io(format!("object store: {e}"))
}

/// A bucket/container (plus prefix) on any supported object store.
pub struct CloudStore {
    store: Arc<dyn ObjectStore>,
    prefix: ObjPath,
    rt: tokio::runtime::Runtime,
}

impl CloudStore {
    /// Open a store from a URL (see the crate docs).
    pub fn from_url(url: &str) -> Result<Self> {
        let parsed = url::Url::parse(url).map_err(err)?;
        let (store, prefix): (Arc<dyn ObjectStore>, String) = match parsed.scheme() {
            "s3" | "s3a" => (
                Arc::new(
                    object_store::aws::AmazonS3Builder::from_env()
                        .with_url(url)
                        .build()
                        .map_err(err)?,
                ),
                parsed.path().to_string(),
            ),
            "az" | "azure" | "abfs" | "abfss" => (
                Arc::new(
                    object_store::azure::MicrosoftAzureBuilder::from_env()
                        .with_url(url)
                        .build()
                        .map_err(err)?,
                ),
                parsed.path().to_string(),
            ),
            "gs" => (
                Arc::new(
                    object_store::gcp::GoogleCloudStorageBuilder::from_env()
                        .with_url(url)
                        .build()
                        .map_err(err)?,
                ),
                parsed.path().to_string(),
            ),
            "file" => {
                let dir = parsed.to_file_path().map_err(|_| err("bad file:// URL"))?;
                std::fs::create_dir_all(&dir)?;
                (
                    Arc::new(
                        object_store::local::LocalFileSystem::new_with_prefix(dir).map_err(err)?,
                    ),
                    String::new(),
                )
            }
            "memory" => (
                Arc::new(object_store::memory::InMemory::new()),
                String::new(),
            ),
            s => {
                return Err(DsmlError::invalid(format!(
                    "unsupported object store scheme '{s}'"
                )))
            }
        };
        Ok(CloudStore {
            store,
            prefix: ObjPath::from(prefix.trim_matches('/')),
            rt: tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .map_err(err)?,
        })
    }

    fn key(&self, key: &str) -> Result<ObjPath> {
        if key.split('/').any(|p| p == ".." || p == ".") {
            return Err(DsmlError::invalid(format!(
                "refusing relative path segments in '{key}'"
            )));
        }
        let mut p = self.prefix.clone();
        for part in key.split('/').filter(|s| !s.is_empty()) {
            p = p.child(part);
        }
        Ok(p)
    }

    pub fn put(&self, key: &str, bytes: Vec<u8>) -> Result<()> {
        let k = self.key(key)?;
        self.rt
            .block_on(self.store.put(&k, PutPayload::from(bytes)))
            .map_err(err)?;
        Ok(())
    }

    pub fn get(&self, key: &str) -> Result<Vec<u8>> {
        let k = self.key(key)?;
        self.rt.block_on(async {
            let r = self.store.get(&k).await.map_err(err)?;
            if r.meta.size > MAX_OBJECT_BYTES {
                return Err(DsmlError::resource(format!(
                    "{key} is larger than {MAX_OBJECT_BYTES} bytes"
                )));
            }
            Ok(r.bytes().await.map_err(err)?.to_vec())
        })
    }

    pub fn exists(&self, key: &str) -> Result<bool> {
        let k = self.key(key)?;
        match self.rt.block_on(self.store.head(&k)) {
            Ok(_) => Ok(true),
            Err(object_store::Error::NotFound { .. }) => Ok(false),
            Err(e) => Err(err(e)),
        }
    }

    pub fn delete(&self, key: &str) -> Result<()> {
        let k = self.key(key)?;
        self.rt.block_on(self.store.delete(&k)).map_err(err)
    }

    /// Keys under `prefix`, relative to the store's prefix.
    pub fn list(&self, prefix: &str) -> Result<Vec<String>> {
        let k = self.key(prefix)?;
        let base = self.prefix.as_ref().len();
        let metas: Vec<_> = self
            .rt
            .block_on(self.store.list(Some(&k)).try_collect())
            .map_err(err)?;
        let mut out: Vec<String> = metas
            .into_iter()
            .map(|m| {
                m.location.as_ref()[base..]
                    .trim_start_matches('/')
                    .to_string()
            })
            .collect();
        out.sort();
        Ok(out)
    }

    /// Upload a model artifact and, if present, its `.sig` side-car.
    pub fn upload_artifact(&self, local: &Path, key: &str) -> Result<()> {
        self.put(key, std::fs::read(local)?)?;
        let mut sig = local.as_os_str().to_owned();
        sig.push(".sig");
        let sig = std::path::PathBuf::from(sig);
        if sig.exists() {
            self.put(&format!("{key}.sig"), std::fs::read(sig)?)?;
        }
        Ok(())
    }

    /// Download a model (and its signature) to a private temporary directory and load it,
    /// verifying the signature when `signer` is given.
    pub fn load_model(&self, key: &str, signer: Option<&Signer>) -> Result<RustBackend> {
        let dir = std::env::temp_dir().join(format!(
            "dsml-cloud-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("model.dsmf");
        let result = (|| {
            std::fs::write(&path, self.get(key)?)?;
            if signer.is_some() {
                std::fs::write(dir.join("model.dsmf.sig"), self.get(&format!("{key}.sig"))?)?;
            }
            RustBackend::load(&path, signer)
        })();
        let _ = std::fs::remove_dir_all(&dir);
        result
    }

    /// Read a CSV, Parquet or Arrow dataset (chosen by extension).
    pub fn read_frame(&self, key: &str) -> Result<DataFrame> {
        let bytes = self.get(key)?;
        let lower = key.to_ascii_lowercase();
        if lower.ends_with(".parquet") || lower.ends_with(".pq") {
            dsml_data::read_parquet(&bytes)
        } else if lower.ends_with(".arrow")
            || lower.ends_with(".feather")
            || lower.ends_with(".ipc")
        {
            dsml_data::arrow_ipc::read_arrow_ipc(&bytes)
        } else {
            let text = String::from_utf8(bytes)
                .map_err(|_| DsmlError::invalid(format!("{key} is not UTF-8 CSV")))?;
            dsml_data::read_csv_str(&text, &dsml_data::CsvOptions::default())
        }
    }

    /// Write a dataset as Parquet (Snappy).
    pub fn write_parquet(&self, key: &str, df: &DataFrame) -> Result<()> {
        self.put(
            key,
            dsml_data::write_parquet(df, dsml_data::ParquetCodec::Snappy)?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml::backend::MLBackend;
    use dsml_core::{Matrix, Params};

    #[test]
    fn round_trips_models_and_data_through_local_and_memory_stores() {
        let dir = std::env::temp_dir().join(format!("dsml-cloud-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let url = url::Url::from_directory_path(&dir).unwrap().to_string();
        for store in [
            CloudStore::from_url(&url).unwrap(),
            CloudStore::from_url("memory://").unwrap(),
        ] {
            let x = Matrix::from_fn(30, 2, |i, j| (i * (j + 1)) as f64);
            let y: Vec<f64> = (0..30).map(|i| 2.0 * i as f64).collect();
            let mut b = RustBackend::new("LinearRegression", &Params::new()).unwrap();
            b.fit(&x, &y).unwrap();
            let local = dir.join("m.dsmf");
            std::fs::create_dir_all(&dir).unwrap();
            let key = Signer::new("k", &[9u8; 32]).unwrap();
            b.save(&local, Some(&key)).unwrap();
            store
                .upload_artifact(&local, "models/price/v1/model.dsmf")
                .unwrap();
            assert!(store.exists("models/price/v1/model.dsmf.sig").unwrap());
            let loaded = store
                .load_model("models/price/v1/model.dsmf", Some(&key))
                .unwrap();
            assert_eq!(loaded.predict(&x).unwrap().len(), 30);
            // a tampered object fails verification
            let mut bytes = store.get("models/price/v1/model.dsmf").unwrap();
            let n = bytes.len();
            bytes[n - 3] ^= 1;
            store.put("models/price/v1/model.dsmf", bytes).unwrap();
            assert!(store
                .load_model("models/price/v1/model.dsmf", Some(&key))
                .is_err());
            let df = dsml_data::read_csv_str("a,b\n1,x\n2,y\n", &dsml_data::CsvOptions::default())
                .unwrap();
            store.write_parquet("data/t.parquet", &df).unwrap();
            assert_eq!(store.read_frame("data/t.parquet").unwrap(), df);
            assert_eq!(
                store.list("data").unwrap(),
                vec!["data/t.parquet".to_string()]
            );
            assert!(store.get("../escape").is_err());
            store.delete("data/t.parquet").unwrap();
            assert!(!store.exists("data/t.parquet").unwrap());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
