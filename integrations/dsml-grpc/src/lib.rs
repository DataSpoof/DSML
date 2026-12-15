//! gRPC inference for DSML models (`proto/dsml.proto`, package `dsml.v1`).
//!
//! The service loads the production version of each named model from a `dsml-serve` model
//! registry (SHA-256 pinned, optionally signature-verified) and answers `Predict` and
//! `ListModels`. Authentication: a bearer token in the `authorization` metadata, compared in
//! constant time; run behind mTLS or a service mesh for transport security, or configure
//! `tonic` TLS on the server builder.
//!
//! ```no_run
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let svc = dsml_grpc::InferenceService::from_registry("registry".as_ref(), &["price"], None, Some("token...".into()))?;
//! tonic::transport::Server::builder()
//!     .add_service(dsml_grpc::proto::inference_server::InferenceServer::new(svc))
//!     .serve("0.0.0.0:50051".parse()?)
//!     .await?;
//! # Ok(()) }
//! ```

use dsml::backend::{MLBackend, RustBackend};
use dsml_core::Matrix;
use dsml_security::Signer;
use dsml_serve::ModelRegistry;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use tonic::{Request, Response, Status};

#[allow(clippy::result_large_err)] // tonic-generated code returns tonic::Status
pub mod proto {
    tonic::include_proto!("dsml.v1");
}

use proto::inference_server::Inference;
use proto::{
    ListModelsRequest, ListModelsResponse, ModelInfo, PredictRequest, PredictResponse, Row,
};

/// Largest number of rows accepted in one request.
pub const MAX_ROWS: usize = 10_000;

struct Loaded {
    version: u32,
    backend: RustBackend,
}

/// The gRPC service.
#[derive(Clone)]
pub struct InferenceService {
    models: Arc<BTreeMap<String, Loaded>>,
    token: Option<String>,
}

impl InferenceService {
    /// Load the production version of each of `models` from the registry at `root`.
    pub fn from_registry(
        root: &Path,
        models: &[&str],
        signer: Option<&Signer>,
        token: Option<String>,
    ) -> dsml_core::Result<Self> {
        let reg = ModelRegistry::open(root)?;
        let mut m = BTreeMap::new();
        for name in models {
            let v = reg.production(name)?.ok_or_else(|| {
                dsml_core::DsmlError::invalid(format!("{name} has no production version"))
            })?;
            m.insert(
                name.to_string(),
                Loaded {
                    version: v.version,
                    backend: reg.load(name, v.version, signer)?,
                },
            );
        }
        if token.as_ref().is_some_and(|t| t.len() < 16) {
            return Err(dsml_core::DsmlError::security(
                "the API token must be at least 16 characters",
            ));
        }
        Ok(InferenceService {
            models: Arc::new(m),
            token,
        })
    }

    #[allow(clippy::result_large_err)] // tonic::Status is the gRPC API error type
    fn check<T>(&self, req: &Request<T>) -> Result<(), Status> {
        let Some(tok) = &self.token else {
            return Ok(());
        };
        let want = format!("Bearer {tok}");
        let got = req
            .metadata()
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if dsml_security::crypto::constant_time_eq(got.as_bytes(), want.as_bytes()) {
            Ok(())
        } else {
            Err(Status::unauthenticated("missing or wrong bearer token"))
        }
    }
}

#[tonic::async_trait]
impl Inference for InferenceService {
    async fn predict(
        &self,
        req: Request<PredictRequest>,
    ) -> Result<Response<PredictResponse>, Status> {
        self.check(&req)?;
        let r = req.into_inner();
        let m = self
            .models
            .get(&r.model)
            .ok_or_else(|| Status::not_found(format!("no model named '{}'", r.model)))?;
        if r.rows.is_empty() || r.rows.len() > MAX_ROWS {
            return Err(Status::invalid_argument(format!(
                "send between 1 and {MAX_ROWS} rows"
            )));
        }
        let x = Matrix::from_rows(r.rows.into_iter().map(|row| row.values).collect())
            .map_err(|e| Status::invalid_argument(e.to_string()))?;
        let models = self.models.clone();
        let name = r.model.clone();
        let want_proba = r.proba;
        // model code is CPU-bound: keep it off the async reactor
        let (preds, proba) = tokio::task::spawn_blocking(move || {
            let m = &models[&name];
            let p = m.backend.predict(&x)?;
            let pr = if want_proba {
                Some(m.backend.predict_proba(&x)?)
            } else {
                None
            };
            Ok::<_, dsml_core::DsmlError>((p, pr))
        })
        .await
        .map_err(|e| Status::internal(e.to_string()))?
        .map_err(|e| Status::invalid_argument(e.to_string()))?;
        Ok(Response::new(PredictResponse {
            model: r.model,
            version: m.version,
            predictions: preds,
            proba: proba
                .map(|p| {
                    (0..p.nrows())
                        .map(|i| Row {
                            values: p.row(i).to_vec(),
                        })
                        .collect()
                })
                .unwrap_or_default(),
        }))
    }

    async fn list_models(
        &self,
        req: Request<ListModelsRequest>,
    ) -> Result<Response<ListModelsResponse>, Status> {
        self.check(&req)?;
        Ok(Response::new(ListModelsResponse {
            models: self
                .models
                .iter()
                .map(|(n, m)| ModelInfo {
                    name: n.clone(),
                    version: m.version,
                    model_type: m.backend.model_name.clone(),
                    features: m.backend.feature_names.clone().unwrap_or_default(),
                })
                .collect(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Params;
    use proto::inference_client::InferenceClient;
    use proto::inference_server::InferenceServer;

    #[tokio::test(flavor = "multi_thread")]
    async fn serves_predictions_over_grpc_with_auth() {
        let dir = std::env::temp_dir().join(format!("dsml-grpc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let x = Matrix::from_fn(40, 2, |i, j| (i + j) as f64);
        let y: Vec<f64> = (0..40).map(|i| 3.0 * i as f64).collect();
        let mut b = RustBackend::new("LinearRegression", &Params::new()).unwrap();
        b.fit(&x, &y).unwrap();
        b.save(&dir.join("m.dsmf"), None).unwrap();
        let reg = ModelRegistry::init(
            &dir.join("reg"),
            dsml_serve::Policy {
                required_approvals: 0,
                ..Default::default()
            },
        )
        .unwrap();
        reg.register("price", &dir.join("m.dsmf"), None, None, "ci", "")
            .unwrap();
        reg.transition("price", 1, dsml_serve::Stage::Production, "ci")
            .unwrap();
        let token = "grpc-token-0123456789".to_string();
        let svc = InferenceService::from_registry(
            &dir.join("reg"),
            &["price"],
            None,
            Some(token.clone()),
        )
        .unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(
            tonic::transport::Server::builder()
                .add_service(InferenceServer::new(svc))
                .serve_with_incoming(tokio_stream::wrappers::TcpListenerStream::new(listener)),
        );
        let mut client = InferenceClient::connect(format!("http://{addr}"))
            .await
            .unwrap();
        let req = || PredictRequest {
            model: "price".into(),
            rows: vec![Row {
                values: vec![10.0, 11.0],
            }],
            proba: false,
        };
        let denied = client.predict(req()).await.unwrap_err();
        assert_eq!(denied.code(), tonic::Code::Unauthenticated);
        let mut r = Request::new(req());
        r.metadata_mut()
            .insert("authorization", format!("Bearer {token}").parse().unwrap());
        let out = client.predict(r).await.unwrap().into_inner();
        assert_eq!(out.version, 1);
        assert!(
            (out.predictions[0] - 30.0).abs() < 1e-6,
            "{:?}",
            out.predictions
        );
        let mut r = Request::new(PredictRequest {
            model: "nope".into(),
            rows: vec![],
            proba: false,
        });
        r.metadata_mut()
            .insert("authorization", format!("Bearer {token}").parse().unwrap());
        assert_eq!(
            client.predict(r).await.unwrap_err().code(),
            tonic::Code::NotFound
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
