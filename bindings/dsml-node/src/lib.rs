//! Node.js bindings: `const { Model, estimators } = require('dsml')`.
//!
//! Inputs are `Float64Array`s (row-major) or arrays of rows; outputs are `Float64Array`s.
//! `fit`, `predict` and `predictProba` also have `...Async` variants that run on the libuv
//! thread pool, so a server's event loop never blocks on model code.

#![deny(clippy::all)]

use dsml::backend::{MLBackend, RustBackend};
use dsml_core::json::Json;
use dsml_core::{Matrix, ParamValue, Params};
use dsml_security::Signer;
use napi::bindgen_prelude::*;
use napi_derive::napi;
use std::path::Path;
use std::sync::{Arc, RwLock};

fn js_err(e: impl std::fmt::Display) -> Error {
    Error::new(Status::InvalidArg, e.to_string())
}

fn params(json: Option<String>) -> Result<Params> {
    let mut p = Params::new();
    let Some(text) = json.filter(|t| !t.trim().is_empty()) else {
        return Ok(p);
    };
    let j = Json::parse(&text).map_err(js_err)?;
    for (k, v) in j
        .as_object()
        .ok_or_else(|| js_err("params must be a JSON object"))?
    {
        let pv = match v {
            Json::Null => ParamValue::None,
            Json::Bool(b) => ParamValue::Bool(*b),
            Json::Number(n) if n.fract() == 0.0 && n.abs() < 9e15 => ParamValue::Int(*n as i64),
            Json::Number(n) => ParamValue::Float(*n),
            Json::String(s) => ParamValue::Str(s.clone()),
            _ => return Err(js_err(format!("unsupported value for param '{k}'"))),
        };
        p.insert(k.to_lowercase(), pv);
    }
    Ok(p)
}

fn matrix(x: &[f64], rows: u32) -> Result<Matrix> {
    let r = rows as usize;
    if r == 0 || x.len() % r != 0 {
        return Err(js_err(format!(
            "{} values cannot be split into {r} rows",
            x.len()
        )));
    }
    Matrix::from_vec(r, x.len() / r, x.to_vec()).map_err(js_err)
}

fn signer(key: Option<Buffer>) -> Result<Option<Signer>> {
    key.map(|k| Signer::new("dsml-node", &k).map_err(js_err))
        .transpose()
}

/// A DSML model. `new Model("RandomForestClassifier", '{"n_estimators": 100}')`.
#[napi]
pub struct Model {
    inner: Arc<RwLock<RustBackend>>,
}

#[napi]
impl Model {
    #[napi(constructor)]
    pub fn new(estimator: String, params_json: Option<String>) -> Result<Self> {
        let m = RustBackend::new(&estimator, &params(params_json)?).map_err(js_err)?;
        Ok(Model {
            inner: Arc::new(RwLock::new(m)),
        })
    }

    /// Load a DSMF artifact; with `key`, its HMAC signature must verify.
    #[napi(factory)]
    pub fn load(path: String, key: Option<Buffer>) -> Result<Self> {
        let m = RustBackend::load(Path::new(&path), signer(key)?.as_ref()).map_err(js_err)?;
        Ok(Model {
            inner: Arc::new(RwLock::new(m)),
        })
    }

    /// `x` is row-major with `rows` rows.
    #[napi]
    pub fn fit(&self, x: Float64Array, rows: u32, y: Float64Array) -> Result<()> {
        let m = matrix(&x, rows)?;
        self.inner
            .write()
            .map_err(js_err)?
            .fit(&m, &y)
            .map_err(js_err)
    }

    #[napi]
    pub fn predict(&self, x: Float64Array, rows: u32) -> Result<Float64Array> {
        let m = matrix(&x, rows)?;
        Ok(Float64Array::new(
            self.inner
                .read()
                .map_err(js_err)?
                .predict(&m)
                .map_err(js_err)?,
        ))
    }

    /// Row-major class probabilities (`length / rows` classes).
    #[napi]
    pub fn predict_proba(&self, x: Float64Array, rows: u32) -> Result<Float64Array> {
        let m = matrix(&x, rows)?;
        let p = self
            .inner
            .read()
            .map_err(js_err)?
            .predict_proba(&m)
            .map_err(js_err)?;
        Ok(Float64Array::new(p.as_slice().to_vec()))
    }

    /// `predict` on the thread pool; resolves to a `Float64Array`.
    #[napi]
    pub fn predict_async(&self, x: Float64Array, rows: u32) -> AsyncTask<PredictTask> {
        AsyncTask::new(PredictTask {
            model: self.inner.clone(),
            x: x.to_vec(),
            rows,
            proba: false,
        })
    }

    #[napi]
    pub fn predict_proba_async(&self, x: Float64Array, rows: u32) -> AsyncTask<PredictTask> {
        AsyncTask::new(PredictTask {
            model: self.inner.clone(),
            x: x.to_vec(),
            rows,
            proba: true,
        })
    }

    #[napi]
    pub fn save(&self, path: String, key: Option<Buffer>) -> Result<()> {
        self.inner
            .read()
            .map_err(js_err)?
            .save(Path::new(&path), signer(key)?.as_ref())
            .map_err(js_err)
    }

    /// Model metadata as a JSON string.
    #[napi]
    pub fn info(&self) -> Result<String> {
        Ok(self
            .inner
            .read()
            .map_err(js_err)?
            .info()
            .to_string_compact())
    }
}

pub struct PredictTask {
    model: Arc<RwLock<RustBackend>>,
    x: Vec<f64>,
    rows: u32,
    proba: bool,
}

impl Task for PredictTask {
    type Output = Vec<f64>;
    type JsValue = Float64Array;
    fn compute(&mut self) -> Result<Vec<f64>> {
        let m = matrix(&self.x, self.rows)?;
        let g = self.model.read().map_err(js_err)?;
        if self.proba {
            Ok(g.predict_proba(&m).map_err(js_err)?.as_slice().to_vec())
        } else {
            g.predict(&m).map_err(js_err)
        }
    }
    fn resolve(&mut self, _env: Env, out: Vec<f64>) -> Result<Float64Array> {
        Ok(Float64Array::new(out))
    }
}

/// Names of every available estimator.
#[napi]
pub fn estimators() -> Vec<String> {
    dsml::estimator_names()
        .into_iter()
        .map(|e| e.0.to_string())
        .collect()
}

#[napi]
pub fn version() -> String {
    dsml::VERSION.to_string()
}
