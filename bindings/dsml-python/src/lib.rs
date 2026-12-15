//! `dsml_native` — in-process Python bindings for DSML.
//!
//! Exposes the same contract as the CLI-backed `RustBackend` in `python/dsml_mlpilot`, without
//! subprocesses or temporary files. Two input paths:
//!
//! * `fit` / `predict` / `predict_proba` take lists of rows (no NumPy needed);
//! * `fit_buffer` / `predict_buffer` / `predict_proba_buffer` take any object exposing the
//!   Python buffer protocol with float64 items (a C-contiguous NumPy array, `array.array('d')`,
//!   a `memoryview`). The data is read straight from the buffer with a single memcpy into DSML's
//!   matrix, with no per-element Python objects. Results come back as `bytes` of little-endian
//!   float64 plus the shape, which `numpy.frombuffer` wraps without another copy.
//!
//! The buffer API needs the full (non-limited) C API, so wheels are built per Python version.
//!
//! Build: `pip install maturin && maturin develop --release` inside `bindings/dsml-python`.

// pyo3 0.22's #[pymethods] expansion trips this lint on newer clippy (PyResult -> PyResult).
#![allow(clippy::useless_conversion)]

use dsml::backend::{MLBackend, RustBackend};
use dsml_core::{Matrix, ParamValue, Params};
use dsml_security::Signer;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use std::path::Path;

fn err(e: dsml_core::DsmlError) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn to_matrix(rows: Vec<Vec<f64>>) -> PyResult<Matrix> {
    Matrix::from_rows(rows).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Read a float64 buffer of the given rank (1 or 2) with one copy; returns (shape, data).
fn read_buffer(obj: &Bound<'_, PyAny>, rank: usize) -> PyResult<(Vec<usize>, Vec<f64>)> {
    let buf: PyBuffer<f64> = PyBuffer::get_bound(obj).map_err(|_| {
        PyValueError::new_err(
            "expected a float64 buffer (for example numpy.ascontiguousarray(x, dtype=float64))",
        )
    })?;
    if buf.dimensions() != rank {
        return Err(PyValueError::new_err(format!(
            "expected a {rank}-D buffer, got {} dimensions",
            buf.dimensions()
        )));
    }
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("buffer must be C-contiguous"));
    }
    let shape = buf.shape().to_vec();
    let data = Python::with_gil(|py| buf.to_vec(py))?;
    Ok((shape, data))
}

fn f64_bytes<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyBytes> {
    let mut b = Vec::with_capacity(v.len() * 8);
    for x in v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    PyBytes::new_bound(py, &b)
}

fn buffer_matrix(obj: &Bound<'_, PyAny>) -> PyResult<Matrix> {
    let (shape, data) = read_buffer(obj, 2)?;
    Matrix::from_vec(shape[0], shape[1], data).map_err(|e| PyValueError::new_err(e.to_string()))
}

fn to_params(d: Option<&Bound<'_, PyDict>>) -> PyResult<Params> {
    let mut p = Params::new();
    if let Some(d) = d {
        for (k, v) in d.iter() {
            let key: String = k.extract()?;
            let pv = if v.is_none() {
                ParamValue::None
            } else if let Ok(b) = v.extract::<bool>() {
                ParamValue::Bool(b)
            } else if let Ok(i) = v.extract::<i64>() {
                ParamValue::Int(i)
            } else if let Ok(f) = v.extract::<f64>() {
                ParamValue::Float(f)
            } else if let Ok(s) = v.extract::<String>() {
                ParamValue::Str(s)
            } else {
                return Err(PyValueError::new_err(format!(
                    "unsupported value for param '{key}'"
                )));
            };
            p.insert(key, pv);
        }
    }
    Ok(p)
}

fn signer(key: Option<Vec<u8>>) -> PyResult<Option<Signer>> {
    key.map(|k| Signer::new("dsml-python", &k).map_err(err))
        .transpose()
}

/// A DSML model behind the MLPilot backend contract.
#[pyclass(name = "Model")]
struct PyModel {
    inner: RustBackend,
}

#[pymethods]
impl PyModel {
    #[new]
    #[pyo3(signature = (name, params=None))]
    fn new(name: &str, params: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        Ok(PyModel {
            inner: RustBackend::new(name, &to_params(params)?).map_err(err)?,
        })
    }
    #[staticmethod]
    #[pyo3(signature = (path, key=None))]
    fn load(path: &str, key: Option<Vec<u8>>) -> PyResult<Self> {
        Ok(PyModel {
            inner: RustBackend::load(Path::new(path), signer(key)?.as_ref()).map_err(err)?,
        })
    }
    fn fit(&mut self, x: Vec<Vec<f64>>, y: Vec<f64>) -> PyResult<()> {
        self.inner.fit(&to_matrix(x)?, &y).map_err(err)
    }
    fn predict(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
        self.inner.predict(&to_matrix(x)?).map_err(err)
    }
    fn predict_proba(&self, x: Vec<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> {
        let m = self.inner.predict_proba(&to_matrix(x)?).map_err(err)?;
        Ok((0..m.nrows()).map(|r| m.row(r).to_vec()).collect())
    }
    /// Fit from float64 buffers: `x` is 2-D `[n, d]`, `y` is 1-D `[n]`.
    fn fit_buffer(&mut self, x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>) -> PyResult<()> {
        let m = buffer_matrix(x)?;
        let (_, yv) = read_buffer(y, 1)?;
        self.inner.fit(&m, &yv).map_err(err)
    }
    /// Predict from a 2-D float64 buffer; returns little-endian float64 `bytes` of length n.
    fn predict_buffer<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let p = self.inner.predict(&buffer_matrix(x)?).map_err(err)?;
        Ok(f64_bytes(py, &p))
    }
    /// Class probabilities from a 2-D float64 buffer: `(bytes, n_rows, n_classes)`.
    fn predict_proba_buffer<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<(Bound<'py, PyBytes>, usize, usize)> {
        let m = self.inner.predict_proba(&buffer_matrix(x)?).map_err(err)?;
        Ok((f64_bytes(py, m.as_slice()), m.nrows(), m.ncols()))
    }
    #[pyo3(signature = (x, y, folds=5, scoring="accuracy"))]
    fn evaluate(
        &self,
        x: Vec<Vec<f64>>,
        y: Vec<f64>,
        folds: usize,
        scoring: &str,
    ) -> PyResult<Vec<f64>> {
        self.inner
            .evaluate(&to_matrix(x)?, &y, folds, scoring)
            .map_err(err)
    }
    #[pyo3(signature = (path, key=None))]
    fn save(&self, path: &str, key: Option<Vec<u8>>) -> PyResult<()> {
        self.inner
            .save(Path::new(path), signer(key)?.as_ref())
            .map_err(err)
    }
    fn info(&self) -> String {
        self.inner.info().to_string_compact()
    }
    #[getter]
    fn persistable(&self) -> bool {
        self.inner.is_persistable()
    }
}

/// Names of all registered estimators.
#[pyfunction]
fn models() -> Vec<String> {
    dsml::estimator_names()
        .into_iter()
        .map(|e| e.0.to_string())
        .collect()
}

/// `(name, is_classifier, is_regressor)` for every registered estimator.
#[pyfunction]
fn catalog() -> Vec<(String, bool, bool)> {
    dsml::estimator_names()
        .into_iter()
        .map(|(n, c, r)| (n.to_string(), c, r))
        .collect()
}

#[pymodule]
fn dsml_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", dsml::VERSION)?;
    m.add_class::<PyModel>()?;
    m.add_function(wrap_pyfunction!(models, m)?)?;
    m.add_function(wrap_pyfunction!(catalog, m)?)?;
    Ok(())
}
