//! The universal estimator contract.
//!
//! Every DSML model follows the same `fit` / `predict` / `transform` contract with
//! `get_params` / `set_param`, mirroring the familiar scikit-learn conventions so
//! that pipelines, cross-validation, AutoML and the MLPilot backend can treat every
//! model family uniformly ("Universal Model Interface").

use crate::error::{DsmlError, Result};
use crate::matrix::Matrix;
use crate::params::{ParamValue, Params};

/// A supervised model (regressor or classifier).
///
/// Labels for classifiers are passed as `f64` class codes (any distinct values);
/// `predict` returns the same codes.
pub trait Estimator: Send + Sync {
    /// Human-readable estimator name, e.g. `"RandomForestClassifier"`.
    fn name(&self) -> &'static str;
    /// Train on `x` (n_samples x n_features) and targets `y` (n_samples).
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()>;
    /// Predict targets / class labels.
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>>;
    /// Class probabilities, columns ordered as [`Estimator::classes`].
    fn predict_proba(&self, _x: &Matrix) -> Result<Matrix> {
        Err(DsmlError::unsupported(format!(
            "{} does not provide predict_proba",
            self.name()
        )))
    }
    /// Continuous decision scores (e.g. margins for SVMs).
    fn decision_function(&self, x: &Matrix) -> Result<Vec<f64>> {
        self.predict(x)
    }
    /// Sorted class labels seen during fit (empty for regressors).
    fn classes(&self) -> &[f64] {
        &[]
    }
    /// Whether this estimator is a classifier.
    fn is_classifier(&self) -> bool {
        false
    }
    /// Current hyper-parameters.
    fn get_params(&self) -> Params {
        Params::new()
    }
    /// Set one hyper-parameter by name.
    fn set_param(&mut self, name: &str, _value: ParamValue) -> Result<()> {
        Err(DsmlError::param(
            name,
            format!("{} exposes no settable parameters", self.name()),
        ))
    }
    /// Set many hyper-parameters.
    fn set_params(&mut self, params: &Params) -> Result<()> {
        for (k, v) in params {
            self.set_param(k, v.clone())?;
        }
        Ok(())
    }
    /// Feature importances, when meaningful.
    fn feature_importances(&self) -> Option<Vec<f64>> {
        None
    }
    /// Number of features seen during fit.
    fn n_features_in(&self) -> Option<usize> {
        None
    }
    /// Incremental / online learning on a new batch (where supported).
    fn partial_fit(&mut self, _x: &Matrix, _y: &[f64]) -> Result<()> {
        Err(DsmlError::unsupported(format!(
            "{} does not support partial_fit",
            self.name()
        )))
    }
    /// Default score: accuracy for classifiers, R² for regressors.
    fn score(&self, x: &Matrix, y: &[f64]) -> Result<f64> {
        let p = self.predict(x)?;
        if p.len() != y.len() {
            return Err(DsmlError::shape("score", y.len(), p.len()));
        }
        if self.is_classifier() {
            Ok(p.iter().zip(y).filter(|(a, b)| a == b).count() as f64 / y.len().max(1) as f64)
        } else {
            let mean = y.iter().sum::<f64>() / y.len().max(1) as f64;
            let ss_tot: f64 = y.iter().map(|v| (v - mean).powi(2)).sum();
            let ss_res: f64 = y.iter().zip(&p).map(|(a, b)| (a - b).powi(2)).sum();
            Ok(if ss_tot == 0.0 {
                0.0
            } else {
                1.0 - ss_res / ss_tot
            })
        }
    }
    /// Clone into a box (used by ensembles, search and pipelines).
    fn box_clone(&self) -> Box<dyn Estimator>;
    /// The fitted model as plain data, for persistence (see [`crate::state`]).
    fn save_state(&self) -> Result<crate::state::State> {
        Err(DsmlError::unsupported(format!(
            "{} cannot be saved yet",
            self.name()
        )))
    }
    /// Restore from [`Estimator::save_state`] output.
    fn load_state(&mut self, _state: &crate::state::State) -> Result<()> {
        Err(DsmlError::unsupported(format!(
            "{} cannot be loaded yet",
            self.name()
        )))
    }
}

impl Clone for Box<dyn Estimator> {
    fn clone(&self) -> Self {
        self.box_clone()
    }
}

/// A data transformer (scalers, encoders, decompositions, feature selectors...).
pub trait Transformer: Send + Sync {
    fn name(&self) -> &'static str;
    /// Learn transformation parameters. `y` is used by supervised transformers only.
    fn fit(&mut self, x: &Matrix, y: Option<&[f64]>) -> Result<()>;
    /// Apply the learned transformation.
    fn transform(&self, x: &Matrix) -> Result<Matrix>;
    /// Fit then transform.
    fn fit_transform(&mut self, x: &Matrix, y: Option<&[f64]>) -> Result<Matrix> {
        self.fit(x, y)?;
        self.transform(x)
    }
    /// Undo the transformation where possible.
    fn inverse_transform(&self, _x: &Matrix) -> Result<Matrix> {
        Err(DsmlError::unsupported(format!(
            "{} has no inverse_transform",
            self.name()
        )))
    }
    fn get_params(&self) -> Params {
        Params::new()
    }
    fn set_param(&mut self, name: &str, _value: ParamValue) -> Result<()> {
        Err(DsmlError::param(
            name,
            format!("{} exposes no settable parameters", self.name()),
        ))
    }
    /// Output feature names given input names (feature metadata tracking).
    fn feature_names_out(&self, input: &[String]) -> Vec<String> {
        input.to_vec()
    }
    fn box_clone(&self) -> Box<dyn Transformer>;
    /// The fitted transformer as plain data, for persistence (see [`crate::state`]).
    fn save_state(&self) -> Result<crate::state::State> {
        Err(DsmlError::unsupported(format!(
            "{} cannot be saved yet",
            self.name()
        )))
    }
    /// Restore from [`Transformer::save_state`] output.
    fn load_state(&mut self, _state: &crate::state::State) -> Result<()> {
        Err(DsmlError::unsupported(format!(
            "{} cannot be loaded yet",
            self.name()
        )))
    }
}

impl Clone for Box<dyn Transformer> {
    fn clone(&self) -> Self {
        self.box_clone()
    }
}

/// An unsupervised clustering model.
pub trait Clusterer: Send + Sync {
    fn name(&self) -> &'static str;
    /// Fit and return cluster labels (−1 = noise for density methods).
    fn fit_predict(&mut self, x: &Matrix) -> Result<Vec<i64>>;
    /// Assign new points to clusters (not every algorithm supports this).
    fn predict(&self, _x: &Matrix) -> Result<Vec<i64>> {
        Err(DsmlError::unsupported(format!(
            "{} cannot label new samples",
            self.name()
        )))
    }
    /// The fitted clusterer as plain data, for persistence (see [`crate::state`]).
    fn save_state(&self) -> Result<crate::state::State> {
        Err(DsmlError::unsupported(format!(
            "{} cannot be saved yet",
            self.name()
        )))
    }
    /// Restore from [`Clusterer::save_state`] output.
    fn load_state(&mut self, _state: &crate::state::State) -> Result<()> {
        Err(DsmlError::unsupported(format!(
            "{} cannot be loaded yet",
            self.name()
        )))
    }
}
