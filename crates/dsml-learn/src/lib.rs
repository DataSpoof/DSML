//! # dsml-learn
//!
//! Classical machine learning for DSML with a scikit-learn style API
//! (`fit` / `predict` / `predict_proba` / `transform` / `get_params` / `set_params`).

#[macro_use]
mod macros;
pub mod anomaly;
pub mod calibration;
pub mod cluster;
pub mod common;
pub mod decomposition;
pub mod discriminant;
pub mod ensemble;
pub mod feature_selection;
pub mod hist_gb;
pub mod linear;
pub mod model_selection;
pub mod naive_bayes;
pub mod neighbors;
pub mod persist;
pub mod pipeline;
pub mod preprocessing;
pub mod registry;
pub mod semi_supervised;
pub mod svm;
pub mod text;
pub mod tree;

pub use registry::register_persistence;
