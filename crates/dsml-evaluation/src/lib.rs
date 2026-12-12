//! # dsml-evaluation
//!
//! Domain 16 of the DSML specification — Explainable AI and Model Evaluation — plus
//! the core metrics used across the library. Every metric is implemented
//! independently and tested against hand-computed / reference values.

pub mod calibration;
pub mod classification;
pub mod clustering;
pub mod compare;
pub mod drift;
pub mod explain;
pub mod fairness;
pub mod generative;
pub mod nlp;
pub mod ranking;
pub mod regression;
pub mod reliability;

pub use classification::{
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
    Average,
};
pub use regression::{mean_absolute_error, mean_squared_error, r2_score, root_mean_squared_error};
