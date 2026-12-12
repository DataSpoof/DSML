//! # DSML — DataSpoof Machine Intelligence
//!
//! A secure, Rust-native machine-learning and AI library. This umbrella crate re-exports every
//! layer of the workspace under one name:
//!
//! | Layer | Modules |
//! |---|---|
//! | 1. Foundation | [`core`], [`numerical`], [`security`], [`serialization`], [`observability`] |
//! | 2. Data & evaluation | [`data`], [`evaluation`] |
//! | 3. Classical ML | [`learn`] (scikit-learn-style estimators, pipelines, model selection) |
//! | 4. Deep learning & AI domains | [`tensor`], [`deep`], [`nlp`], [`llm`], [`vision`], [`audio`], [`generative`], [`rl`], [`timeseries`], [`graph`], [`probabilistic`], [`multimodal`] |
//! | 5. Systems | [`distributed`], [`optimization`], [`automl`], plus [`backend`] / [`config`] for MLPilot |
//!
//! ```
//! use dsml::prelude::*;
//!
//! let (x, y) = dsml::data::datasets::make_classification(200, 4, 2, 2, 1.5, 0);
//! let mut model = dsml::make_estimator("RandomForestClassifier", &params! { "n_estimators" => 20usize }).unwrap();
//! model.fit(&x, &y).unwrap();
//! let acc = model.score(&x, &y).unwrap();
//! assert!(acc > 0.9);
//! ```

pub use dsml_audio as audio;
pub use dsml_automl as automl;
pub use dsml_core as core;
pub use dsml_data as data;
pub use dsml_deep as deep;
pub use dsml_distributed as distributed;
pub use dsml_evaluation as evaluation;
pub use dsml_generative as generative;
pub use dsml_graph as graph;
pub use dsml_learn as learn;
pub use dsml_llm as llm;
pub use dsml_multimodal as multimodal;
pub use dsml_nlp as nlp;
pub use dsml_numerical as numerical;
pub use dsml_observability as observability;
pub use dsml_optimization as optimization;
pub use dsml_probabilistic as probabilistic;
pub use dsml_rl as rl;
pub use dsml_security as security;
pub use dsml_serialization as serialization;
pub use dsml_tensor as tensor;
pub use dsml_timeseries as timeseries;
pub use dsml_vision as vision;

pub mod backend;
pub mod config;
pub mod onnx;
pub mod registry;

pub use registry::{estimator_names, make_estimator, register_all};

/// Library version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Commonly used items.
pub mod prelude {
    pub use dsml_core::{
        params, DsmlError, Estimator, Matrix, ParamValue, Params, Result, Rng, Transformer,
    };
    pub use dsml_data::split::train_test_split;
    pub use dsml_learn::model_selection::cross_val_score;
    pub use dsml_learn::pipeline::Pipeline;
    pub use dsml_serialization::{ModelArtifact, Persist};
}

/// The AI domains compiled into this build (all are always on; there are no optional features yet).
pub fn domains() -> Vec<&'static str> {
    vec![
        "classical-ml",
        "automl",
        "deep-learning",
        "nlp",
        "llm",
        "vision",
        "audio",
        "generative",
        "reinforcement-learning",
        "time-series",
        "graph",
        "probabilistic",
        "multimodal",
        "distributed",
        "optimization",
    ]
}
