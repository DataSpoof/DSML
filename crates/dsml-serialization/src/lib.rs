//! # dsml-serialization
//!
//! Python pickle (and therefore scikit-learn's default persistence) can execute
//! arbitrary code on load and is not portable across library versions. DSML instead
//! uses **DSMF**, a declarative container:
//!
//! ```text
//! "DSMF" | u16 format version | u32 header length | JSON header | f64 LE payload
//! ```
//!
//! * The header lists model type, hyper-parameters, feature schema, training
//!   metadata, DSML version and every tensor's name/shape/offset.
//! * The payload's SHA-256 is stored in the header and verified on load.
//! * Artifacts can be HMAC-signed (`.sig` side-car) and verified by the Security Guard.
//! * Loading only ever parses numbers and strings: no code is executed, and every
//!   length/offset is bounds-checked against configurable limits.
//! * Per-model `schema_version` plus [`MigrationRegistry`] gives safe upgrades.

pub mod artifact;
pub mod gguf;
pub mod npy;
pub mod onnx;
pub mod onnx_runtime;
pub mod safetensors;
pub mod state_codec;
pub mod torch;

pub use artifact::{LoadLimits, MigrationRegistry, ModelArtifact, Persist, FORMAT_VERSION};
pub use state_codec::{
    clusterer_from_artifact, clusterer_to_artifact, estimator_from_artifact, estimator_to_artifact,
    load_stateful, save_stateful, transformer_from_artifact, transformer_to_artifact,
};
