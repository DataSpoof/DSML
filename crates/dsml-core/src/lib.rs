//! # dsml-core
//!
//! Layer 1/2 of DSML (DataSpoof Machine Learning): the systems foundation every
//! other DSML crate builds on.
//!
//! * [`error`] — one error type with descriptive, actionable messages.
//! * [`matrix`] — row-major dense matrices ([`Matrix`]).
//! * [`sparse`] — CSR / CSC / COO sparse matrices.
//! * [`traits`] — the universal estimator contract (`fit` / `predict` / `transform`).
//! * [`mod@params`] — `get_params` / `set_params` style hyper-parameter maps.
//! * [`random`] — reproducible, seedable random number generation.
//! * [`validation`] — shape, dtype and NaN/inf validation with precise locations.
//! * [`memory`] — buffer pooling, memory budgets and memory estimation.
//! * [`hardware`] — CPU / SIMD capability detection.
//! * [`simd`] — runtime-dispatched SIMD kernels (AVX2/FMA with scalar fallback).
//! * [`vmath`] — `exp` and `tanh` that vectorise.
//! * [`scratch`] — reuse of large `f32` buffers.
//! * [`parallel`] — deterministic, scoped-thread parallel map.
//! * [`execution`] — the adaptive, explainable execution planner.
//! * [`dtype`] — data types and FP16 / BF16 conversion.

pub mod compress;
pub mod dtype;
pub mod error;
pub mod execution;
pub mod fft;
pub mod hardware;
pub mod json;
pub mod matrix;
pub mod memory;
pub mod parallel;
pub mod params;
pub mod random;
pub mod scratch;
pub mod simd;
pub mod sparse;
pub mod state;
pub mod traits;
pub mod validation;
pub mod vmath;

pub use dtype::DType;
pub use error::{DsmlError, Result};
pub use execution::{ExecutionPlan, ExecutionPlanner, ExecutionStrategy, Workload};
pub use hardware::HardwareInfo;
pub use json::Json;
pub use matrix::Matrix;
pub use memory::{BufferPool, MemoryBudget};
pub use params::{ParamValue, Params};
pub use random::Rng;
pub use sparse::{CooMatrix, CscMatrix, CsrMatrix};
pub use state::{State, Stateful};
pub use traits::{Clusterer, Estimator, Transformer};

/// Dense matrix alias matching the naming used in the DSML specification.
pub type DenseMatrix = Matrix;
/// Owned dense vector.
pub type Vector = Vec<f64>;

/// The DSML version string, embedded into every saved model artifact.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Common imports.
pub mod prelude {
    pub use crate::error::{DsmlError, Result};
    pub use crate::matrix::Matrix;
    pub use crate::params::{ParamValue, Params};
    pub use crate::random::Rng;
    pub use crate::sparse::CsrMatrix;
    pub use crate::traits::{Clusterer, Estimator, Transformer};
    pub use crate::{DenseMatrix, Vector};
}

/// Implements `save_state` / `load_state` for an `Estimator` or `Transformer` impl via
/// [`state::Stateful`] (usually from `#[derive(dsml_derive::State)]`).
#[macro_export]
macro_rules! state_methods {
    () => {
        fn save_state(&self) -> $crate::Result<$crate::state::State> {
            $crate::state::Stateful::to_state(self)
        }
        fn load_state(&mut self, s: &$crate::state::State) -> $crate::Result<()> {
            *self = $crate::state::Stateful::from_state(s)?;
            Ok(())
        }
    };
}
