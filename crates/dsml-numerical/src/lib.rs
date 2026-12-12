//! # dsml-numerical
//!
//! Layer 2 of DSML: the shared mathematical foundation (spec Domain 13 and the
//! statistics part of Domain 12). Pure Rust, no external dependencies.

pub mod diff;
pub mod distributions;
pub mod fft;
pub mod hypothesis;
pub mod integrate;
pub mod linalg;
pub mod optimize;
pub mod roots;
pub mod special;
pub mod stats;

pub use fft::Complex;
pub use linalg::{cholesky, eigh, inverse, lstsq, qr, solve, svd, Svd};
