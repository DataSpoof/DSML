//! Error handling. Every error carries enough context to act on it: what went
//! wrong, where, and (when possible) how to fix it.

use std::fmt;

/// Result alias used across DSML.
pub type Result<T> = std::result::Result<T, DsmlError>;

/// The single DSML error type.
#[derive(Debug, Clone, PartialEq)]
pub enum DsmlError {
    /// Input data is invalid (NaN, empty, wrong labels, ...).
    InvalidInput(String),
    /// Two shapes that must agree do not.
    ShapeMismatch {
        context: String,
        expected: String,
        got: String,
    },
    /// `predict`/`transform` was called before `fit`.
    NotFitted(String),
    /// A hyper-parameter has an invalid value.
    InvalidParameter { name: String, reason: String },
    /// A numerical failure (singular matrix, divergence, ...).
    Numerical(String),
    /// Optimisation did not converge within the iteration budget.
    Convergence(String),
    /// I/O failure.
    Io(String),
    /// Parsing / serialisation failure.
    Serialization(String),
    /// A security policy blocked the operation.
    Security(String),
    /// A resource limit (memory, time, size) was exceeded.
    ResourceLimit(String),
    /// The operation is not supported by this estimator / backend.
    Unsupported(String),
}

impl DsmlError {
    pub fn invalid<S: Into<String>>(msg: S) -> Self {
        DsmlError::InvalidInput(msg.into())
    }
    pub fn shape<C: Into<String>, E: fmt::Display, G: fmt::Display>(
        context: C,
        expected: E,
        got: G,
    ) -> Self {
        DsmlError::ShapeMismatch {
            context: context.into(),
            expected: expected.to_string(),
            got: got.to_string(),
        }
    }
    pub fn param<N: Into<String>, R: Into<String>>(name: N, reason: R) -> Self {
        DsmlError::InvalidParameter {
            name: name.into(),
            reason: reason.into(),
        }
    }
    pub fn not_fitted(estimator: &str) -> Self {
        DsmlError::NotFitted(estimator.to_string())
    }
    pub fn numerical<S: Into<String>>(msg: S) -> Self {
        DsmlError::Numerical(msg.into())
    }
    pub fn unsupported<S: Into<String>>(msg: S) -> Self {
        DsmlError::Unsupported(msg.into())
    }
    pub fn security<S: Into<String>>(msg: S) -> Self {
        DsmlError::Security(msg.into())
    }
    pub fn serialization<S: Into<String>>(msg: S) -> Self {
        DsmlError::Serialization(msg.into())
    }
    pub fn resource<S: Into<String>>(msg: S) -> Self {
        DsmlError::ResourceLimit(msg.into())
    }
}

impl fmt::Display for DsmlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DsmlError::InvalidInput(m) => write!(f, "invalid input: {m}"),
            DsmlError::ShapeMismatch {
                context,
                expected,
                got,
            } => {
                write!(
                    f,
                    "shape mismatch in {context}: expected {expected}, got {got}"
                )
            }
            DsmlError::NotFitted(e) => write!(
                f,
                "{e} is not fitted yet: call `fit` with training data before using this method"
            ),
            DsmlError::InvalidParameter { name, reason } => {
                write!(f, "invalid parameter `{name}`: {reason}")
            }
            DsmlError::Numerical(m) => write!(f, "numerical error: {m}"),
            DsmlError::Convergence(m) => write!(f, "convergence failure: {m}"),
            DsmlError::Io(m) => write!(f, "I/O error: {m}"),
            DsmlError::Serialization(m) => write!(f, "serialization error: {m}"),
            DsmlError::Security(m) => write!(f, "security policy violation: {m}"),
            DsmlError::ResourceLimit(m) => write!(f, "resource limit exceeded: {m}"),
            DsmlError::Unsupported(m) => write!(f, "unsupported operation: {m}"),
        }
    }
}

impl std::error::Error for DsmlError {}

impl From<std::io::Error> for DsmlError {
    fn from(e: std::io::Error) -> Self {
        DsmlError::Io(e.to_string())
    }
}

impl From<std::num::ParseFloatError> for DsmlError {
    fn from(e: std::num::ParseFloatError) -> Self {
        DsmlError::Serialization(e.to_string())
    }
}

impl From<std::num::ParseIntError> for DsmlError {
    fn from(e: std::num::ParseIntError) -> Self {
        DsmlError::Serialization(e.to_string())
    }
}
