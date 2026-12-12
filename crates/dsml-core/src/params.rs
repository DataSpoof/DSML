//! Hyper-parameter maps (`get_params` / `set_params`).

use crate::error::{DsmlError, Result};
use std::collections::BTreeMap;
use std::fmt;

/// A single hyper-parameter value.
#[derive(Clone, Debug, PartialEq)]
pub enum ParamValue {
    Float(f64),
    Int(i64),
    Bool(bool),
    Str(String),
    None,
}

impl ParamValue {
    pub fn as_f64(&self) -> Result<f64> {
        match self {
            ParamValue::Float(v) => Ok(*v),
            ParamValue::Int(v) => Ok(*v as f64),
            other => Err(DsmlError::param(
                "value",
                format!("expected a number, got {other}"),
            )),
        }
    }
    pub fn as_i64(&self) -> Result<i64> {
        match self {
            ParamValue::Int(v) => Ok(*v),
            ParamValue::Float(v) if v.fract() == 0.0 => Ok(*v as i64),
            other => Err(DsmlError::param(
                "value",
                format!("expected an integer, got {other}"),
            )),
        }
    }
    pub fn as_usize(&self) -> Result<usize> {
        let v = self.as_i64()?;
        if v < 0 {
            return Err(DsmlError::param(
                "value",
                format!("expected a non-negative integer, got {v}"),
            ));
        }
        Ok(v as usize)
    }
    pub fn as_opt_usize(&self) -> Result<Option<usize>> {
        match self {
            ParamValue::None => Ok(None),
            v => v.as_usize().map(Some),
        }
    }
    pub fn as_bool(&self) -> Result<bool> {
        match self {
            ParamValue::Bool(b) => Ok(*b),
            other => Err(DsmlError::param(
                "value",
                format!("expected a bool, got {other}"),
            )),
        }
    }
    pub fn as_str(&self) -> Result<&str> {
        match self {
            ParamValue::Str(s) => Ok(s),
            other => Err(DsmlError::param(
                "value",
                format!("expected a string, got {other}"),
            )),
        }
    }
}

impl fmt::Display for ParamValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParamValue::Float(v) => write!(f, "{v}"),
            ParamValue::Int(v) => write!(f, "{v}"),
            ParamValue::Bool(v) => write!(f, "{v}"),
            ParamValue::Str(v) => write!(f, "\"{v}\""),
            ParamValue::None => write!(f, "None"),
        }
    }
}

impl From<f64> for ParamValue {
    fn from(v: f64) -> Self {
        ParamValue::Float(v)
    }
}
impl From<i64> for ParamValue {
    fn from(v: i64) -> Self {
        ParamValue::Int(v)
    }
}
impl From<usize> for ParamValue {
    fn from(v: usize) -> Self {
        ParamValue::Int(v as i64)
    }
}
impl From<i32> for ParamValue {
    fn from(v: i32) -> Self {
        ParamValue::Int(v as i64)
    }
}
impl From<bool> for ParamValue {
    fn from(v: bool) -> Self {
        ParamValue::Bool(v)
    }
}
impl From<&str> for ParamValue {
    fn from(v: &str) -> Self {
        ParamValue::Str(v.to_string())
    }
}
impl From<String> for ParamValue {
    fn from(v: String) -> Self {
        ParamValue::Str(v)
    }
}
impl From<Option<usize>> for ParamValue {
    fn from(v: Option<usize>) -> Self {
        v.map(ParamValue::from).unwrap_or(ParamValue::None)
    }
}
impl From<Option<u64>> for ParamValue {
    fn from(v: Option<u64>) -> Self {
        v.map(|x| ParamValue::Int(x as i64))
            .unwrap_or(ParamValue::None)
    }
}

/// Ordered parameter map.
pub type Params = BTreeMap<String, ParamValue>;

/// Build a [`Params`] map: `params! { "alpha" => 1.0, "fit_intercept" => true }`.
#[macro_export]
macro_rules! params {
    () => { $crate::params::Params::new() };
    ($($k:expr => $v:expr),+ $(,)?) => {{
        let mut p = $crate::params::Params::new();
        $( p.insert($k.to_string(), $crate::params::ParamValue::from($v)); )+
        p
    }};
}

/// Cartesian product of a parameter grid (used by grid search).
pub fn param_grid(grid: &[(&str, Vec<ParamValue>)]) -> Vec<Params> {
    let mut out = vec![Params::new()];
    for (name, values) in grid {
        let mut next = Vec::with_capacity(out.len() * values.len().max(1));
        for base in &out {
            for v in values {
                let mut p = base.clone();
                p.insert(name.to_string(), v.clone());
                next.push(p);
            }
        }
        out = next;
    }
    out
}

/// Error for unknown parameter names, listing valid ones.
pub fn unknown_param(estimator: &str, name: &str, valid: &[&str]) -> DsmlError {
    DsmlError::param(
        name,
        format!(
            "{estimator} has no parameter `{name}`; valid parameters are: {}",
            valid.join(", ")
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grid() {
        let g = param_grid(&[
            ("a", vec![1.0.into(), 2.0.into()]),
            ("b", vec![true.into(), false.into(), true.into()]),
        ]);
        assert_eq!(g.len(), 6);
        let p = params! { "alpha" => 0.5, "n" => 3usize };
        assert_eq!(p["n"].as_usize().unwrap(), 3);
    }
}
