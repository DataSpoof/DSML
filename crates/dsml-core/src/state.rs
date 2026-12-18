//! Format-neutral model state, used to persist **every** estimator and transformer.
//!
//! A fitted model turns itself into a [`State`] tree. The tree holds only numbers, strings,
//! numeric arrays, lists and maps, never code. `dsml-serialization` encodes a `State` into the
//! signed DSMF artifact format, with numeric arrays as binary tensors and structure as JSON.
//! Loading rebuilds the model from that data. No code is ever deserialised, unlike pickle.
//!
//! Types implement [`Stateful`]. Structs and enums derive it with `#[derive(dsml_derive::State)]`
//! (see the `dsml-derive` crate). Nested trait objects (`Box<dyn Estimator>`, `Box<dyn Transformer>`)
//! are stored as `{type, state}` and rebuilt through a factory registry that the model crates
//! populate ([`register_estimator`] / [`register_transformer`]).

use crate::error::{DsmlError, Result};
use crate::matrix::Matrix;
use crate::traits::{Estimator, Transformer};
use std::collections::{BTreeMap, HashMap};
use std::sync::{OnceLock, RwLock};

/// A model's state: plain data only.
#[derive(Clone, Debug, PartialEq)]
pub enum State {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    /// A dense numeric array (stored as a binary tensor).
    Floats(Vec<f64>),
    /// A row-major matrix (stored as a 2-D tensor).
    Matrix {
        rows: usize,
        cols: usize,
        data: Vec<f64>,
    },
    List(Vec<State>),
    /// Named fields, in declaration order.
    Map(Vec<(String, State)>),
}

fn bad(what: &str, s: &State) -> DsmlError {
    let kind = match s {
        State::Null => "null",
        State::Bool(_) => "bool",
        State::Int(_) => "int",
        State::Float(_) => "float",
        State::Str(_) => "string",
        State::Floats(_) => "float array",
        State::Matrix { .. } => "matrix",
        State::List(_) => "list",
        State::Map(_) => "map",
    };
    DsmlError::invalid(format!(
        "corrupt model state: expected {what}, found {kind}"
    ))
}

impl State {
    /// Look up a named field of a `Map`.
    pub fn field(&self, name: &str) -> Result<&State> {
        match self {
            State::Map(m) => m
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v)
                .ok_or_else(|| {
                    DsmlError::invalid(format!("corrupt model state: missing field `{name}`"))
                }),
            other => Err(bad("a map", other)),
        }
    }
    /// The elements of a `List`.
    pub fn list(&self) -> Result<&[State]> {
        match self {
            State::List(l) => Ok(l),
            other => Err(bad("a list", other)),
        }
    }
    /// The enum-variant tag written by `#[derive(State)]` on enums.
    pub fn variant(&self) -> Result<&str> {
        match self.field("$variant")? {
            State::Str(s) => Ok(s),
            other => Err(bad("a variant name", other)),
        }
    }
    fn as_f64(&self) -> Result<f64> {
        match self {
            State::Float(v) => Ok(*v),
            State::Int(v) => Ok(*v as f64),
            other => Err(bad("a number", other)),
        }
    }
    fn as_i128(&self) -> Result<i128> {
        match self {
            State::Int(v) => Ok(*v as i128),
            State::Float(v) if v.fract() == 0.0 && v.abs() <= 9.007_199_254_740_992e15 => {
                Ok(*v as i128)
            }
            other => Err(bad("an integer", other)),
        }
    }
}

/// Conversion to and from [`State`]. Derive it with `#[derive(dsml_derive::State)]`.
pub trait Stateful: Sized {
    fn to_state(&self) -> Result<State>;
    fn from_state(s: &State) -> Result<Self>;
    /// How a `Vec<Self>` is stored. Numeric types override this to use compact arrays.
    #[doc(hidden)]
    fn vec_to_state(v: &[Self]) -> Result<State> {
        Ok(State::List(
            v.iter().map(Stateful::to_state).collect::<Result<_>>()?,
        ))
    }
    #[doc(hidden)]
    fn vec_from_state(s: &State) -> Result<Vec<Self>> {
        s.list()?.iter().map(Self::from_state).collect()
    }
}

/// Read a named field (used by the derive macro).
pub fn get_field<T: Stateful>(s: &State, name: &str) -> Result<T> {
    T::from_state(s.field(name)?).map_err(|e| DsmlError::invalid(format!("field `{name}`: {e}")))
}

/// Read a named field, or `T::default()` when the field is absent (fields added after an
/// artifact was written; used by `#[state(default)]`).
pub fn get_field_or_default<T: Stateful + Default>(s: &State, name: &str) -> Result<T> {
    match s {
        State::Map(m) => match m.iter().find(|(k, _)| k == name) {
            Some((_, v)) => {
                T::from_state(v).map_err(|e| DsmlError::invalid(format!("field `{name}`: {e}")))
            }
            None => Ok(T::default()),
        },
        other => Err(bad("a map", other)),
    }
}

// ---------------------------------------------------------------- primitives

impl Stateful for f64 {
    fn to_state(&self) -> Result<State> {
        Ok(State::Float(*self))
    }
    fn from_state(s: &State) -> Result<Self> {
        s.as_f64()
    }
    fn vec_to_state(v: &[Self]) -> Result<State> {
        Ok(State::Floats(v.to_vec()))
    }
    fn vec_from_state(s: &State) -> Result<Vec<Self>> {
        match s {
            State::Floats(v) => Ok(v.clone()),
            State::List(l) => l.iter().map(State::as_f64).collect(),
            other => Err(bad("a float array", other)),
        }
    }
}

impl Stateful for f32 {
    fn to_state(&self) -> Result<State> {
        Ok(State::Float(*self as f64))
    }
    fn from_state(s: &State) -> Result<Self> {
        Ok(s.as_f64()? as f32)
    }
    fn vec_to_state(v: &[Self]) -> Result<State> {
        Ok(State::Floats(v.iter().map(|&x| x as f64).collect()))
    }
    fn vec_from_state(s: &State) -> Result<Vec<Self>> {
        Ok(f64::vec_from_state(s)?
            .into_iter()
            .map(|x| x as f32)
            .collect())
    }
}

macro_rules! int_state {
    ($($t:ty),*) => {$(
        impl Stateful for $t {
            fn to_state(&self) -> Result<State> {
                // values beyond i64 (large u64 such as RNG words) are stored exactly as decimal strings
                Ok(i64::try_from(*self).map(State::Int).unwrap_or_else(|_| State::Str(self.to_string())))
            }
            fn from_state(s: &State) -> Result<Self> {
                if let State::Str(t) = s {
                    return t.parse::<$t>().map_err(|_| DsmlError::invalid(format!("corrupt model state: `{t}` is not a valid {}", stringify!($t))));
                }
                let v = s.as_i128()?;
                <$t>::try_from(v).map_err(|_| DsmlError::invalid(format!("corrupt model state: {v} is out of range for {}", stringify!($t))))
            }
            fn vec_to_state(v: &[Self]) -> Result<State> {
                // integers below 2^53 are exact in f64; larger values fall back to a list of ints
                if v.iter().all(|&x| (x as i128).unsigned_abs() <= (1u128 << 53)) {
                    Ok(State::Floats(v.iter().map(|&x| x as f64).collect()))
                } else {
                    Ok(State::List(v.iter().map(|x| x.to_state()).collect::<Result<_>>()?))
                }
            }
            fn vec_from_state(s: &State) -> Result<Vec<Self>> {
                match s {
                    State::Floats(v) => v.iter().map(|&x| Self::from_state(&State::Float(x))).collect(),
                    State::List(l) => l.iter().map(Self::from_state).collect(),
                    other => Err(bad("an integer array", other)),
                }
            }
        }
    )*};
}
int_state!(usize, u64, u32, u16, u8, i64, i32, i16, i8, isize);

impl Stateful for bool {
    fn to_state(&self) -> Result<State> {
        Ok(State::Bool(*self))
    }
    fn from_state(s: &State) -> Result<Self> {
        match s {
            State::Bool(b) => Ok(*b),
            other => Err(bad("a bool", other)),
        }
    }
}

impl Stateful for String {
    fn to_state(&self) -> Result<State> {
        Ok(State::Str(self.clone()))
    }
    fn from_state(s: &State) -> Result<Self> {
        match s {
            State::Str(v) => Ok(v.clone()),
            other => Err(bad("a string", other)),
        }
    }
}

impl Stateful for char {
    fn to_state(&self) -> Result<State> {
        Ok(State::Str(self.to_string()))
    }
    fn from_state(s: &State) -> Result<Self> {
        let st = String::from_state(s)?;
        let mut it = st.chars();
        match (it.next(), it.next()) {
            (Some(c), None) => Ok(c),
            _ => Err(DsmlError::invalid(
                "corrupt model state: expected one character",
            )),
        }
    }
}

impl Stateful for () {
    fn to_state(&self) -> Result<State> {
        Ok(State::Null)
    }
    fn from_state(_: &State) -> Result<Self> {
        Ok(())
    }
}

// ---------------------------------------------------------------- containers

impl<T: Stateful> Stateful for Vec<T> {
    fn to_state(&self) -> Result<State> {
        T::vec_to_state(self)
    }
    fn from_state(s: &State) -> Result<Self> {
        T::vec_from_state(s)
    }
}

impl<T: Stateful> Stateful for Option<T> {
    fn to_state(&self) -> Result<State> {
        match self {
            None => Ok(State::Null),
            Some(v) => v.to_state(),
        }
    }
    fn from_state(s: &State) -> Result<Self> {
        match s {
            State::Null => Ok(None),
            other => T::from_state(other).map(Some),
        }
    }
}

impl<T: Stateful> Stateful for Box<T> {
    fn to_state(&self) -> Result<State> {
        (**self).to_state()
    }
    fn from_state(s: &State) -> Result<Self> {
        T::from_state(s).map(Box::new)
    }
}

impl<T: Stateful + Clone> Stateful for std::sync::Arc<T> {
    fn to_state(&self) -> Result<State> {
        (**self).to_state()
    }
    fn from_state(s: &State) -> Result<Self> {
        T::from_state(s).map(std::sync::Arc::new)
    }
}

impl<T: Stateful, const N: usize> Stateful for [T; N] {
    fn to_state(&self) -> Result<State> {
        T::vec_to_state(self)
    }
    fn from_state(s: &State) -> Result<Self> {
        let v = T::vec_from_state(s)?;
        let n = v.len();
        v.try_into().map_err(|_| {
            DsmlError::invalid(format!(
                "corrupt model state: expected {N} elements, found {n}"
            ))
        })
    }
}

macro_rules! tuple_state {
    ($n:expr; $($t:ident $i:tt),*) => {
        impl<$($t: Stateful),*> Stateful for ($($t,)*) {
            fn to_state(&self) -> Result<State> {
                Ok(State::List(vec![$(self.$i.to_state()?),*]))
            }
            fn from_state(s: &State) -> Result<Self> {
                let l = s.list()?;
                if l.len() != $n {
                    return Err(DsmlError::invalid(format!("corrupt model state: expected a {}-tuple", $n)));
                }
                Ok(($($t::from_state(&l[$i])?,)*))
            }
        }
    };
}
tuple_state!(2; A 0, B 1);
tuple_state!(3; A 0, B 1, C 2);
tuple_state!(4; A 0, B 1, C 2, D 3);
tuple_state!(5; A 0, B 1, C 2, D 3, E 4);

impl<K: Stateful + Ord, V: Stateful> Stateful for BTreeMap<K, V> {
    fn to_state(&self) -> Result<State> {
        Ok(State::List(
            self.iter()
                .map(|(k, v)| Ok(State::List(vec![k.to_state()?, v.to_state()?])))
                .collect::<Result<_>>()?,
        ))
    }
    fn from_state(s: &State) -> Result<Self> {
        Vec::<(K, V)>::from_state(s).map(|v| v.into_iter().collect())
    }
}

impl<K: Stateful + Ord + std::hash::Hash + Eq, V: Stateful> Stateful for HashMap<K, V> {
    fn to_state(&self) -> Result<State> {
        // sorted for deterministic artifacts (stable hashes / signatures)
        let mut entries: Vec<(&K, &V)> = self.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        Ok(State::List(
            entries
                .into_iter()
                .map(|(k, v)| Ok(State::List(vec![k.to_state()?, v.to_state()?])))
                .collect::<Result<_>>()?,
        ))
    }
    fn from_state(s: &State) -> Result<Self> {
        Vec::<(K, V)>::from_state(s).map(|v| v.into_iter().collect())
    }
}

impl Stateful for Matrix {
    fn to_state(&self) -> Result<State> {
        Ok(State::Matrix {
            rows: self.nrows(),
            cols: self.ncols(),
            data: self.as_slice().to_vec(),
        })
    }
    fn from_state(s: &State) -> Result<Self> {
        match s {
            State::Matrix { rows, cols, data } => Matrix::from_vec(*rows, *cols, data.clone()),
            other => Err(bad("a matrix", other)),
        }
    }
}

impl Stateful for crate::params::ParamValue {
    fn to_state(&self) -> Result<State> {
        use crate::params::ParamValue as P;
        Ok(match self {
            P::None => State::Null,
            P::Bool(b) => State::Bool(*b),
            P::Int(i) => State::Int(*i),
            P::Float(f) => State::Map(vec![
                ("$variant".into(), State::Str("Float".into())),
                ("v".into(), State::Float(*f)),
            ]),
            P::Str(s) => State::Str(s.clone()),
        })
    }
    fn from_state(s: &State) -> Result<Self> {
        use crate::params::ParamValue as P;
        Ok(match s {
            State::Null => P::None,
            State::Bool(b) => P::Bool(*b),
            State::Int(i) => P::Int(*i),
            State::Float(f) if f.fract() == 0.0 => P::Int(*f as i64),
            State::Float(f) => P::Float(*f),
            State::Str(v) => P::Str(v.clone()),
            m @ State::Map(_) => P::Float(get_field(m, "v")?),
            other => return Err(bad("a parameter value", other)),
        })
    }
}

// ---------------------------------------------------------------- element-wise functions

/// Named element-wise functions that can be persisted (by name, never as code).
pub const NAMED_FNS: &[(&str, fn(f64) -> f64)] = &[
    ("identity", |x| x),
    ("log1p", f64::ln_1p),
    ("expm1", f64::exp_m1),
    ("ln", f64::ln),
    ("exp", f64::exp),
    ("sqrt", f64::sqrt),
    ("square", |x| x * x),
    ("abs", f64::abs),
    ("neg", |x| -x),
    ("reciprocal", |x| 1.0 / x),
    ("sigmoid", |x| 1.0 / (1.0 + (-x).exp())),
    ("logit", |p| (p / (1.0 - p)).ln()),
    ("log10", f64::log10),
    ("log2", f64::log2),
    ("cbrt", f64::cbrt),
    ("tanh", f64::tanh),
    ("atanh", f64::atanh),
    ("sinh", f64::sinh),
    ("asinh", f64::asinh),
];

const PROBES: [f64; 9] = [-2.5, -1.0, -0.3, 0.0, 0.4, 0.999, 2.7, 10.0, 1e-3];

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
        || (a.is_nan() && b.is_nan())
        || (a - b).abs() <= 1e-12 * a.abs().max(1.0)
}

/// Identify a pure function by evaluating it at fixed probe points.
pub fn fn_name(f: fn(f64) -> f64) -> Option<&'static str> {
    NAMED_FNS
        .iter()
        .find(|(_, g)| PROBES.iter().all(|&x| same(f(x), g(x))))
        .map(|(n, _)| *n)
}

impl Stateful for fn(f64) -> f64 {
    fn to_state(&self) -> Result<State> {
        fn_name(*self).map(|n| State::Str(n.to_string())).ok_or_else(|| {
            DsmlError::unsupported(format!(
                "a custom function cannot be saved (functions are never serialised as code); use one of: {}",
                NAMED_FNS.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", ")
            ))
        })
    }
    fn from_state(s: &State) -> Result<Self> {
        let n = String::from_state(s)?;
        NAMED_FNS
            .iter()
            .find(|(k, _)| *k == n)
            .map(|(_, f)| *f)
            .ok_or_else(|| {
                DsmlError::invalid(format!("corrupt model state: unknown function `{n}`"))
            })
    }
}

// ---------------------------------------------------------------- trait objects

/// Builds a default instance of an estimator, to be filled by `load_state`.
pub type EstimatorFactory = fn() -> Box<dyn Estimator>;
/// Builds a default instance of a transformer, to be filled by `load_state`.
pub type TransformerFactory = fn() -> Box<dyn Transformer>;

fn est_registry() -> &'static RwLock<BTreeMap<String, EstimatorFactory>> {
    static R: OnceLock<RwLock<BTreeMap<String, EstimatorFactory>>> = OnceLock::new();
    R.get_or_init(|| RwLock::new(BTreeMap::new()))
}
fn tr_registry() -> &'static RwLock<BTreeMap<String, TransformerFactory>> {
    static R: OnceLock<RwLock<BTreeMap<String, TransformerFactory>>> = OnceLock::new();
    R.get_or_init(|| RwLock::new(BTreeMap::new()))
}

/// Builds a default instance of a clusterer, to be filled by `load_state`.
pub type ClustererFactory = fn() -> Box<dyn crate::traits::Clusterer>;

fn cl_registry() -> &'static RwLock<BTreeMap<String, ClustererFactory>> {
    static R: OnceLock<RwLock<BTreeMap<String, ClustererFactory>>> = OnceLock::new();
    R.get_or_init(|| RwLock::new(BTreeMap::new()))
}

/// Register a clusterer factory under its `name()`.
pub fn register_clusterer(name: &str, f: ClustererFactory) {
    if let Ok(mut r) = cl_registry().write() {
        r.insert(name.to_string(), f);
    }
}

/// Build a clusterer from a saved `{type, state}` pair.
pub fn clusterer_from_state(
    type_name: &str,
    state: &State,
) -> Result<Box<dyn crate::traits::Clusterer>> {
    let f = cl_registry()
        .read()
        .ok()
        .and_then(|r| r.get(type_name).copied())
        .ok_or_else(|| {
            DsmlError::invalid(format!(
                "unknown clusterer type `{type_name}` in model state"
            ))
        })?;
    let mut c = f();
    c.load_state(state)?;
    Ok(c)
}

/// Names of every registered estimator, transformer and clusterer type.
pub fn registered_types() -> (Vec<String>, Vec<String>, Vec<String>) {
    let k = |m: Option<Vec<String>>| m.unwrap_or_default();
    (
        k(est_registry()
            .read()
            .ok()
            .map(|r| r.keys().cloned().collect())),
        k(tr_registry()
            .read()
            .ok()
            .map(|r| r.keys().cloned().collect())),
        k(cl_registry()
            .read()
            .ok()
            .map(|r| r.keys().cloned().collect())),
    )
}

/// Register a factory under the estimator's `name()` (model crates call this once).
pub fn register_estimator(name: &str, f: EstimatorFactory) {
    if let Ok(mut r) = est_registry().write() {
        r.insert(name.to_string(), f);
    }
}
/// Register a transformer factory under its `name()`.
pub fn register_transformer(name: &str, f: TransformerFactory) {
    if let Ok(mut r) = tr_registry().write() {
        r.insert(name.to_string(), f);
    }
}

/// Build an estimator from a saved `{type, state}` pair.
pub fn estimator_from_state(type_name: &str, state: &State) -> Result<Box<dyn Estimator>> {
    let f = est_registry()
        .read()
        .ok()
        .and_then(|r| r.get(type_name).copied())
        .ok_or_else(|| DsmlError::invalid(format!("unknown estimator type `{type_name}` in model state (is its crate linked and registered?)")))?;
    let mut e = f();
    e.load_state(state)?;
    Ok(e)
}

/// Build a transformer from a saved `{type, state}` pair.
pub fn transformer_from_state(type_name: &str, state: &State) -> Result<Box<dyn Transformer>> {
    let f = tr_registry()
        .read()
        .ok()
        .and_then(|r| r.get(type_name).copied())
        .ok_or_else(|| {
            DsmlError::invalid(format!(
                "unknown transformer type `{type_name}` in model state"
            ))
        })?;
    let mut t = f();
    t.load_state(state)?;
    Ok(t)
}

fn typed(name: &str, inner: State) -> State {
    State::Map(vec![
        ("type".into(), State::Str(name.into())),
        ("state".into(), inner),
    ])
}

impl Stateful for Box<dyn Estimator> {
    fn to_state(&self) -> Result<State> {
        Ok(typed(self.name(), self.save_state()?))
    }
    fn from_state(s: &State) -> Result<Self> {
        let t: String = get_field(s, "type")?;
        estimator_from_state(&t, s.field("state")?)
    }
}

impl Stateful for Box<dyn Transformer> {
    fn to_state(&self) -> Result<State> {
        Ok(typed(self.name(), self.save_state()?))
    }
    fn from_state(s: &State) -> Result<Self> {
        let t: String = get_field(s, "type")?;
        transformer_from_state(&t, s.field("state")?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_primitives_and_containers() {
        let v: (
            Vec<f64>,
            Vec<usize>,
            Option<String>,
            BTreeMap<String, Vec<u64>>,
            [i32; 3],
        ) = (
            vec![1.5, f64::INFINITY, -0.0],
            vec![0, 7, 123_456],
            Some("rbf".into()),
            [("a".to_string(), vec![u64::MAX, 3])].into_iter().collect(),
            [-1, 0, 2],
        );
        let s = v.to_state().unwrap();
        let back = <(
            Vec<f64>,
            Vec<usize>,
            Option<String>,
            BTreeMap<String, Vec<u64>>,
            [i32; 3],
        )>::from_state(&s)
        .unwrap();
        assert_eq!(back.1, v.1);
        assert_eq!(
            back.3, v.3,
            "u64::MAX survives (stored as a list of exact ints)"
        );
        assert!(back.0[1].is_infinite());
        let m = Matrix::from_rows(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap();
        assert_eq!(Matrix::from_state(&m.to_state().unwrap()).unwrap(), m);
    }

    #[test]
    fn rejects_corrupt_state() {
        assert!(usize::from_state(&State::Int(-1)).is_err());
        assert!(usize::from_state(&State::Float(1.5)).is_err());
        assert!(u8::from_state(&State::Int(300)).is_err());
        assert!(Vec::<usize>::from_state(&State::Floats(vec![1.0, f64::NAN])).is_err());
        assert!(Matrix::from_state(&State::Matrix {
            rows: 2,
            cols: 2,
            data: vec![1.0]
        })
        .is_err());
        assert!(<[f64; 2]>::from_state(&State::Floats(vec![1.0])).is_err());
        assert!(estimator_from_state("NoSuchModel", &State::Null).is_err());
        let f: fn(f64) -> f64 = f64::ln_1p;
        assert_eq!(fn_name(f), Some("log1p"));
        let g = <fn(f64) -> f64>::from_state(&f.to_state().unwrap()).unwrap();
        assert_eq!(g(1.0), 2f64.ln());
        let custom: fn(f64) -> f64 = |x| 3.0 * x + 1.0;
        assert!(custom.to_state().is_err());
    }
}
