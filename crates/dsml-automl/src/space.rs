//! Search spaces. Every point is encoded to the unit hypercube for the GP.

use dsml_core::{ParamValue, Params, Rng};

#[derive(Clone, Debug, dsml_derive::State)]
pub enum Dim {
    Float {
        name: String,
        lo: f64,
        hi: f64,
    },
    LogFloat {
        name: String,
        lo: f64,
        hi: f64,
    },
    Int {
        name: String,
        lo: i64,
        hi: i64,
    },
    /// Integer parameter that must be passed as `usize` (e.g. n_estimators).
    UInt {
        name: String,
        lo: usize,
        hi: usize,
    },
    Categorical {
        name: String,
        choices: Vec<ParamValue>,
    },
}
impl Dim {
    pub fn float(name: &str, lo: f64, hi: f64) -> Self {
        Dim::Float {
            name: name.into(),
            lo,
            hi,
        }
    }
    pub fn log(name: &str, lo: f64, hi: f64) -> Self {
        Dim::LogFloat {
            name: name.into(),
            lo,
            hi,
        }
    }
    pub fn int(name: &str, lo: i64, hi: i64) -> Self {
        Dim::Int {
            name: name.into(),
            lo,
            hi,
        }
    }
    pub fn uint(name: &str, lo: usize, hi: usize) -> Self {
        Dim::UInt {
            name: name.into(),
            lo,
            hi,
        }
    }
    pub fn cat(name: &str, choices: Vec<ParamValue>) -> Self {
        Dim::Categorical {
            name: name.into(),
            choices,
        }
    }
    pub fn name(&self) -> &str {
        match self {
            Dim::Float { name, .. }
            | Dim::LogFloat { name, .. }
            | Dim::Int { name, .. }
            | Dim::UInt { name, .. }
            | Dim::Categorical { name, .. } => name,
        }
    }
    /// Unit-interval value → parameter.
    pub fn decode(&self, u: f64) -> ParamValue {
        let u = u.clamp(0.0, 1.0);
        match self {
            Dim::Float { lo, hi, .. } => ParamValue::Float(lo + u * (hi - lo)),
            Dim::LogFloat { lo, hi, .. } => {
                ParamValue::Float((lo.ln() + u * (hi.ln() - lo.ln())).exp())
            }
            Dim::Int { lo, hi, .. } => {
                ParamValue::Int((*lo as f64 + u * (hi - lo) as f64).round() as i64)
            }
            Dim::UInt { lo, hi, .. } => {
                ParamValue::from((*lo as f64 + u * (hi - lo) as f64).round() as usize)
            }
            Dim::Categorical { choices, .. } => {
                choices[((u * choices.len() as f64) as usize).min(choices.len() - 1)].clone()
            }
        }
    }
}

/// An ordered collection of dimensions.
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct SearchSpace {
    pub dims: Vec<Dim>,
}
impl SearchSpace {
    pub fn new(dims: Vec<Dim>) -> Self {
        SearchSpace { dims }
    }
    pub fn len(&self) -> usize {
        self.dims.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dims.is_empty()
    }
    pub fn decode(&self, u: &[f64]) -> Params {
        self.dims
            .iter()
            .zip(u)
            .map(|(d, v)| (d.name().to_string(), d.decode(*v)))
            .collect()
    }
    pub fn sample_unit(&self, rng: &mut Rng) -> Vec<f64> {
        (0..self.len()).map(|_| rng.next_f64()).collect()
    }
    /// Latin-hypercube design of `n` points (better coverage than iid sampling).
    pub fn latin_hypercube(&self, n: usize, rng: &mut Rng) -> Vec<Vec<f64>> {
        let d = self.len();
        let mut pts = vec![vec![0.0; d]; n];
        for j in 0..d {
            let perm = rng.permutation(n);
            for i in 0..n {
                pts[i][j] = (perm[i] as f64 + rng.next_f64()) / n as f64;
            }
        }
        pts
    }
}
