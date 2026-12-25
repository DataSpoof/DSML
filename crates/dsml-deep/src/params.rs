//! Parameter storage, binding to a tape, and safetensors (de)serialisation.

use dsml_core::{DsmlError, Result};
use dsml_tensor::{Grads, Tape, Tensor, Var};
use std::collections::BTreeMap;

/// Index of a parameter in a [`ParamStore`].
pub type ParamId = usize;

/// Named trainable tensors.
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct ParamStore {
    pub tensors: Vec<Tensor>,
    pub names: Vec<String>,
    /// Parameters excluded from weight decay (biases, norms).
    pub no_decay: Vec<bool>,
    /// Frozen parameters are not updated by optimisers (fine-tuning / transfer learning).
    pub frozen: Vec<bool>,
}

impl ParamStore {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add(&mut self, name: &str, t: Tensor) -> ParamId {
        let nd = name.ends_with("bias") || name.contains("norm") || t.ndim() <= 1;
        self.tensors.push(t);
        self.names.push(name.to_string());
        self.no_decay.push(nd);
        self.frozen.push(false);
        self.tensors.len() - 1
    }
    pub fn len(&self) -> usize {
        self.tensors.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
    pub fn num_parameters(&self) -> usize {
        self.tensors.iter().map(|t| t.numel()).sum()
    }
    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|i| &self.tensors[i])
    }
    /// Freeze every parameter whose name starts with `prefix`.
    pub fn freeze(&mut self, prefix: &str, frozen: bool) {
        for (i, n) in self.names.iter().enumerate() {
            if n.starts_with(prefix) {
                self.frozen[i] = frozen;
            }
        }
    }
    /// Put every parameter on the tape as a constant: gradients flow through to the inputs only.
    pub fn bind_frozen<'t>(&self, tape: &'t Tape) -> Bound<'t> {
        Bound {
            vars: self
                .tensors
                .iter()
                .map(|t| tape.constant(t.clone()))
                .collect(),
        }
    }
    /// Put every parameter on the tape as a leaf.
    pub fn bind<'t>(&self, tape: &'t Tape) -> Bound<'t> {
        Bound {
            vars: self.tensors.iter().map(|t| tape.leaf(t.clone())).collect(),
        }
    }
    /// Serialise to safetensors bytes.
    pub fn to_safetensors(&self, metadata: &BTreeMap<String, String>) -> Vec<u8> {
        let m: BTreeMap<String, (Vec<usize>, Vec<f32>)> = self
            .names
            .iter()
            .zip(&self.tensors)
            .map(|(n, t)| (n.clone(), (t.shape.clone(), t.data.clone())))
            .collect();
        dsml_serialization::safetensors::save(&m, metadata)
    }
    /// Load weights by name (shapes must match the model's).
    pub fn load_safetensors(&mut self, bytes: &[u8]) -> Result<BTreeMap<String, String>> {
        let st = dsml_serialization::safetensors::load(bytes)?;
        for (i, n) in self.names.iter().enumerate() {
            let t = st
                .tensors
                .get(n)
                .ok_or_else(|| DsmlError::invalid(format!("checkpoint is missing '{n}'")))?;
            if t.shape != self.tensors[i].shape {
                return Err(DsmlError::invalid(format!(
                    "'{n}': checkpoint shape {:?} != model shape {:?}",
                    t.shape, self.tensors[i].shape
                )));
            }
            self.tensors[i].data = t.data.clone();
        }
        Ok(st.metadata)
    }
    pub fn all_finite(&self) -> bool {
        self.tensors.iter().all(|t| t.all_finite())
    }
}

/// Parameters bound to one tape.
pub struct Bound<'t> {
    pub vars: Vec<Var<'t>>,
}
impl<'t> Bound<'t> {
    pub fn v(&self, id: ParamId) -> Var<'t> {
        self.vars[id]
    }
    /// Gradients for each parameter (zeros if unused).
    pub fn grads(&self, g: &Grads) -> Vec<Tensor> {
        self.vars
            .iter()
            .map(|v| {
                g.get(*v)
                    .cloned()
                    .unwrap_or_else(|| Tensor::zeros(&v.shape()))
            })
            .collect()
    }
}
