//! Encode a [`State`] tree into a DSMF [`ModelArtifact`] and back.
//!
//! * Numeric arrays and matrices become binary tensors (`s0`, `s1`, …), which are exact and compact.
//! * Structure, scalars and strings become JSON under `metadata["state"]`.
//! * Special JSON objects are `{"$t": name}` (tensor reference), `{"$f": "nan"|"inf"|"-inf"}`
//!   (non-finite float) and `{"$i": "digits"}` (integer beyond ±2^53).
//!
//! Artifacts written this way use `schema_version = 2` and `metadata["format"] = "state"`.
//! Loading never executes anything: the decoder only builds a `State`, and each type's
//! `Stateful::from_state` validates ranges and shapes.

use crate::artifact::ModelArtifact;
use dsml_core::json::Json;
use dsml_core::state::{State, Stateful};
use dsml_core::{DsmlError, Estimator, Result, Transformer};
use std::collections::BTreeMap;

/// Schema version of state-encoded artifacts.
pub const STATE_SCHEMA: u32 = 2;
const EXACT_INT: i64 = 1 << 53;

fn encode(s: &State, a: &mut ModelArtifact, next: &mut usize) -> Json {
    let mut tensor = |shape: Vec<usize>, data: &[f64], a: &mut ModelArtifact| {
        let name = format!("s{next}");
        *next += 1;
        a.tensors.insert(name.clone(), (shape, data.to_vec()));
        Json::Object(
            [("$t".to_string(), Json::String(name))]
                .into_iter()
                .collect(),
        )
    };
    match s {
        State::Null => Json::Null,
        State::Bool(b) => Json::Bool(*b),
        State::Int(i) if i.abs() <= EXACT_INT => Json::Number(*i as f64),
        State::Int(i) => Json::Object(
            [("$i".to_string(), Json::String(i.to_string()))]
                .into_iter()
                .collect(),
        ),
        State::Float(f) if f.is_finite() => Json::Number(*f),
        State::Float(f) => {
            let tag = if f.is_nan() {
                "nan"
            } else if *f > 0.0 {
                "inf"
            } else {
                "-inf"
            };
            Json::Object(
                [("$f".to_string(), Json::String(tag.into()))]
                    .into_iter()
                    .collect(),
            )
        }
        State::Str(t) => Json::String(t.clone()),
        State::Floats(v) => tensor(vec![v.len()], v, a),
        State::Matrix { rows, cols, data } => tensor(vec![*rows, *cols], data, a),
        State::List(l) => Json::Array(l.iter().map(|x| encode(x, a, next)).collect()),
        State::Map(m) => Json::Object(
            m.iter()
                .map(|(k, v)| (k.clone(), encode(v, a, next)))
                .collect::<BTreeMap<_, _>>(),
        ),
    }
}

fn decode(j: &Json, a: &ModelArtifact) -> Result<State> {
    Ok(match j {
        Json::Null => State::Null,
        Json::Bool(b) => State::Bool(*b),
        Json::Number(n) => State::Float(*n),
        Json::String(s) => State::Str(s.clone()),
        Json::Array(v) => State::List(v.iter().map(|x| decode(x, a)).collect::<Result<_>>()?),
        Json::Object(o) => {
            if o.len() == 1 {
                if let Some(Json::String(name)) = o.get("$t") {
                    let (shape, data) = a.tensors.get(name).ok_or_else(|| {
                        DsmlError::serialization(format!(
                            "state references missing tensor `{name}`"
                        ))
                    })?;
                    return match shape.as_slice() {
                        [n] if *n == data.len() => Ok(State::Floats(data.clone())),
                        [r, c] if r.checked_mul(*c) == Some(data.len()) => Ok(State::Matrix {
                            rows: *r,
                            cols: *c,
                            data: data.clone(),
                        }),
                        _ => Err(DsmlError::serialization(format!(
                            "tensor `{name}` has an invalid shape for model state"
                        ))),
                    };
                }
                if let Some(Json::String(t)) = o.get("$f") {
                    return Ok(State::Float(match t.as_str() {
                        "nan" => f64::NAN,
                        "inf" => f64::INFINITY,
                        "-inf" => f64::NEG_INFINITY,
                        _ => return Err(DsmlError::serialization("invalid non-finite float tag")),
                    }));
                }
                if let Some(Json::String(t)) = o.get("$i") {
                    return t
                        .parse()
                        .map(State::Int)
                        .map_err(|_| DsmlError::serialization("invalid big integer in state"));
                }
            }
            State::Map(
                o.iter()
                    .map(|(k, v)| Ok((k.clone(), decode(v, a)?)))
                    .collect::<Result<_>>()?,
            )
        }
    })
}

/// Build an artifact of `model_type` from a state tree.
pub fn artifact_from_state(model_type: &str, state: &State) -> ModelArtifact {
    let mut a = ModelArtifact::new(model_type, STATE_SCHEMA);
    let mut next = 0usize;
    let j = encode(state, &mut a, &mut next);
    a.set_meta("format", "state");
    a.metadata.insert("state", j);
    a
}

/// True if `a` was written by [`artifact_from_state`].
pub fn is_state_artifact(a: &ModelArtifact) -> bool {
    a.schema_version >= STATE_SCHEMA
        && a.metadata.get("format").and_then(Json::as_str) == Some("state")
}

/// Recover the state tree from an artifact written by [`artifact_from_state`].
pub fn state_from_artifact(a: &ModelArtifact) -> Result<State> {
    if !is_state_artifact(a) {
        return Err(DsmlError::serialization(format!(
            "artifact `{}` (schema {}) is not a state-encoded artifact",
            a.model_type, a.schema_version
        )));
    }
    decode(a.meta("state")?, a)
}

/// Save any [`Stateful`] value (for example an anomaly detector) under a type name.
pub fn save_stateful<T: Stateful>(value: &T, model_type: &str) -> Result<ModelArtifact> {
    Ok(artifact_from_state(model_type, &value.to_state()?))
}

/// Load a [`Stateful`] value, checking the type name.
pub fn load_stateful<T: Stateful>(a: &ModelArtifact, model_type: &str) -> Result<T> {
    a.expect_type(model_type)?;
    T::from_state(&state_from_artifact(a)?)
}

/// Persist any estimator that supports `save_state` (all DSML estimators do).
pub fn estimator_to_artifact(e: &dyn Estimator) -> Result<ModelArtifact> {
    let mut a = artifact_from_state(e.name(), &e.save_state()?);
    a.set_meta("kind", "estimator");
    Ok(a)
}

/// Rebuild an estimator from [`estimator_to_artifact`] output. The type must be registered
/// (`dsml_learn::register_persistence()` or `dsml::register_all()` do this).
pub fn estimator_from_artifact(a: &ModelArtifact) -> Result<Box<dyn Estimator>> {
    dsml_core::state::estimator_from_state(&a.model_type, &state_from_artifact(a)?)
}

/// Persist any transformer that supports `save_state`.
pub fn transformer_to_artifact(t: &dyn Transformer) -> Result<ModelArtifact> {
    let mut a = artifact_from_state(t.name(), &t.save_state()?);
    a.set_meta("kind", "transformer");
    Ok(a)
}

/// Rebuild a transformer from [`transformer_to_artifact`] output.
pub fn transformer_from_artifact(a: &ModelArtifact) -> Result<Box<dyn Transformer>> {
    dsml_core::state::transformer_from_state(&a.model_type, &state_from_artifact(a)?)
}

/// Persist any clusterer that supports `save_state`.
pub fn clusterer_to_artifact(c: &dyn dsml_core::Clusterer) -> Result<ModelArtifact> {
    let mut a = artifact_from_state(c.name(), &c.save_state()?);
    a.set_meta("kind", "clusterer");
    Ok(a)
}

/// Rebuild a clusterer from [`clusterer_to_artifact`] output.
pub fn clusterer_from_artifact(a: &ModelArtifact) -> Result<Box<dyn dsml_core::Clusterer>> {
    dsml_core::state::clusterer_from_state(&a.model_type, &state_from_artifact(a)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_roundtrips_through_bytes() {
        let s = State::Map(vec![
            ("coef".into(), State::Floats(vec![1.0, -2.5, f64::NAN])),
            (
                "w".into(),
                State::Matrix {
                    rows: 2,
                    cols: 1,
                    data: vec![3.0, 4.0],
                },
            ),
            ("seed".into(), State::Int(i64::MAX)),
            ("eps".into(), State::Float(f64::NEG_INFINITY)),
            ("name".into(), State::Str("rbf".into())),
            (
                "nested".into(),
                State::List(vec![State::Null, State::Bool(true), State::Float(0.1)]),
            ),
        ]);
        let a = artifact_from_state("Toy", &s);
        let back = ModelArtifact::from_bytes(&a.to_bytes()).unwrap();
        let s2 = state_from_artifact(&back).unwrap();
        assert_eq!(s2.field("seed").unwrap(), &State::Int(i64::MAX));
        assert_eq!(s2.field("w").unwrap(), s.field("w").unwrap());
        assert!(matches!(s2.field("eps").unwrap(), State::Float(f) if *f == f64::NEG_INFINITY));
        match s2.field("coef").unwrap() {
            State::Floats(v) => assert!(v[2].is_nan() && v[1] == -2.5),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn rejects_dangling_tensor_reference() {
        let mut a = artifact_from_state("Toy", &State::Floats(vec![1.0]));
        a.tensors.clear();
        assert!(state_from_artifact(&a).is_err());
        let mut b = ModelArtifact::new("Old", 1);
        b.set_meta("x", 1.0);
        assert!(state_from_artifact(&b).is_err());
    }
}
