//! Signed model provenance: which data, code and settings produced a model.
//!
//! The record is an [in-toto](https://in-toto.io) statement with an SLSA v1 build predicate inside a
//! DSSE envelope, the format that supply-chain tools already read. DSML signs envelopes with its own
//! key rings; other tools can check the Ed25519 ones.

use crate::crypto::{from_hex, sha256_hex, to_hex};
use crate::signing::{SigAlg, Signature, Signer};
use dsml_core::{DsmlError, Json, Result};
use std::collections::BTreeMap;

const PAYLOAD_TYPE: &str = "application/vnd.in-toto+json";
const PREDICATE: &str = "https://slsa.dev/provenance/v1";
const BUILD_TYPE: &str = "https://github.com/DataSpoof/DSML/provenance/training/v1";

/// How a model was made.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Provenance {
    /// Model file name and SHA-256.
    pub model: (String, String),
    /// Everything that went in: data files, code commit, base model. Name to SHA-256 (or commit id).
    pub materials: BTreeMap<String, String>,
    /// Algorithm, hyper-parameters, random seed.
    pub parameters: BTreeMap<String, String>,
    /// Who or what ran the training, for example a CI job's URL.
    pub builder: String,
}

impl Provenance {
    pub fn new(model_name: &str, model: &[u8], builder: &str) -> Self {
        Provenance {
            model: (model_name.to_string(), sha256_hex(model)),
            builder: builder.to_string(),
            ..Default::default()
        }
    }
    /// Record an input by its contents.
    pub fn material(mut self, name: &str, bytes: &[u8]) -> Self {
        self.materials.insert(name.to_string(), sha256_hex(bytes));
        self
    }
    /// Record the source code by its commit id.
    pub fn commit(mut self, repository: &str, id: &str) -> Self {
        self.materials.insert(repository.into(), id.into());
        self
    }
    pub fn parameter(mut self, name: &str, value: impl ToString) -> Self {
        self.parameters.insert(name.into(), value.to_string());
        self
    }

    /// The unsigned in-toto statement.
    pub fn statement(&self) -> Json {
        let digest = |id: &str| {
            // SHA-256 values have 64 characters; git commit ids have 40
            let kind = if id.len() == 64 {
                "sha256"
            } else {
                "gitCommit"
            };
            Json::object().with(kind, id)
        };
        let materials: Vec<Json> = self
            .materials
            .iter()
            .map(|(n, d)| {
                Json::object()
                    .with("uri", n.as_str())
                    .with("digest", digest(d))
            })
            .collect();
        let mut parameters = Json::object();
        for (k, v) in &self.parameters {
            parameters.insert(k.clone(), v.as_str());
        }
        let subject = Json::object()
            .with("name", self.model.0.as_str())
            .with("digest", digest(&self.model.1));
        Json::object()
            .with("_type", "https://in-toto.io/Statement/v1")
            .with("subject", vec![subject])
            .with("predicateType", PREDICATE)
            .with(
                "predicate",
                Json::object()
                    .with(
                        "buildDefinition",
                        Json::object()
                            .with("buildType", BUILD_TYPE)
                            .with("externalParameters", parameters)
                            .with("resolvedDependencies", materials),
                    )
                    .with(
                        "runDetails",
                        Json::object()
                            .with("builder", Json::object().with("id", self.builder.as_str())),
                    ),
            )
    }

    /// Sign, returning a DSSE envelope.
    pub fn sign(&self, signer: &Signer) -> Result<String> {
        let payload = self.statement().to_string_compact();
        let sig = signer.sign(&pae(payload.as_bytes()))?;
        let raw = from_hex(&sig.sig_hex)
            .ok_or_else(|| DsmlError::security("the signer returned a malformed signature"))?;
        let entry = Json::object()
            // the algorithm is kept so that a key ring can refuse a mismatch
            .with("keyid", format!("{}:{}", sig.alg.tag(), sig.key_id))
            .with("sig", b64(&raw));
        Ok(Json::object()
            .with("payloadType", PAYLOAD_TYPE)
            .with("payload", b64(payload.as_bytes()))
            .with("signatures", vec![entry])
            .to_string_pretty())
    }

    /// Verify the envelope and that it describes exactly this model file.
    pub fn verify(envelope: &str, model: &[u8], keys: &Signer) -> Result<Provenance> {
        let bad = |m: &str| DsmlError::security(format!("provenance: {m}"));
        let e = Json::parse(envelope)?;
        if e.req_str("payloadType")? != PAYLOAD_TYPE {
            return Err(bad("unexpected payload type"));
        }
        let payload = unb64(e.req_str("payload")?).ok_or_else(|| bad("malformed payload"))?;
        let sigs = e.get("signatures").and_then(Json::as_array);
        let ok = sigs.into_iter().flatten().any(|s| {
            let read = || {
                let (alg, key_id) = s.req_str("keyid").ok()?.split_once(':')?;
                Some(Signature {
                    alg: SigAlg::parse(alg)?,
                    key_id: key_id.to_string(),
                    sig_hex: to_hex(&unb64(s.req_str("sig").ok()?)?),
                })
            };
            read().is_some_and(|s| keys.verify(&pae(&payload), &s).is_ok())
        });
        if !ok {
            return Err(bad("no signature by a trusted key"));
        }
        let text = std::str::from_utf8(&payload).map_err(|_| bad("the payload is not text"))?;
        let p = Self::parse(&Json::parse(text)?).ok_or_else(|| bad("unexpected statement"))?;
        if p.model.1 != sha256_hex(model) {
            return Err(bad("it describes a different model file"));
        }
        Ok(p)
    }

    fn parse(j: &Json) -> Option<Provenance> {
        if j.req_str("predicateType").ok()? != PREDICATE {
            return None;
        }
        let digest = |j: &Json| -> Option<String> {
            let d = j.get("digest")?;
            let v = d.get("sha256").or_else(|| d.get("gitCommit"))?;
            Some(v.as_str()?.to_string())
        };
        let [subject] = &j.get("subject")?.as_array()?[..] else {
            return None;
        };
        let def = j.get("predicate")?.get("buildDefinition")?;
        if def.req_str("buildType").ok()? != BUILD_TYPE {
            return None;
        }
        let run = j.get("predicate")?.get("runDetails")?;
        Some(Provenance {
            model: (subject.req_str("name").ok()?.into(), digest(subject)?),
            materials: def
                .get("resolvedDependencies")?
                .as_array()?
                .iter()
                .map(|m| Some((m.req_str("uri").ok()?.to_string(), digest(m)?)))
                .collect::<Option<_>>()?,
            parameters: def
                .get("externalParameters")?
                .as_object()?
                .iter()
                .map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
                .collect::<Option<_>>()?,
            builder: run.get("builder")?.req_str("id").ok()?.into(),
        })
    }
}

/// DSSE pre-authentication encoding: the exact bytes that are signed.
fn pae(payload: &[u8]) -> Vec<u8> {
    let head = format!(
        "DSSEv1 {} {PAYLOAD_TYPE} {} ",
        PAYLOAD_TYPE.len(),
        payload.len()
    );
    [head.as_bytes(), payload].concat()
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64(data: &[u8]) -> String {
    let mut o = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (0..3).fold(0u32, |n, i| n << 8 | u32::from(*c.get(i).unwrap_or(&0)));
        for i in 0..4 {
            o.push(if i <= c.len() {
                B64[(n >> (18 - 6 * i) & 63) as usize] as char
            } else {
                '='
            });
        }
    }
    o
}

fn unb64(s: &str) -> Option<Vec<u8>> {
    let s = s.trim_end_matches('=').as_bytes();
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    for c in s.chunks(4) {
        let mut n = 0u32;
        for i in 0..4 {
            let v = match c.get(i) {
                Some(x) => B64.iter().position(|b| b == x)?,
                None => 0,
            };
            n = n << 6 | v as u32;
        }
        let bytes = [(n >> 16) as u8, (n >> 8) as u8, n as u8];
        out.extend(bytes.get(..c.len().checked_sub(1)?)?);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_statement_binds_model_and_inputs() {
        for s in ["", "f", "fo", "foo", "foob"] {
            assert_eq!(unb64(&b64(s.as_bytes())).unwrap(), s.as_bytes());
        }
        assert_eq!(b64(b"foob"), "Zm9vYg==");
        let key = Signer::hybrid("trainer", &[4; 32]).unwrap();
        let p = Provenance::new("churn.dsmf", b"weights", "ci/run/17")
            .material("train.csv", b"a,b\n1,2\n")
            .commit("https://example.com/repo", &"ab".repeat(20))
            .parameter("model", "RandomForestClassifier")
            .parameter("random_state", 7);
        let e = p.sign(&key).unwrap();
        assert_eq!(Provenance::verify(&e, b"weights", &key).unwrap(), p);
        assert!(Provenance::verify(&e, b"other", &key).is_err());
        let stranger = Signer::hybrid("trainer", &[5; 32]).unwrap();
        assert!(Provenance::verify(&e, b"weights", &stranger).is_err());
        // claim different training data
        let j = Json::parse(&e).unwrap();
        let mut lie = p.clone();
        lie.materials
            .insert("train.csv".into(), sha256_hex(b"clean"));
        let forged = b64(lie.statement().to_string_compact().as_bytes());
        let e2 = e.replace(j.req_str("payload").unwrap(), &forged);
        assert!(e2 != e && Provenance::verify(&e2, b"weights", &key).is_err());
    }
}
