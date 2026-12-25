//! Artifact signing and verification with key identifiers and key rotation.
//!
//! Three algorithms are supported:
//!
//! * **HMAC-SHA256** (`Signer::new`) — a shared secret. This proves integrity and that the artifact came
//!   from a holder of the key, for example an organisation's own model registry.
//! * **Ed25519** (`Signer::ed25519`, `Signer::ed25519_verifier`) — public-key signatures (RFC 8032).
//!   A publisher signs with a private seed, and anyone can verify with the public key alone. Use this
//!   for models distributed to third parties.
//! * **Ed25519 + ML-DSA-65** (`Signer::hybrid`, `Signer::hybrid_verifier`) — both signatures must
//!   verify, so models stay protected even against a future quantum computer.
//!
//! A `Signer` can hold keys of all kinds (one key ring). Verification picks the key by id
//! and fails closed on:
//! * an unknown id;
//! * an algorithm mismatch;
//! * malformed input.

use crate::crypto::{constant_time_eq, from_hex, hmac_sha256, to_hex};
use crate::ed25519;
use crate::mldsa::{self, Level};
use dsml_core::{DsmlError, Result};

/// Signature algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SigAlg {
    HmacSha256,
    Ed25519,
    /// Ed25519 and ML-DSA-65 together.
    Hybrid,
}

impl SigAlg {
    pub(crate) fn parse(tag: &str) -> Option<Self> {
        [SigAlg::HmacSha256, SigAlg::Ed25519, SigAlg::Hybrid]
            .into_iter()
            .find(|a| a.tag() == tag)
    }
    pub(crate) fn tag(self) -> &'static str {
        match self {
            SigAlg::HmacSha256 => "hmac-sha256",
            SigAlg::Ed25519 => "ed25519",
            SigAlg::Hybrid => "ed25519+mldsa65",
        }
    }
    fn hex_len(self) -> usize {
        match self {
            SigAlg::HmacSha256 => 64,
            SigAlg::Ed25519 => 128,
            SigAlg::Hybrid => 2 * (64 + 3309),
        }
    }
}

/// A signature with the algorithm and the id of the key that produced it.
#[derive(Clone, Debug, PartialEq)]
pub struct Signature {
    pub alg: SigAlg,
    pub key_id: String,
    pub sig_hex: String,
}

impl Signature {
    /// `alg:key_id:hex`
    pub fn encode(&self) -> String {
        format!("{}:{}:{}", self.alg.tag(), self.key_id, self.sig_hex)
    }
    pub fn decode(s: &str) -> Result<Signature> {
        let mut it = s.splitn(3, ':');
        let (a, k, m) = match (it.next(), it.next(), it.next()) {
            (Some(a), Some(k), Some(m)) => (a, k, m),
            _ => return Err(DsmlError::security("malformed signature string")),
        };
        let alg = SigAlg::parse(a)
            .ok_or_else(|| DsmlError::security(format!("unsupported signature algorithm `{a}`")))?;
        if m.len() != alg.hex_len() || !m.bytes().all(|b| b.is_ascii_hexdigit()) || k.is_empty() {
            return Err(DsmlError::security("malformed signature string"));
        }
        Ok(Signature {
            alg,
            key_id: k.to_string(),
            sig_hex: m.to_ascii_lowercase(),
        })
    }
}

#[derive(Clone)]
enum Key {
    Hmac(Vec<u8>),
    Ed25519Secret {
        seed: [u8; 32],
        public: [u8; 32],
    },
    Ed25519Public([u8; 32]),
    HybridSecret {
        ed: [u8; 32],
        pq: [u8; 32],
        public: Vec<u8>,
    },
    HybridPublic(Vec<u8>),
}

/// Bytes of a hybrid public key: Ed25519 (32) followed by ML-DSA-65 (1952).
pub const HYBRID_PUBLIC_LEN: usize = 32 + 1952;

/// What both halves of a hybrid signature sign. The prefix keeps either half from being passed off
/// as a plain Ed25519 or ML-DSA signature of the payload.
fn hybrid_message(payload: &[u8]) -> Vec<u8> {
    [b"dsml-hybrid-signature/1\0", payload].concat()
}

/// Independent secret seeds for the two algorithms, derived from one.
fn hybrid_seeds(seed: &[u8; 32]) -> ([u8; 32], [u8; 32]) {
    (
        hmac_sha256(seed, b"dsml-hybrid/1 ed25519"),
        hmac_sha256(seed, b"dsml-hybrid/1 ml-dsa-65"),
    )
}

fn hybrid_verify(public: &[u8], payload: &[u8], sig: &[u8]) -> bool {
    if public.len() != HYBRID_PUBLIC_LEN || sig.len() < 64 {
        return false;
    }
    let msg = hybrid_message(payload);
    let (ed_pk, pq_pk) = public.split_at(32);
    let (ed_sig, pq_sig) = sig.split_at(64);
    let ed_ok = match (ed_pk.try_into(), ed_sig.try_into()) {
        (Ok(pk), Ok(s)) => ed25519::verify(pk, &msg, s).is_ok(),
        _ => false,
    };
    ed_ok && mldsa::verify(Level::MlDsa65, pq_pk, &msg, b"", pq_sig).is_ok()
}

impl Key {
    fn alg(&self) -> SigAlg {
        match self {
            Key::Hmac(_) => SigAlg::HmacSha256,
            Key::HybridSecret { .. } | Key::HybridPublic(_) => SigAlg::Hybrid,
            _ => SigAlg::Ed25519,
        }
    }
}

/// A key ring that signs and verifies byte payloads.
#[derive(Clone)]
pub struct Signer {
    keys: Vec<(String, Key)>,
    active: Option<usize>,
}

impl std::fmt::Debug for Signer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Never print key material.
        f.debug_struct("Signer")
            .field(
                "key_ids",
                &self
                    .keys
                    .iter()
                    .map(|(k, key)| format!("{k} ({})", key.alg().tag()))
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

fn check_id(key_id: &str) -> Result<()> {
    if key_id.is_empty() || key_id.contains(':') || key_id.chars().any(char::is_whitespace) {
        return Err(DsmlError::security(
            "key ids must be non-empty and contain no ':' or whitespace",
        ));
    }
    Ok(())
}

fn check_hmac_key(key: &[u8]) -> Result<()> {
    if key.len() < 32 {
        return Err(DsmlError::security(
            "signing keys must be at least 32 bytes (256 bits)",
        ));
    }
    Ok(())
}

impl Signer {
    /// HMAC-SHA256 signer with one key. Keys shorter than 32 bytes are rejected.
    pub fn new(key_id: &str, key: &[u8]) -> Result<Self> {
        check_id(key_id)?;
        check_hmac_key(key)?;
        Ok(Signer {
            keys: vec![(key_id.to_string(), Key::Hmac(key.to_vec()))],
            active: Some(0),
        })
    }
    /// Ed25519 signer from a 32-byte secret seed (keep the seed secret; publish [`Signer::public_key`]).
    pub fn ed25519(key_id: &str, seed: &[u8; 32]) -> Result<Self> {
        check_id(key_id)?;
        let public = ed25519::public_key(seed);
        Ok(Signer {
            keys: vec![(
                key_id.to_string(),
                Key::Ed25519Secret {
                    seed: *seed,
                    public,
                },
            )],
            active: Some(0),
        })
    }
    /// Verify-only key ring holding an Ed25519 public key.
    pub fn ed25519_verifier(key_id: &str, public_key: &[u8; 32]) -> Result<Self> {
        check_id(key_id)?;
        Ok(Signer {
            keys: vec![(key_id.to_string(), Key::Ed25519Public(*public_key))],
            active: None,
        })
    }
    /// Post-quantum signer from a 32-byte secret seed: every signature consists of an Ed25519 and an
    /// ML-DSA-65 signature, and **both** must verify. It stays secure if either algorithm is broken.
    /// Publish [`Signer::hybrid_public_key`].
    pub fn hybrid(key_id: &str, seed: &[u8; 32]) -> Result<Self> {
        check_id(key_id)?;
        let (ed, pq) = hybrid_seeds(seed);
        let mut public = ed25519::public_key(&ed).to_vec();
        public.extend(mldsa::public_key(Level::MlDsa65, &pq));
        Ok(Signer {
            keys: vec![(key_id.to_string(), Key::HybridSecret { ed, pq, public })],
            active: Some(0),
        })
    }
    /// Verify-only key ring holding a hybrid public key ([`HYBRID_PUBLIC_LEN`] bytes).
    pub fn hybrid_verifier(key_id: &str, public_key: &[u8]) -> Result<Self> {
        let mut ring = Signer {
            keys: vec![],
            active: None,
        };
        ring.add_hybrid_public(key_id, public_key)?;
        Ok(ring)
    }
    /// Trust an additional hybrid public key for verification.
    pub fn add_hybrid_public(&mut self, key_id: &str, public_key: &[u8]) -> Result<()> {
        check_id(key_id)?;
        if public_key.len() != HYBRID_PUBLIC_LEN {
            return Err(DsmlError::security(format!(
                "a hybrid public key has {HYBRID_PUBLIC_LEN} bytes"
            )));
        }
        self.push(key_id, Key::HybridPublic(public_key.to_vec()), false);
        Ok(())
    }
    /// The public key of the active signing key, if it is a hybrid key.
    pub fn hybrid_public_key(&self) -> Option<&[u8]> {
        match &self.keys[self.active?].1 {
            Key::HybridSecret { public, .. } => Some(public),
            _ => None,
        }
    }
    /// Parse a 64-hex-character Ed25519 public key.
    pub fn parse_public_key(hex: &str) -> Result<[u8; 32]> {
        from_hex(hex.trim())
            .and_then(|v| v.try_into().ok())
            .ok_or_else(|| DsmlError::security("an Ed25519 public key must be 64 hex characters"))
    }
    /// Add an HMAC key (key rotation); `activate` makes it the signing key.
    pub fn add_key(&mut self, key_id: &str, key: &[u8], activate: bool) -> Result<()> {
        check_id(key_id)?;
        check_hmac_key(key)?;
        self.push(key_id, Key::Hmac(key.to_vec()), activate);
        Ok(())
    }
    /// Add an Ed25519 signing seed; `activate` makes it the signing key.
    pub fn add_ed25519(&mut self, key_id: &str, seed: &[u8; 32], activate: bool) -> Result<()> {
        check_id(key_id)?;
        self.push(
            key_id,
            Key::Ed25519Secret {
                seed: *seed,
                public: ed25519::public_key(seed),
            },
            activate,
        );
        Ok(())
    }
    /// Trust an additional Ed25519 public key for verification.
    pub fn add_ed25519_public(&mut self, key_id: &str, public_key: &[u8; 32]) -> Result<()> {
        check_id(key_id)?;
        self.push(key_id, Key::Ed25519Public(*public_key), false);
        Ok(())
    }
    fn push(&mut self, id: &str, key: Key, activate: bool) {
        let active = self.active.map(|a| self.keys[a].0.clone());
        self.keys.retain(|(k, _)| k != id);
        self.keys.push((id.to_string(), key));
        // removing a key shifts positions, so find the active key again by its id
        self.active = if activate {
            Some(self.keys.len() - 1)
        } else {
            active.and_then(|a| self.keys.iter().position(|(k, _)| *k == a))
        };
    }
    /// The Ed25519 public key of the active signing key, if it is an Ed25519 key.
    pub fn public_key(&self) -> Option<[u8; 32]> {
        match &self.keys[self.active?].1 {
            Key::Ed25519Secret { public, .. } => Some(*public),
            _ => None,
        }
    }
    /// Sign with the active key. Fails for verify-only key rings.
    pub fn sign(&self, payload: &[u8]) -> Result<Signature> {
        let idx = self
            .active
            .ok_or_else(|| DsmlError::security("this key ring is verify-only (no signing key)"))?;
        let (id, key) = &self.keys[idx];
        let sig_hex = match key {
            Key::Hmac(k) => to_hex(&hmac_sha256(k, payload)),
            Key::Ed25519Secret { seed, .. } => to_hex(&ed25519::sign(seed, payload)),
            Key::HybridSecret { ed, pq, .. } => {
                let msg = hybrid_message(payload);
                let mut sig = ed25519::sign(ed, &msg).to_vec();
                sig.extend(mldsa::sign(Level::MlDsa65, pq, &msg, b"")?);
                to_hex(&sig)
            }
            Key::Ed25519Public(_) | Key::HybridPublic(_) => {
                return Err(DsmlError::security(
                    "the active key is a public key and cannot sign",
                ))
            }
        };
        Ok(Signature {
            alg: key.alg(),
            key_id: id.clone(),
            sig_hex,
        })
    }
    /// Verify; fails closed on unknown key ids, algorithm mismatches or malformed signatures.
    pub fn verify(&self, payload: &[u8], sig: &Signature) -> Result<()> {
        let key = self
            .keys
            .iter()
            .find(|(id, _)| *id == sig.key_id)
            .map(|(_, k)| k)
            .ok_or_else(|| {
                DsmlError::security(format!("unknown signing key id `{}`", sig.key_id))
            })?;
        if key.alg() != sig.alg {
            return Err(DsmlError::security(format!(
                "algorithm mismatch: key `{}` is {} but the signature is {}",
                sig.key_id,
                key.alg().tag(),
                sig.alg.tag()
            )));
        }
        let given = from_hex(&sig.sig_hex)
            .ok_or_else(|| DsmlError::security("signature is not valid hex"))?;
        let ok = match key {
            Key::Hmac(k) => constant_time_eq(&given, &hmac_sha256(k, payload)),
            Key::HybridSecret { public, .. } | Key::HybridPublic(public) => {
                hybrid_verify(public, payload, &given)
            }
            Key::Ed25519Secret { public, .. } | Key::Ed25519Public(public) => {
                let s: [u8; 64] = given
                    .try_into()
                    .map_err(|_| DsmlError::security("Ed25519 signatures are 64 bytes"))?;
                ed25519::verify(public, payload, &s).is_ok()
            }
        };
        if ok {
            Ok(())
        } else {
            Err(DsmlError::security("signature verification failed: the artifact was modified or signed with a different key"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sign_verify_rotate() {
        let mut s = Signer::new("k1", &[7u8; 32]).unwrap();
        let sig = s.sign(b"model bytes").unwrap();
        assert!(s.verify(b"model bytes", &sig).is_ok());
        assert!(s.verify(b"model bytez", &sig).is_err());
        s.add_key("k2", &[9u8; 32], true).unwrap();
        let sig2 = s.sign(b"x").unwrap();
        assert_eq!(sig2.key_id, "k2");
        assert!(
            s.verify(b"model bytes", &sig).is_ok(),
            "old signatures still verify after rotation"
        );
        assert_eq!(Signature::decode(&sig2.encode()).unwrap(), sig2);
        // replacing an old key must not move the active one
        s.add_ed25519_public("k1", &[1u8; 32]).unwrap();
        assert_eq!(s.sign(b"x").unwrap().key_id, "k2");
        assert!(Signer::new("weak", b"short").is_err());
        assert!(Signer::new("bad:id", &[1u8; 32]).is_err());
        assert!(!format!("{s:?}").contains('7'));
    }

    #[test]
    fn ed25519_publisher_and_verifier() {
        let publisher = Signer::ed25519("acme-2026", &[5u8; 32]).unwrap();
        let pk = publisher.public_key().unwrap();
        let sig = publisher.sign(b"weights").unwrap();
        assert_eq!(sig.alg, SigAlg::Ed25519);
        let wire = sig.encode();
        assert!(wire.starts_with("ed25519:acme-2026:"));

        // the consumer holds only the public key
        let consumer = Signer::ed25519_verifier(
            "acme-2026",
            &Signer::parse_public_key(&to_hex(&pk)).unwrap(),
        )
        .unwrap();
        assert!(consumer
            .verify(b"weights", &Signature::decode(&wire).unwrap())
            .is_ok());
        assert!(consumer
            .verify(b"weightz", &Signature::decode(&wire).unwrap())
            .is_err());
        assert!(
            consumer.sign(b"x").is_err(),
            "verify-only rings cannot sign"
        );

        // algorithm confusion: an HMAC signature under the same key id is rejected
        let hmac = Signer::new("acme-2026", &[1u8; 32])
            .unwrap()
            .sign(b"weights")
            .unwrap();
        assert!(consumer.verify(b"weights", &hmac).is_err());

        // mixed key ring
        let mut ring = Signer::new("internal", &[2u8; 32]).unwrap();
        ring.add_ed25519_public("acme-2026", &pk).unwrap();
        assert!(ring.verify(b"weights", &sig).is_ok());
        assert!(Signature::decode("ed25519:k:abcd").is_err());
        assert!(Signature::decode("rsa:k:00").is_err());
    }

    #[test]
    fn hybrid_needs_both_halves() {
        let s = Signer::hybrid("pq", &[5u8; 32]).unwrap();
        let wire = s.sign(b"weights").unwrap().encode();
        let v = Signer::hybrid_verifier("pq", s.hybrid_public_key().unwrap()).unwrap();
        let sig = Signature::decode(&wire).unwrap();
        v.verify(b"weights", &sig).unwrap();
        assert!(v.verify(b"weightz", &sig).is_err() && v.sign(b"x").is_err());
        let other = Signer::hybrid("pq", &[6u8; 32]).unwrap();
        let theirs = other.sign(b"weights").unwrap();
        // swap in one half of a signature by another key: the remaining good half is not enough
        for (a, b) in [(&sig, &theirs), (&theirs, &sig)] {
            let mut mixed = sig.clone();
            mixed.sig_hex = a.sig_hex[..128].to_string() + &b.sig_hex[128..];
            assert!(v.verify(b"weights", &mixed).is_err());
        }
        assert!(Signature::decode(&wire[..wire.len() - 2]).is_err());
    }
}
