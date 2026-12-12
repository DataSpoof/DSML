//! Artifact signing and verification with key identifiers and key rotation.
//!
//! Two algorithms are supported:
//!
//! * **HMAC-SHA256** (`Signer::new`) — a shared secret. This proves integrity and that the artifact came
//!   from a holder of the key, for example an organisation's own model registry.
//! * **Ed25519** (`Signer::ed25519`, `Signer::ed25519_verifier`) — public-key signatures (RFC 8032).
//!   A publisher signs with a private seed, and anyone can verify with the public key alone. Use this
//!   for models distributed to third parties.
//!
//! A `Signer` can hold keys of both kinds (one key ring). Verification picks the key by id
//! and fails closed on:
//! * an unknown id;
//! * an algorithm mismatch;
//! * malformed input.

use crate::crypto::{constant_time_eq, from_hex, hmac_sha256, to_hex};
use crate::ed25519;
use dsml_core::{DsmlError, Result};

/// Signature algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SigAlg {
    HmacSha256,
    Ed25519,
}

impl SigAlg {
    fn tag(self) -> &'static str {
        match self {
            SigAlg::HmacSha256 => "hmac-sha256",
            SigAlg::Ed25519 => "ed25519",
        }
    }
    fn hex_len(self) -> usize {
        match self {
            SigAlg::HmacSha256 => 64,
            SigAlg::Ed25519 => 128,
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
        let alg = match a {
            "hmac-sha256" => SigAlg::HmacSha256,
            "ed25519" => SigAlg::Ed25519,
            _ => {
                return Err(DsmlError::security(format!(
                    "unsupported signature algorithm `{a}`"
                )))
            }
        };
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
    Ed25519Secret { seed: [u8; 32], public: [u8; 32] },
    Ed25519Public([u8; 32]),
}

impl Key {
    fn alg(&self) -> SigAlg {
        match self {
            Key::Hmac(_) => SigAlg::HmacSha256,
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
        self.keys.retain(|(k, _)| k != id);
        self.keys.push((id.to_string(), key));
        if activate {
            self.active = Some(self.keys.len() - 1);
        } else if let Some(a) = self.active {
            // `retain` may have shifted indices; re-resolve the active key by position
            self.active = Some(a.min(self.keys.len() - 1));
        }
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
            Key::Ed25519Public(_) => {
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
}
