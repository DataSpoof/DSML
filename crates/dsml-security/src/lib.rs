//! # dsml-security
//!
//! Security is a core engineering feature of DSML, not an add-on. This crate
//! implements the "DSML Security Guard" and the security primitives the rest of the
//! ecosystem uses:
//!
//! | Threat | Countermeasure here |
//! |---|---|
//! | Malicious / tampered model files | [`crypto`] hashes, [`signing`] (Ed25519, ML-DSA, HMAC), [`provenance`], size limits in [`guard`] |
//! | Outdated models | [`release`] signed versions with expiry and rollback protection |
//! | Stolen model files | [`envelope`] encryption, with keys in memory or in a key service |
//! | Data poisoning | [`guard::SecurityGuard::scan_dataset`] (conflicting duplicates, label noise, outliers), [`poison`] |
//! | Unauthorised access | [`access`] RBAC, tenant isolation, [`apikeys`] keys that expire and are limited |
//! | Model theft / scraping | [`access::RateLimiter`], quotas, [`extraction`] monitoring, [`audit`] logs with signed checkpoints |
//! | Membership inference | [`privacy::membership_inference_risk`], differential privacy mechanisms, [`accountant`] |
//! | Predictable secrets | [`rng::SecureRng`] |
//! | Adversarial inputs | [`robustness`] perturbation testing and the [`robustness::InputGuard`] |
//! | Resource exhaustion | [`sandbox`] time limits, `dsml_core::MemoryBudget` |
//! | Secret leakage | [`redact`] |
//! | Dependency / plugin attacks | [`supply_chain`] hash-pinned manifests, plugin allow-list, SBOM |
//!
//! No software can guarantee it will never be compromised. The goal is defence in
//! depth with secure defaults. The cryptographic primitives here are implemented from
//! the specifications and verified against the official test vectors, but have not been
//! audited by an outside party. Deployments with strict compliance needs should use an
//! audited library or a key service instead (see SECURITY.md).

pub mod access;
pub mod accountant;
pub mod aead;
pub mod apikeys;
pub mod audit;
pub mod crypto;
pub mod dpnoise;
pub mod ed25519;
pub mod envelope;
pub mod extraction;
pub mod guard;
pub mod keccak;
pub mod mldsa;
pub mod poison;
pub mod privacy;
pub mod provenance;
pub mod redact;
pub mod release;
pub mod rng;
pub mod robustness;
pub mod sandbox;
pub mod siem;
pub mod signing;
pub mod supply_chain;

pub use audit::AuditLog;
pub use crypto::{hmac_sha256, sha256, sha256_hex, to_hex};
pub use guard::{SecurityGuard, SecurityPolicy};
pub use rng::SecureRng;
pub use signing::{Signature, Signer};
