//! # dsml-security
//!
//! Security is a core engineering feature of DSML, not an add-on. This crate
//! implements the "DSML Security Guard" and the security primitives the rest of the
//! ecosystem uses:
//!
//! | Threat | Countermeasure here |
//! |---|---|
//! | Malicious / tampered model files | [`crypto`] hashes, [`signing`] HMAC signatures, size limits in [`guard`] |
//! | Data poisoning | [`guard::SecurityGuard::scan_dataset`] (conflicting duplicates, label noise, outliers) |
//! | Unauthorised access | [`access`] RBAC, hashed API keys, tenant isolation |
//! | Model theft / scraping | [`access::RateLimiter`], quotas, [`audit`] logs |
//! | Membership inference | [`privacy::membership_inference_risk`], differential privacy mechanisms |
//! | Adversarial inputs | [`robustness`] perturbation testing and the [`robustness::InputGuard`] |
//! | Resource exhaustion | [`sandbox`] time limits, `dsml_core::MemoryBudget` |
//! | Secret leakage | [`redact`] |
//! | Dependency / plugin attacks | [`supply_chain`] hash-pinned manifests, plugin allow-list, SBOM |
//!
//! No software can guarantee it will never be compromised. The goal is defence in
//! depth with secure defaults. The cryptographic primitives here (SHA-256, HMAC) are
//! implemented from the specifications and verified against the official test
//! vectors; deployments with strict compliance needs should swap them for an audited
//! crypto library (see SECURITY.md). Encryption at rest is intentionally *not*
//! hand-rolled: integrate a vetted AEAD implementation or a KMS.

pub mod access;
pub mod aead;
pub mod audit;
pub mod crypto;
pub mod ed25519;
pub mod guard;
pub mod privacy;
pub mod redact;
pub mod robustness;
pub mod sandbox;
pub mod siem;
pub mod signing;
pub mod supply_chain;

pub use audit::AuditLog;
pub use crypto::{hmac_sha256, sha256, sha256_hex, to_hex};
pub use guard::{SecurityGuard, SecurityPolicy};
pub use signing::Signer;
