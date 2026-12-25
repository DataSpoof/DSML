//! Signing and encryption keys for the command-line tools, taken from the environment.
//!
//! | Variable | Meaning |
//! |---|---|
//! | `DSML_ED25519_SEED_FILE` | file with a 64-hex-character secret seed (signs and verifies) |
//! | `DSML_ED25519_PUBLIC` | the publisher's 64-hex-character public key (verifies) |
//! | `DSML_HYBRID` = `1` | use the seed file for Ed25519 **and** ML-DSA-65 (post-quantum) signatures |
//! | `DSML_HYBRID_PUBLIC_FILE` | file with the publisher's hybrid public key in hex (verifies) |
//! | `DSML_SIGNING_KEY` | shared HMAC-SHA256 secret of at least 32 bytes (signs and verifies) |
//! | `DSML_KEY_ID` | name of the signing key, default `dsml-cli` |
//! | `DSML_ENCRYPTION_KEY_FILE` | file with a 64-hex-character key that encrypts model files |
//! | `DSML_ENCRYPTION_KEY_ID` | name of that key, default `local` |

use dsml_core::{DsmlError, Result};
use dsml_security::crypto::from_hex;
use dsml_security::envelope::LocalKey;
use dsml_security::Signer;

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn hex_file(path: &str) -> Result<Vec<u8>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| DsmlError::security(format!("cannot read {path}: {e}")))?;
    from_hex(text.trim())
        .ok_or_else(|| DsmlError::security(format!("{path} must hold hexadecimal characters")))
}

fn key_file(path: &str) -> Result<[u8; 32]> {
    hex_file(path)?
        .try_into()
        .map_err(|_| DsmlError::security(format!("{path} must hold 64 hex characters")))
}

fn seed_signer(id: &str) -> Option<Result<Signer>> {
    let path = var("DSML_ED25519_SEED_FILE")?;
    let hybrid = var("DSML_HYBRID").is_some_and(|v| v != "0");
    Some(key_file(&path).and_then(|seed| match hybrid {
        true => Signer::hybrid(id, &seed),
        false => Signer::ed25519(id, &seed),
    }))
}

fn public_signer(id: &str) -> Option<Result<Signer>> {
    if let Some(path) = var("DSML_HYBRID_PUBLIC_FILE") {
        return Some(hex_file(&path).and_then(|k| Signer::hybrid_verifier(id, &k)));
    }
    let hex = var("DSML_ED25519_PUBLIC")?;
    Some(Signer::parse_public_key(&hex).and_then(|k| Signer::ed25519_verifier(id, &k)))
}

fn from_env(to_sign: bool) -> Result<Signer> {
    let id = var("DSML_KEY_ID").unwrap_or_else(|| "dsml-cli".into());
    let key = if to_sign {
        seed_signer(&id)
    } else {
        // the narrowest key first: a verifier should not need the secret
        public_signer(&id).or_else(|| seed_signer(&id))
    };
    if let Some(s) = key {
        return s;
    }
    match var("DSML_SIGNING_KEY") {
        Some(k) => Signer::new(&id, k.as_bytes()),
        None => Err(DsmlError::security(if to_sign {
            "no signing key: set DSML_ED25519_SEED_FILE or DSML_SIGNING_KEY"
        } else {
            "no verification key: set DSML_ED25519_PUBLIC, DSML_HYBRID_PUBLIC_FILE, \
             DSML_ED25519_SEED_FILE or DSML_SIGNING_KEY"
        })),
    }
}

/// The key for creating signatures.
pub fn signer() -> Result<Signer> {
    from_env(true)
}

/// The key for checking signatures.
pub fn verifier() -> Result<Signer> {
    from_env(false)
}

/// The key for encrypting model files, if one is configured.
pub fn encryption_key() -> Result<Option<LocalKey>> {
    let id = var("DSML_ENCRYPTION_KEY_ID").unwrap_or_else(|| "local".into());
    var("DSML_ENCRYPTION_KEY_FILE")
        .map(|p| Ok(LocalKey::new(&id, key_file(&p)?)))
        .transpose()
}

/// Write a secret to a new file that only its owner can read (on Unix; on Windows the folder's
/// permissions apply). An existing file is never overwritten.
pub fn write_secret(path: &std::path::Path, text: &str) -> Result<()> {
    use std::io::Write;
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    let mut f = o.open(path).map_err(|e| match e.kind() {
        std::io::ErrorKind::AlreadyExists => DsmlError::invalid(format!(
            "{} already exists; refusing to overwrite a key",
            path.display()
        )),
        _ => DsmlError::Io(format!("{}: {e}", path.display())),
    })?;
    Ok(f.write_all(text.as_bytes())?)
}
