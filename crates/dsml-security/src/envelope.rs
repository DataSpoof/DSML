//! Encryption of model files and other data at rest (envelope encryption).
//!
//! Every file gets a fresh random data key. The data key is *wrapped* (encrypted) by a
//! [`KeyWrapper`]: [`LocalKey`] holds the wrapping key in memory; the `dsml-secrets` integration
//! wraps with HashiCorp Vault, so that the wrapping key never leaves the vault, the cloud
//! key service or the hardware module behind it.
//!
//! The data is split into 64 KiB chunks sealed with ChaCha20-Poly1305. The chunk number and a
//! last-chunk marker are part of each nonce, and the header is authenticated with every chunk, so
//! chunks cannot be reordered, dropped, cut off or moved to another file.
//!
//! Encryption hides a file and detects changes, but anyone who can use the wrapping key can create
//! valid files. Sign models as well ([`crate::Signer`]) if you need to know who made them.

use crate::aead;
use crate::rng::SecureRng;
use dsml_core::{DsmlError, Result};

const MAGIC: &[u8; 8] = b"DSMLENC1";
const CHUNK: usize = 64 * 1024;
const TAG: usize = 16;
/// Largest accepted wrapped key or key id.
const MAX_FIELD: usize = 4096;

/// Encrypts data keys. Implement this for a key service (KMS) or hardware module (HSM).
pub trait KeyWrapper {
    /// Names the wrapping key; stored in clear in every file.
    fn key_id(&self) -> &str;
    fn wrap(&self, data_key: &[u8; 32]) -> Result<Vec<u8>>;
    fn unwrap(&self, wrapped: &[u8]) -> Result<[u8; 32]>;
}

/// A wrapping key held in memory.
pub struct LocalKey {
    id: String,
    key: [u8; 32],
}

impl std::fmt::Debug for LocalKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LocalKey({}, [REDACTED])", self.id)
    }
}

impl LocalKey {
    /// `key` must be 32 random bytes, not a password (derive one with
    /// [`crate::crypto::pbkdf2_sha256`]).
    pub fn new(id: &str, key: [u8; 32]) -> Self {
        LocalKey {
            id: id.to_string(),
            key,
        }
    }
    fn aad(&self) -> Vec<u8> {
        [b"dsml-key-wrap/1\0", self.id.as_bytes()].concat()
    }
    /// One wrapping key wraps many data keys, too many for random 96-bit nonces to be comfortable,
    /// so every wrap uses its own key derived from a 256-bit salt.
    fn wrap_key(&self, salt: &[u8]) -> [u8; 32] {
        crate::crypto::hmac_sha256(&self.key, &[b"dsml-key-wrap/1\0", salt].concat())
    }
}

impl KeyWrapper for LocalKey {
    fn key_id(&self) -> &str {
        &self.id
    }
    fn wrap(&self, data_key: &[u8; 32]) -> Result<Vec<u8>> {
        let salt: [u8; 32] = SecureRng::new().bytes();
        let mut out = salt.to_vec();
        out.extend(aead::seal(
            &self.wrap_key(&salt),
            &[0; 12],
            &self.aad(),
            data_key,
        ));
        Ok(out)
    }
    fn unwrap(&self, wrapped: &[u8]) -> Result<[u8; 32]> {
        if wrapped.len() != 32 + 32 + TAG {
            return Err(DsmlError::security("the wrapped key has the wrong length"));
        }
        let (salt, sealed) = wrapped.split_at(32);
        aead::open(&self.wrap_key(salt), &[0; 12], &self.aad(), sealed)
            .ok()
            .and_then(|k| k.try_into().ok())
            .ok_or_else(|| {
                DsmlError::security(format!(
                    "`{}` cannot unwrap this file's key: wrong key or damaged file",
                    self.id
                ))
            })
    }
}

fn nonce(index: usize, last: bool) -> [u8; 12] {
    let mut n = [0u8; 12];
    n[..8].copy_from_slice(&(index as u64).to_le_bytes());
    n[11] = u8::from(last);
    n
}

/// Whether `data` starts like an encrypted file.
pub fn is_encrypted(data: &[u8]) -> bool {
    data.starts_with(MAGIC)
}

/// Encrypt `plain` with a fresh data key wrapped by `keys`.
pub fn encrypt(plain: &[u8], keys: &dyn KeyWrapper) -> Result<Vec<u8>> {
    let data_key: [u8; 32] = SecureRng::new().bytes();
    let wrapped = keys.wrap(&data_key)?;
    let mut out = MAGIC.to_vec();
    for field in [keys.key_id().as_bytes(), &wrapped] {
        if field.len() > MAX_FIELD {
            return Err(DsmlError::invalid("the key id or wrapped key is too long"));
        }
        out.extend((field.len() as u32).to_le_bytes());
        out.extend(field);
    }
    let header = out.clone();
    let n = plain.len().div_ceil(CHUNK).max(1);
    for i in 0..n {
        let chunk = &plain[i * CHUNK..plain.len().min((i + 1) * CHUNK)];
        out.extend(aead::seal(&data_key, &nonce(i, i + 1 == n), &header, chunk));
    }
    Ok(out)
}

/// Header fields: key id, wrapped data key, and where the encrypted data starts.
fn header(data: &[u8]) -> Result<(&str, &[u8], usize)> {
    let bad = || DsmlError::security("not a DSML encrypted file, or its header is damaged");
    if !is_encrypted(data) {
        return Err(bad());
    }
    let field = |at: usize| -> Result<(&[u8], usize)> {
        let len = data.get(at..at + 4).ok_or_else(bad)?;
        let len = u32::from_le_bytes(len.try_into().map_err(|_| bad())?) as usize;
        if len > MAX_FIELD {
            return Err(bad());
        }
        let end = at + 4 + len;
        Ok((data.get(at + 4..end).ok_or_else(bad)?, end))
    };
    let (id, at) = field(MAGIC.len())?;
    let (wrapped, at) = field(at)?;
    Ok((std::str::from_utf8(id).map_err(|_| bad())?, wrapped, at))
}

/// The id of the wrapping key a file needs. It is not authenticated until the file is decrypted.
pub fn key_id(data: &[u8]) -> Result<String> {
    header(data).map(|h| h.0.to_string())
}

/// Decrypt a file made by [`encrypt`]. Nothing is returned unless every chunk is authentic.
pub fn decrypt(data: &[u8], keys: &dyn KeyWrapper) -> Result<Vec<u8>> {
    let (id, wrapped, at) = header(data)?;
    if id != keys.key_id() {
        return Err(DsmlError::security(format!(
            "this file needs key `{id}`, not `{}`",
            keys.key_id()
        )));
    }
    let data_key = keys.unwrap(wrapped)?;
    let (head, body) = data.split_at(at);
    let n = body.len().div_ceil(CHUNK + TAG);
    let mut out = Vec::with_capacity(body.len());
    for (i, c) in body.chunks(CHUNK + TAG).enumerate() {
        out.extend(
            aead::open(&data_key, &nonce(i, i + 1 == n), head, c)
                .map_err(|_| DsmlError::security("the encrypted file was changed or cut off"))?,
        );
    }
    if n == 0 {
        return Err(DsmlError::security("the encrypted file was cut off"));
    }
    Ok(out)
}

/// Move a file to another wrapping key (key rotation). The data key is replaced as well.
pub fn rewrap(data: &[u8], old: &dyn KeyWrapper, new: &dyn KeyWrapper) -> Result<Vec<u8>> {
    encrypt(&decrypt(data, old)?, new)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round_trip_and_tampering() {
        let k = LocalKey::new("prod-1", [3; 32]);
        for len in [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 3 * CHUNK] {
            let plain: Vec<u8> = (0..len).map(|i| (i * 7) as u8).collect();
            let e = encrypt(&plain, &k).unwrap();
            assert_eq!(decrypt(&e, &k).unwrap(), plain);
            assert_eq!(key_id(&e).unwrap(), "prod-1");
            assert_ne!(e, encrypt(&plain, &k).unwrap(), "a fresh key every time");
            for at in (0..e.len()).step_by(e.len() / 23 + 1).chain([e.len() - 1]) {
                let mut bad = e.clone();
                bad[at] ^= 1;
                assert!(decrypt(&bad, &k).is_err(), "byte {at} of {len}");
            }
            assert!(decrypt(&e[..e.len() - 1], &k).is_err());
        }
        // whole chunks removed or swapped
        let e = encrypt(&vec![5; 3 * CHUNK], &k).unwrap();
        let start = e.len() - 3 * (CHUNK + TAG);
        assert!(decrypt(&e[..e.len() - CHUNK - TAG], &k).is_err());
        let mut swapped = e.clone();
        let (a, b) = swapped[start..].split_at_mut(CHUNK + TAG);
        a.swap_with_slice(&mut b[..CHUNK + TAG]);
        assert!(decrypt(&swapped, &k).is_err());
        // keys
        assert!(decrypt(&e, &LocalKey::new("prod-1", [4; 32])).is_err());
        assert!(decrypt(&e, &LocalKey::new("prod-2", [3; 32])).is_err());
        let new = LocalKey::new("prod-2", [8; 32]);
        let r = rewrap(&e, &k, &new).unwrap();
        assert_eq!(decrypt(&r, &new).unwrap(), vec![5; 3 * CHUNK]);
        assert!(decrypt(b"DSMLENC1", &k).is_err() && decrypt(b"", &k).is_err());
        assert!(decrypt(b"DSMLENC1\xff\xff\xff\xff", &k).is_err());
        assert!(!format!("{k:?}").contains('3'));
    }
}
