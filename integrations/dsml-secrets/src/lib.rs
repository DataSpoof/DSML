//! HashiCorp Vault for DSML: read and write secrets (KV v2), encrypt, decrypt and sign with
//! keys that never leave Vault (Transit), and load DSML model-signing keys from Vault.
//!
//! Cloud KMS (AWS KMS, Azure Key Vault, Google Cloud KMS) is reached the same way: Vault's
//! managed-key and seal integrations front them, so DSML talks to one audited endpoint.
//!
//! Authentication: a token (`VAULT_TOKEN`), AppRole, or Kubernetes service-account login.
//! Secrets are held in memory only, never logged (the `Debug` output hides the token), and
//! TLS is required except for `http://127.0.0.1` / `localhost` development servers.

use dsml_core::{DsmlError, Result};
use dsml_security::envelope::KeyWrapper;
use dsml_security::Signer;
use serde_json::{json, Value};
use std::time::Duration;

fn err(e: impl std::fmt::Display) -> DsmlError {
    DsmlError::Io(format!("vault: {e}"))
}

/// Encrypts model files with a Vault Transit key: every file has its own data key, which only Vault can
/// decrypt. Vault in turn can keep its keys in a cloud KMS or an HSM.
///
/// ```no_run
/// # fn main() -> dsml_core::Result<()> {
/// let keys = dsml_secrets::VaultKey::new(dsml_secrets::Vault::from_env()?, "models");
/// let file = dsml_security::envelope::encrypt(b"model", &keys)?;
/// # Ok(()) }
/// ```
#[derive(Debug)]
pub struct VaultKey {
    vault: Vault,
    key: String,
    id: String,
}

impl VaultKey {
    /// `key` is the name of a key in Vault's Transit engine.
    pub fn new(vault: Vault, key: &str) -> Self {
        VaultKey {
            vault,
            key: key.to_string(),
            id: format!("vault:{key}"),
        }
    }
}

impl KeyWrapper for VaultKey {
    fn key_id(&self) -> &str {
        &self.id
    }
    fn wrap(&self, data_key: &[u8; 32]) -> Result<Vec<u8>> {
        Ok(self.vault.encrypt(&self.key, data_key)?.into_bytes())
    }
    fn unwrap(&self, wrapped: &[u8]) -> Result<[u8; 32]> {
        let text = std::str::from_utf8(wrapped).map_err(err)?;
        self.vault
            .decrypt(&self.key, text)?
            .try_into()
            .map_err(|_| err("this is not a wrapped data key"))
    }
}

/// A Vault client.
pub struct Vault {
    addr: String,
    token: String,
    namespace: Option<String>,
    agent: ureq::Agent,
}

impl std::fmt::Debug for Vault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vault")
            .field("addr", &self.addr)
            .field("token", &"[REDACTED]")
            .finish()
    }
}

fn b64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut o = String::new();
    for c in data.chunks(3) {
        let n = c
            .iter()
            .enumerate()
            .fold(0u32, |a, (i, &x)| a | (x as u32) << (16 - 8 * i));
        for i in 0..4 {
            o.push(if i <= c.len() {
                T[(n >> (18 - 6 * i) & 63) as usize] as char
            } else {
                '='
            });
        }
    }
    o
}

fn unb64(s: &str) -> Result<Vec<u8>> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        } as u32)
    };
    let clean: Vec<u8> = s
        .bytes()
        .filter(|&c| c != b'=' && !c.is_ascii_whitespace())
        .collect();
    let mut out = vec![];
    for c in clean.chunks(4) {
        let mut n = 0u32;
        for (i, &x) in c.iter().enumerate() {
            n |= val(x).ok_or_else(|| err("bad base64"))? << (18 - 6 * i);
        }
        for i in 0..c.len().saturating_sub(1) {
            out.push((n >> (16 - 8 * i)) as u8);
        }
    }
    Ok(out)
}

impl Vault {
    fn check_addr(addr: &str) -> Result<String> {
        let a = addr.trim_end_matches('/').to_string();
        // compare the whole host: http://localhost.example.com is not this machine
        let host = a
            .strip_prefix("http://")
            .and_then(|r| r.split(['/', '?', '#']).next())
            .map(|h| h.rsplit_once(':').map_or(h, |(h, _)| h));
        if a.starts_with("https://") || matches!(host, Some("127.0.0.1" | "localhost")) {
            Ok(a)
        } else {
            Err(DsmlError::security("VAULT_ADDR must use https"))
        }
    }

    fn agent() -> ureq::Agent {
        ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(15))
            .build()
    }

    /// Connect with an existing token.
    pub fn with_token(addr: &str, token: &str) -> Result<Self> {
        Ok(Vault {
            addr: Self::check_addr(addr)?,
            token: token.to_string(),
            namespace: None,
            agent: Self::agent(),
        })
    }

    /// `VAULT_ADDR`, `VAULT_TOKEN` and optional `VAULT_NAMESPACE` from the environment.
    pub fn from_env() -> Result<Self> {
        let addr = std::env::var("VAULT_ADDR").map_err(|_| err("VAULT_ADDR is not set"))?;
        let token = std::env::var("VAULT_TOKEN").map_err(|_| err("VAULT_TOKEN is not set"))?;
        let mut v = Self::with_token(&addr, &token)?;
        v.namespace = std::env::var("VAULT_NAMESPACE").ok();
        Ok(v)
    }

    fn login(addr: &str, path: &str, body: Value) -> Result<Self> {
        let addr = Self::check_addr(addr)?;
        let agent = Self::agent();
        let r: Value = agent
            .post(&format!("{addr}/v1/auth/{path}"))
            .send_json(body)
            .map_err(err)?
            .into_json()
            .map_err(err)?;
        let token = r["auth"]["client_token"]
            .as_str()
            .ok_or_else(|| err("login returned no token"))?
            .to_string();
        Ok(Vault {
            addr,
            token,
            namespace: None,
            agent,
        })
    }

    /// AppRole login (`auth/approle/login`).
    pub fn approle(addr: &str, role_id: &str, secret_id: &str) -> Result<Self> {
        Self::login(
            addr,
            "approle/login",
            json!({"role_id": role_id, "secret_id": secret_id}),
        )
    }

    /// Kubernetes login using the pod's service-account token.
    pub fn kubernetes(addr: &str, role: &str) -> Result<Self> {
        let jwt = std::fs::read_to_string("/var/run/secrets/kubernetes.io/serviceaccount/token")
            .map_err(|e| err(format!("no service-account token: {e}")))?;
        Self::login(
            addr,
            "kubernetes/login",
            json!({"role": role, "jwt": jwt.trim()}),
        )
    }

    fn req(&self, method: &str, path: &str) -> ureq::Request {
        let mut r = self
            .agent
            .request(
                method,
                &format!("{}/v1/{}", self.addr, path.trim_start_matches('/')),
            )
            .set("X-Vault-Token", &self.token);
        if let Some(ns) = &self.namespace {
            r = r.set("X-Vault-Namespace", ns);
        }
        r
    }

    fn call(&self, method: &str, path: &str, body: Option<Value>) -> Result<Value> {
        let r = self.req(method, path);
        let resp = match body {
            Some(b) => r.send_json(b),
            None => r.call(),
        };
        match resp {
            Ok(r) if r.status() == 204 => Ok(Value::Null),
            Ok(r) => r.into_json().map_err(err),
            Err(ureq::Error::Status(code, r)) => {
                let detail: Value = r.into_json().unwrap_or(Value::Null);
                Err(err(format!(
                    "{method} {path}: HTTP {code} {}",
                    detail["errors"]
                )))
            }
            Err(e) => Err(err(e)),
        }
    }

    /// Read a KV v2 secret: `mount`/data/`path`.
    pub fn kv_get(&self, mount: &str, path: &str) -> Result<serde_json::Map<String, Value>> {
        let v = self.call("GET", &format!("{mount}/data/{path}"), None)?;
        v["data"]["data"]
            .as_object()
            .cloned()
            .ok_or_else(|| err(format!("no secret at {mount}/{path}")))
    }

    /// Write a KV v2 secret.
    pub fn kv_put(&self, mount: &str, path: &str, data: Value) -> Result<()> {
        self.call(
            "POST",
            &format!("{mount}/data/{path}"),
            Some(json!({ "data": data })),
        )?;
        Ok(())
    }

    /// Transit encryption; returns Vault's `vault:v1:...` ciphertext.
    pub fn encrypt(&self, key: &str, plaintext: &[u8]) -> Result<String> {
        let v = self.call(
            "POST",
            &format!("transit/encrypt/{key}"),
            Some(json!({"plaintext": b64(plaintext)})),
        )?;
        v["data"]["ciphertext"]
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| err("no ciphertext"))
    }

    pub fn decrypt(&self, key: &str, ciphertext: &str) -> Result<Vec<u8>> {
        let v = self.call(
            "POST",
            &format!("transit/decrypt/{key}"),
            Some(json!({"ciphertext": ciphertext})),
        )?;
        unb64(
            v["data"]["plaintext"]
                .as_str()
                .ok_or_else(|| err("no plaintext"))?,
        )
    }

    /// Transit signature over `data` (the private key never leaves Vault).
    pub fn sign(&self, key: &str, data: &[u8]) -> Result<String> {
        let v = self.call(
            "POST",
            &format!("transit/sign/{key}"),
            Some(json!({"input": b64(data)})),
        )?;
        v["data"]["signature"]
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| err("no signature"))
    }

    pub fn verify(&self, key: &str, data: &[u8], signature: &str) -> Result<bool> {
        let v = self.call(
            "POST",
            &format!("transit/verify/{key}"),
            Some(json!({"input": b64(data), "signature": signature})),
        )?;
        Ok(v["data"]["valid"].as_bool().unwrap_or(false))
    }

    /// Build a DSML model [`Signer`] from a KV secret. The secret holds either
    /// `ed25519_seed` (64 hex chars) or `hmac_key` (at least 32 bytes), plus optional `key_id`.
    pub fn model_signer(&self, mount: &str, path: &str) -> Result<Signer> {
        let s = self.kv_get(mount, path)?;
        let id = s.get("key_id").and_then(Value::as_str).unwrap_or("vault");
        if let Some(seed) = s.get("ed25519_seed").and_then(Value::as_str) {
            return Signer::ed25519(id, &Signer::parse_public_key(seed)?);
        }
        if let Some(k) = s.get("hmac_key").and_then(Value::as_str) {
            return Signer::new(id, k.as_bytes());
        }
        Err(DsmlError::security(format!(
            "{mount}/{path} holds neither ed25519_seed nor hmac_key"
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// A tiny in-process Vault stand-in: KV v2 and Transit (XOR "encryption") over HTTP.
    fn mock_vault() -> String {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = format!("http://{}", l.local_addr().unwrap());
        std::thread::spawn(move || {
            let mut kv = std::collections::BTreeMap::<String, Value>::new();
            for s in l.incoming() {
                let mut s = s.unwrap();
                let mut buf = vec![0u8; 65536];
                let mut n = 0;
                let head_end = loop {
                    n += s.read(&mut buf[n..]).unwrap();
                    if let Some(p) = buf[..n].windows(4).position(|w| w == b"\r\n\r\n") {
                        break p;
                    }
                };
                let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
                let len: usize = head
                    .lines()
                    .find_map(|l| {
                        l.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .map(|v| v.trim().parse().unwrap())
                    })
                    .unwrap_or(0);
                while n < head_end + 4 + len {
                    n += s.read(&mut buf[n..]).unwrap();
                }
                let body: Value = serde_json::from_slice(&buf[head_end + 4..head_end + 4 + len])
                    .unwrap_or(Value::Null);
                let mut parts = head.split_whitespace();
                let (method, path) = (
                    parts.next().unwrap().to_string(),
                    parts.next().unwrap().to_string(),
                );
                let authed = head.contains("X-Vault-Token: root-token")
                    || head.contains("x-vault-token: root-token");
                let (code, out) = if path == "/v1/auth/approle/login" {
                    if body["secret_id"] == "s3cret" {
                        (200, json!({"auth": {"client_token": "root-token"}}))
                    } else {
                        (400, json!({"errors": ["invalid secret id"]}))
                    }
                } else if !authed {
                    (403, json!({"errors": ["permission denied"]}))
                } else if let Some(p) = path.strip_prefix("/v1/secret/data/") {
                    if method == "POST" {
                        kv.insert(p.to_string(), body["data"].clone());
                        (200, json!({"data": {"version": 1}}))
                    } else {
                        match kv.get(p) {
                            Some(d) => (200, json!({"data": {"data": d}})),
                            None => (404, json!({"errors": []})),
                        }
                    }
                } else if path.starts_with("/v1/transit/encrypt/") {
                    let pt = unb64(body["plaintext"].as_str().unwrap()).unwrap();
                    (
                        200,
                        json!({"data": {"ciphertext": format!("vault:v1:{}", b64(&pt.iter().map(|b| b ^ 0x5a).collect::<Vec<_>>()))}}),
                    )
                } else if path.starts_with("/v1/transit/decrypt/") {
                    let ct = unb64(
                        body["ciphertext"]
                            .as_str()
                            .unwrap()
                            .trim_start_matches("vault:v1:"),
                    )
                    .unwrap();
                    (
                        200,
                        json!({"data": {"plaintext": b64(&ct.iter().map(|b| b ^ 0x5a).collect::<Vec<_>>())}}),
                    )
                } else {
                    (404, json!({"errors": ["no handler"]}))
                };
                let text = out.to_string();
                let _ = write!(s, "HTTP/1.1 {code} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}", text.len());
            }
        });
        addr
    }

    #[test]
    fn kv_transit_approle_and_model_signer() {
        let addr = mock_vault();
        assert!(
            Vault::with_token("http://vault.example:8200", "t").is_err(),
            "plain http to a remote host"
        );
        assert!(Vault::approle(&addr, "role", "wrong").is_err());
        let v = Vault::approle(&addr, "role", "s3cret").unwrap();
        assert!(
            !format!("{v:?}").contains("root-token"),
            "token must not appear in Debug output"
        );
        v.kv_put(
            "secret",
            "dsml/signing",
            json!({"ed25519_seed": "07".repeat(32), "key_id": "prod-2026"}),
        )
        .unwrap();
        let signer = v.model_signer("secret", "dsml/signing").unwrap();
        let sig = signer.sign(b"model bytes").unwrap();
        let verifier =
            Signer::ed25519_verifier("prod-2026", &dsml_security::ed25519::public_key(&[7u8; 32]))
                .unwrap();
        verifier.verify(b"model bytes", &sig).unwrap();
        for bad in [
            "http://localhost.example.com",
            "http://127.0.0.1.example.com:8200",
            "http://127.0.0.1@example.com",
        ] {
            assert!(Vault::with_token(bad, "t").is_err(), "{bad}");
        }
        let keys = VaultKey::new(Vault::with_token(&v.addr, &v.token).unwrap(), "dsml");
        let file = dsml_security::envelope::encrypt(b"model", &keys).unwrap();
        assert_eq!(
            dsml_security::envelope::decrypt(&file, &keys).unwrap(),
            b"model"
        );
        let ct = v.encrypt("dsml", b"customer data").unwrap();
        assert!(ct.starts_with("vault:v1:"));
        assert_eq!(v.decrypt("dsml", &ct).unwrap(), b"customer data");
        assert!(v.kv_get("secret", "missing").is_err());
        let anon = Vault::with_token(&addr, "wrong").unwrap();
        assert!(anon
            .kv_get("secret", "dsml/signing")
            .unwrap_err()
            .to_string()
            .contains("403"));
        assert_eq!(unb64(&b64(b"\x00\xffab")).unwrap(), b"\x00\xffab");
    }
}
