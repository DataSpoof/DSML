//! OpenID Connect single sign-on for DSML services.
//!
//! [`OidcValidator`] verifies bearer JWTs issued by any OIDC identity provider (Okta,
//! Microsoft Entra ID, Google, Auth0, Keycloak, Ping, AWS Cognito, ...). It checks the
//! signature against the provider's JWKS, the issuer, the audience, expiry and not-before.
//! Only asymmetric algorithms are accepted (RS*, PS*, ES*, EdDSA): `none` and HMAC are
//! refused, so a token cannot be forged with the public key. [`RolePolicy`] maps groups/roles
//! claims to DSML permissions, and [`authorizer`] plugs both into `dsml-serve`.
//!
//! **SAML.** Enterprise IdPs that speak SAML also expose OIDC (Entra ID, Okta, Ping, ADFS
//! 2016+, Keycloak). Configure an OIDC application in the IdP, or put a SAML-to-OIDC bridge
//! such as Keycloak or Dex in front; DSML does not parse SAML XML itself (XML signature
//! handling is a common source of authentication bypasses).

use dsml_core::{DsmlError, Result};
use jsonwebtoken::jwk::{AlgorithmParameters, JwkSet};
use jsonwebtoken::{decode, decode_header, Algorithm, DecodingKey, Validation};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

/// Claims DSML uses from a validated token.
#[derive(Clone, Debug, PartialEq)]
pub struct Identity {
    pub subject: String,
    pub email: Option<String>,
    pub name: Option<String>,
    /// Union of the `groups`, `roles` and `realm_access.roles` claims (whichever exist).
    pub groups: Vec<String>,
    pub expires_at: u64,
}

#[derive(Deserialize)]
struct RawClaims {
    sub: String,
    exp: u64,
    #[serde(default)]
    email: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    groups: Vec<String>,
    #[serde(default)]
    roles: Vec<String>,
    #[serde(default)]
    realm_access: Option<RealmAccess>,
}

#[derive(Deserialize)]
struct RealmAccess {
    #[serde(default)]
    roles: Vec<String>,
}

#[derive(Deserialize)]
struct Discovery {
    issuer: String,
    jwks_uri: String,
}

fn auth_err(m: impl std::fmt::Display) -> DsmlError {
    DsmlError::security(format!("token rejected: {m}"))
}

/// Validates OIDC access/ID tokens.
pub struct OidcValidator {
    issuer: String,
    audience: String,
    jwks_uri: Option<String>,
    keys: RwLock<(JwkSet, Instant)>,
    /// Allowed clock skew in seconds.
    pub leeway: u64,
    /// Re-fetch the JWKS after this long (handles key rotation).
    pub refresh: Duration,
}

impl OidcValidator {
    /// Discover the provider from `issuer` (`{issuer}/.well-known/openid-configuration`).
    /// The issuer must use HTTPS (except `http://localhost` for testing).
    pub fn discover(issuer: &str, audience: &str) -> Result<Self> {
        let issuer = issuer.trim_end_matches('/');
        if !(issuer.starts_with("https://")
            || issuer.starts_with("http://localhost")
            || issuer.starts_with("http://127.0.0.1"))
        {
            return Err(DsmlError::security("the OIDC issuer must use https"));
        }
        let d: Discovery = ureq::get(&format!("{issuer}/.well-known/openid-configuration"))
            .timeout(Duration::from_secs(10))
            .call()
            .map_err(|e| DsmlError::Io(format!("OIDC discovery failed: {e}")))?
            .into_json()
            .map_err(|e| DsmlError::Io(format!("bad discovery document: {e}")))?;
        if d.issuer.trim_end_matches('/') != issuer {
            return Err(DsmlError::security(
                "discovery document issuer does not match",
            ));
        }
        let keys = fetch_jwks(&d.jwks_uri)?;
        Ok(OidcValidator {
            issuer: d.issuer,
            audience: audience.to_string(),
            jwks_uri: Some(d.jwks_uri),
            keys: RwLock::new((keys, Instant::now())),
            leeway: 60,
            refresh: Duration::from_secs(3600),
        })
    }

    /// Use a fixed JWKS document (air-gapped deployments, tests).
    pub fn from_jwks(issuer: &str, audience: &str, jwks_json: &str) -> Result<Self> {
        let keys: JwkSet = serde_json::from_str(jwks_json)
            .map_err(|e| DsmlError::invalid(format!("bad JWKS: {e}")))?;
        Ok(OidcValidator {
            issuer: issuer.to_string(),
            audience: audience.to_string(),
            jwks_uri: None,
            keys: RwLock::new((keys, Instant::now())),
            leeway: 60,
            refresh: Duration::from_secs(3600),
        })
    }

    fn key_for(&self, kid: Option<&str>) -> Result<(DecodingKey, Algorithm)> {
        let find = |set: &JwkSet| -> Option<jsonwebtoken::jwk::Jwk> {
            match kid {
                Some(k) => set.find(k).cloned(),
                None if set.keys.len() == 1 => set.keys.first().cloned(),
                None => None,
            }
        };
        let stale = self
            .keys
            .read()
            .map(|g| g.1.elapsed() > self.refresh)
            .unwrap_or(true);
        let mut jwk = self.keys.read().ok().and_then(|g| find(&g.0));
        // unknown kid or stale keys: refresh once (key rotation)
        if jwk.is_none() || stale {
            if let Some(uri) = &self.jwks_uri {
                let fresh = fetch_jwks(uri)?;
                jwk = find(&fresh);
                if let Ok(mut g) = self.keys.write() {
                    *g = (fresh, Instant::now());
                }
            }
        }
        let jwk = jwk.ok_or_else(|| auth_err("unknown signing key"))?;
        let alg = match &jwk.algorithm {
            AlgorithmParameters::RSA(_) => jwk
                .common
                .key_algorithm
                .and_then(|a| a.to_string().parse::<Algorithm>().ok())
                .unwrap_or(Algorithm::RS256),
            AlgorithmParameters::EllipticCurve(ec) => match ec.curve {
                jsonwebtoken::jwk::EllipticCurve::P384 => Algorithm::ES384,
                _ => Algorithm::ES256,
            },
            AlgorithmParameters::OctetKeyPair(_) => Algorithm::EdDSA,
            AlgorithmParameters::OctetKey(_) => {
                return Err(auth_err("symmetric keys are not accepted"))
            }
        };
        Ok((DecodingKey::from_jwk(&jwk).map_err(auth_err)?, alg))
    }

    /// Validate a raw JWT (without the `Bearer ` prefix).
    pub fn validate(&self, token: &str) -> Result<Identity> {
        let header = decode_header(token).map_err(auth_err)?;
        let (key, alg) = self.key_for(header.kid.as_deref())?;
        if header.alg != alg {
            return Err(auth_err(format!(
                "algorithm {:?} does not match the key",
                header.alg
            )));
        }
        let mut v = Validation::new(alg);
        v.set_issuer(&[&self.issuer]);
        v.set_audience(&[&self.audience]);
        v.leeway = self.leeway;
        v.validate_nbf = true;
        v.set_required_spec_claims(&["exp", "iss", "aud", "sub"]);
        let data = decode::<RawClaims>(token, &key, &v).map_err(auth_err)?;
        let c = data.claims;
        let mut groups = c.groups;
        groups.extend(c.roles);
        groups.extend(c.realm_access.map(|r| r.roles).unwrap_or_default());
        groups.sort();
        groups.dedup();
        Ok(Identity {
            subject: c.sub,
            email: c.email,
            name: c.name,
            groups,
            expires_at: c.exp,
        })
    }

    /// Validate an `Authorization` header value (`Bearer <jwt>`).
    pub fn validate_header(&self, header: Option<&str>) -> Result<Identity> {
        let h = header.ok_or_else(|| auth_err("missing Authorization header"))?;
        let t = h
            .strip_prefix("Bearer ")
            .ok_or_else(|| auth_err("expected a Bearer token"))?;
        self.validate(t.trim())
    }
}

fn fetch_jwks(uri: &str) -> Result<JwkSet> {
    if !(uri.starts_with("https://")
        || uri.starts_with("http://localhost")
        || uri.starts_with("http://127.0.0.1"))
    {
        return Err(DsmlError::security("the JWKS URI must use https"));
    }
    ureq::get(uri)
        .timeout(Duration::from_secs(10))
        .call()
        .map_err(|e| DsmlError::Io(format!("JWKS fetch failed: {e}")))?
        .into_json()
        .map_err(|e| DsmlError::Io(format!("bad JWKS: {e}")))
}

/// Which groups may do what. A path prefix maps to the groups allowed to call it.
#[derive(Clone, Debug, Default)]
pub struct RolePolicy {
    rules: BTreeMap<String, Vec<String>>,
}

impl RolePolicy {
    pub fn new() -> Self {
        Self::default()
    }
    /// Allow members of any of `groups` to call paths starting with `prefix`.
    pub fn allow(mut self, prefix: &str, groups: &[&str]) -> Self {
        self.rules
            .entry(prefix.to_string())
            .or_default()
            .extend(groups.iter().map(|g| g.to_string()));
        self
    }
    /// Longest matching prefix decides; no matching rule means deny.
    pub fn permits(&self, id: &Identity, path: &str) -> bool {
        self.rules
            .iter()
            .filter(|(p, _)| path.starts_with(p.as_str()))
            .max_by_key(|(p, _)| p.len())
            .is_some_and(|(_, gs)| gs.iter().any(|g| g == "*" || id.groups.contains(g)))
    }
}

/// A `dsml-serve` authorizer that validates OIDC tokens and applies `policy`.
pub fn authorizer(validator: Arc<OidcValidator>, policy: RolePolicy) -> dsml_serve::Authorizer {
    Arc::new(
        move |header, path| match validator.validate_header(header) {
            Ok(id) => policy.permits(&id, path),
            Err(_) => false,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use jsonwebtoken::{encode, EncodingKey, Header};

    fn b64url(b: &[u8]) -> String {
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let mut o = String::new();
        for c in b.chunks(3) {
            let n = c
                .iter()
                .enumerate()
                .fold(0u32, |a, (i, &x)| a | (x as u32) << (16 - 8 * i));
            for i in 0..=c.len() {
                o.push(T[(n >> (18 - 6 * i) & 63) as usize] as char);
            }
        }
        o
    }

    /// Ed25519 key pair as (PKCS#8 DER private key, JWKS JSON).
    fn keypair(seed: [u8; 32], kid: &str) -> (Vec<u8>, String) {
        let mut der = vec![
            0x30, 0x2e, 0x02, 0x01, 0x00, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x04, 0x22,
            0x04, 0x20,
        ];
        der.extend_from_slice(&seed);
        let pk = dsml_security::ed25519::public_key(&seed);
        let jwks = format!(
            r#"{{"keys":[{{"kty":"OKP","crv":"Ed25519","kid":"{kid}","use":"sig","alg":"EdDSA","x":"{}"}}]}}"#,
            b64url(&pk)
        );
        (der, jwks)
    }

    fn token(der: &[u8], kid: &str, claims: serde_json::Value) -> String {
        let mut h = Header::new(Algorithm::EdDSA);
        h.kid = Some(kid.into());
        encode(&h, &claims, &EncodingKey::from_ed_der(der)).unwrap()
    }

    fn now() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
    }

    #[test]
    fn validates_tokens_and_enforces_issuer_audience_expiry_key_and_roles() {
        let (der, jwks) = keypair([5; 32], "k1");
        let v = OidcValidator::from_jwks("https://idp.example", "dsml-api", &jwks).unwrap();
        let good = serde_json::json!({"sub": "u1", "iss": "https://idp.example", "aud": "dsml-api", "exp": now() + 600,
            "email": "u1@example.com", "groups": ["ml-engineers"], "realm_access": {"roles": ["predictor"]}});
        let id = v.validate(&token(&der, "k1", good.clone())).unwrap();
        assert_eq!(id.subject, "u1");
        assert_eq!(id.groups, vec!["ml-engineers", "predictor"]);
        let mut bad = good.clone();
        bad["aud"] = "other".into();
        assert!(
            v.validate(&token(&der, "k1", bad)).is_err(),
            "wrong audience"
        );
        let mut bad = good.clone();
        bad["iss"] = "https://evil.example".into();
        assert!(v.validate(&token(&der, "k1", bad)).is_err(), "wrong issuer");
        let mut bad = good.clone();
        bad["exp"] = (now() - 3600).into();
        assert!(v.validate(&token(&der, "k1", bad)).is_err(), "expired");
        let (other_der, _) = keypair([6; 32], "k1");
        assert!(
            v.validate(&token(&other_der, "k1", good.clone())).is_err(),
            "signed by another key"
        );
        assert!(
            v.validate(&token(&der, "k2", good.clone())).is_err(),
            "unknown kid"
        );
        // alg=none and HMAC-with-public-key forgeries
        let none = format!(
            "{}.{}.",
            b64url(br#"{"alg":"none","kid":"k1"}"#),
            b64url(good.to_string().as_bytes())
        );
        assert!(v.validate(&none).is_err());
        let hs = encode(
            &Header {
                kid: Some("k1".into()),
                ..Header::new(Algorithm::HS256)
            },
            &good,
            &EncodingKey::from_secret(jwks.as_bytes()),
        )
        .unwrap();
        assert!(v.validate(&hs).is_err());

        let policy = RolePolicy::new()
            .allow("/v1/models/", &["predictor"])
            .allow("/v1/admin/", &["ml-admins"])
            .allow("/metrics", &["*"]);
        assert!(policy.permits(&id, "/v1/models/price/predict"));
        assert!(!policy.permits(&id, "/v1/admin/shutdown"));
        assert!(policy.permits(&id, "/metrics"));
        assert!(!policy.permits(&id, "/other"));
        let auth = authorizer(Arc::new(v), policy);
        let header = format!("Bearer {}", token(&der, "k1", good));
        assert!(auth(Some(&header), "/v1/models/price/predict"));
        assert!(!auth(Some(&header), "/v1/admin/shutdown"));
        assert!(!auth(None, "/v1/models/price/predict"));
    }
}
