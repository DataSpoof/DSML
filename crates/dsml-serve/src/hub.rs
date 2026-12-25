//! A signed model hub: a directory (local, NFS, or synced to/from object storage or a static
//! web host) that publishes DSML models with an Ed25519-signed index.
//!
//! ```text
//! <hub>/index.json          name -> versions [{version, file, sha256, size, model_type, card}]
//! <hub>/index.json.sig      {"alg":"ed25519","key_id":..,"signature":<hex>} over index.json bytes
//! <hub>/models/<name>/<version>/model.dsmf  (+ MODEL_CARD.md when published with a card)
//! ```
//!
//! Consumers pin the hub's **public** key. [`pull`] checks the index signature, then the
//! SHA-256 of the file it copies, so a hub mirrored over any untrusted channel (CDN, bucket,
//! USB stick) cannot serve a tampered or substituted model. Published versions are immutable.
//! The private seed never enters the hub directory; keep it in a secret manager.

use dsml_core::json::Json;
use dsml_core::{DsmlError, Result};
use dsml_security::{ed25519, sha256_hex, to_hex};
use std::path::{Path, PathBuf};

const INDEX: &str = "index.json";
const SIG: &str = "index.json.sig";

/// One published version.
#[derive(Clone, Debug, PartialEq)]
pub struct HubEntry {
    pub name: String,
    pub version: u32,
    pub file: String,
    pub sha256: String,
    pub size: u64,
    pub model_type: String,
    pub card: Option<String>,
    pub published_at: u64,
}

fn valid_name(n: &str) -> Result<()> {
    if n.is_empty()
        || n.len() > 128
        || !n
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
        || n.starts_with('.')
    {
        return Err(DsmlError::invalid(format!(
            "invalid model name '{n}' (letters, digits, - _ .)"
        )));
    }
    Ok(())
}

fn unhex(s: &str) -> Result<Vec<u8>> {
    let s = s.trim();
    if s.len() % 2 != 0 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(DsmlError::security("malformed hex"));
    }
    Ok((0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap_or(0))
        .collect())
}

/// Parse 64 hex characters into a 32-byte key or seed.
pub fn parse_key(hex: &str) -> Result<[u8; 32]> {
    unhex(hex)?
        .try_into()
        .map_err(|_| DsmlError::security("keys are 32 bytes (64 hex characters)"))
}

/// A fresh Ed25519 key pair as `(seed_hex, public_hex)`.
pub fn keygen() -> (String, String) {
    let seed = ed25519::generate_seed();
    (to_hex(&seed), to_hex(&ed25519::public_key(&seed)))
}

fn entries(index: &Json) -> Result<Vec<HubEntry>> {
    let mut out = vec![];
    for (name, versions) in index
        .get("models")
        .and_then(Json::as_object)
        .into_iter()
        .flatten()
    {
        for v in versions.as_array().into_iter().flatten() {
            out.push(HubEntry {
                name: name.clone(),
                version: v.req_f64("version")? as u32,
                file: v.req_str("file")?.to_string(),
                sha256: v.req_str("sha256")?.to_string(),
                size: v.req_f64("size")? as u64,
                model_type: v
                    .get("model_type")
                    .and_then(Json::as_str)
                    .unwrap_or("")
                    .to_string(),
                card: v.get("card").and_then(Json::as_str).map(str::to_string),
                published_at: v.get("published_at").and_then(Json::as_f64).unwrap_or(0.0) as u64,
            });
        }
    }
    Ok(out)
}

/// How often the hub was published to; 0 for hubs made before this was recorded.
fn serial(index: &Json) -> u64 {
    index.get("serial").and_then(Json::as_f64).unwrap_or(0.0) as u64
}

fn index_json(all: &[HubEntry], serial: u64) -> String {
    let mut models = Json::object();
    let mut names: Vec<&str> = all.iter().map(|e| e.name.as_str()).collect();
    names.dedup();
    for name in names {
        let vs: Vec<Json> = all
            .iter()
            .filter(|e| e.name == name)
            .map(|e| {
                let mut j = Json::object()
                    .with("version", e.version as f64)
                    .with("file", e.file.as_str())
                    .with("sha256", e.sha256.as_str())
                    .with("size", e.size as f64)
                    .with("model_type", e.model_type.as_str())
                    .with("published_at", e.published_at as f64);
                if let Some(c) = &e.card {
                    j.insert("card", c.as_str());
                }
                j
            })
            .collect();
        models.insert(name, Json::Array(vs));
    }
    Json::object()
        .with("format", "dsml-hub/1")
        .with("serial", serial)
        .with("models", models)
        .to_string_pretty()
}

/// Read and verify the hub index against `public_key`.
pub fn verified_index(hub: &Path, public_key: &[u8; 32]) -> Result<Vec<HubEntry>> {
    entries(&verified_json(hub, public_key)?)
}

fn verified_json(hub: &Path, public_key: &[u8; 32]) -> Result<Json> {
    let bytes = std::fs::read(hub.join(INDEX))
        .map_err(|e| DsmlError::Io(format!("{}: {e}", hub.join(INDEX).display())))?;
    let sig = Json::parse(
        &std::fs::read_to_string(hub.join(SIG))
            .map_err(|_| DsmlError::security("the hub index is not signed"))?,
    )?;
    if sig.req_str("alg")? != "ed25519" {
        return Err(DsmlError::security("unsupported hub signature algorithm"));
    }
    let s: [u8; 64] = unhex(sig.req_str("signature")?)?
        .try_into()
        .map_err(|_| DsmlError::security("bad signature length"))?;
    ed25519::verify(public_key, &bytes, &s).map_err(|_| {
        DsmlError::security("hub index signature does not verify with the pinned public key")
    })?;
    Json::parse(std::str::from_utf8(&bytes).map_err(|_| DsmlError::security("index is not UTF-8"))?)
}

/// Publish `artifact` (and an optional model card) as the next version of `name`, then
/// re-sign the index with `seed`. Existing entries are re-verified before signing, so a
/// tampered hub cannot be laundered by a new signature.
pub fn publish(
    hub: &Path,
    name: &str,
    artifact: &Path,
    card: Option<&Path>,
    seed: &[u8; 32],
    key_id: &str,
) -> Result<HubEntry> {
    valid_name(name)?;
    std::fs::create_dir_all(hub)?;
    let public = ed25519::public_key(seed);
    let (mut all, before) = if hub.join(INDEX).exists() {
        let j = verified_json(hub, &public)?;
        (entries(&j)?, serial(&j))
    } else {
        (vec![], 0)
    };
    for e in &all {
        let data = std::fs::read(hub.join(&e.file))?;
        if sha256_hex(&data) != e.sha256 {
            return Err(DsmlError::security(format!(
                "{} v{} on the hub no longer matches its pinned hash",
                e.name, e.version
            )));
        }
    }
    let data = std::fs::read(artifact)?;
    // must be a loadable DSML model (verifies the container format; signatures are separate)
    let backend = dsml::backend::RustBackend::load(artifact, None).map_err(|_| {
        DsmlError::invalid(format!(
            "{} is not a DSML model artifact",
            artifact.display()
        ))
    })?;
    let version = all
        .iter()
        .filter(|e| e.name == name)
        .map(|e| e.version)
        .max()
        .unwrap_or(0)
        + 1;
    let rel = format!("models/{name}/{version}");
    std::fs::create_dir_all(hub.join(&rel))?;
    let file = format!("{rel}/model.dsmf");
    std::fs::write(hub.join(&file), &data)?;
    let card_rel = match card {
        Some(c) => {
            let p = format!("{rel}/MODEL_CARD.md");
            std::fs::copy(c, hub.join(&p))?;
            Some(p)
        }
        None => None,
    };
    let entry = HubEntry {
        name: name.to_string(),
        version,
        file,
        sha256: sha256_hex(&data),
        size: data.len() as u64,
        model_type: backend.model_name.clone(),
        card: card_rel,
        published_at: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
    };
    all.push(entry.clone());
    all.sort_by(|a, b| (a.name.as_str(), a.version).cmp(&(b.name.as_str(), b.version)));
    let text = index_json(&all, before + 1);
    let sig = ed25519::sign(seed, text.as_bytes());
    let sig_json = Json::object()
        .with("alg", "ed25519")
        .with("key_id", key_id)
        .with("public_key", to_hex(&public))
        .with("signature", to_hex(&sig));
    // write both atomically (tmp + rename), signature last
    let tmp = hub.join("index.json.tmp");
    std::fs::write(&tmp, &text)?;
    std::fs::rename(&tmp, hub.join(INDEX))?;
    let tmp = hub.join("index.json.sig.tmp");
    std::fs::write(&tmp, sig_json.to_string_pretty())?;
    std::fs::rename(&tmp, hub.join(SIG))?;
    Ok(entry)
}

/// Verify the whole hub: the index signature and the hash of every published file.
pub fn verify(hub: &Path, public_key: &[u8; 32]) -> Result<Vec<HubEntry>> {
    let all = verified_index(hub, public_key)?;
    for e in &all {
        let data = std::fs::read(hub.join(&e.file))
            .map_err(|err| DsmlError::Io(format!("{}: {err}", e.file)))?;
        if sha256_hex(&data) != e.sha256 || data.len() as u64 != e.size {
            return Err(DsmlError::security(format!(
                "{} v{} does not match the signed index",
                e.name, e.version
            )));
        }
    }
    Ok(all)
}

/// Like [`pull`], and refuses a hub that is older than the one seen last time. A signature alone
/// cannot tell: an old copy of the hub, with a model that was replaced for a good reason, is still
/// validly signed. `state` is a file on the consumer's side that remembers the newest hub; keep it out of
/// reach of whoever delivers the hub.
pub fn pull_newest(
    hub: &Path,
    name: &str,
    version: Option<u32>,
    public_key: &[u8; 32],
    dest: &Path,
    state: &Path,
) -> Result<HubEntry> {
    let key = to_hex(public_key);
    let mut seen = match std::fs::read_to_string(state) {
        Ok(t) => Json::parse(&t)?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Json::object(),
        Err(e) => return Err(e.into()),
    };
    let last = match seen.get(&key) {
        None => 0,
        Some(v) => v
            .as_f64()
            .ok_or_else(|| DsmlError::security("the hub state file is damaged"))?
            as u64,
    };
    let now = serial(&verified_json(hub, public_key)?);
    if now < last {
        return Err(DsmlError::security(format!(
            "this hub is out of date: it is copy {now}, but copy {last} was seen before (rollback)"
        )));
    }
    let e = pull(hub, name, version, public_key, dest)?;
    seen.insert(key, now);
    let tmp = state.with_extension("tmp");
    std::fs::write(&tmp, seen.to_string_pretty())?;
    std::fs::rename(&tmp, state)?;
    Ok(e)
}

/// Copy `name` (latest version, or `version`) from the hub to `dest` after verifying the
/// index signature and the file hash. Returns the entry pulled.
pub fn pull(
    hub: &Path,
    name: &str,
    version: Option<u32>,
    public_key: &[u8; 32],
    dest: &Path,
) -> Result<HubEntry> {
    valid_name(name)?;
    let all = verified_index(hub, public_key)?;
    let e = all
        .into_iter()
        .filter(|e| e.name == name && (version.is_none() || version == Some(e.version)))
        .max_by_key(|e| e.version)
        .ok_or_else(|| {
            DsmlError::invalid(format!(
                "the hub has no {name}{}",
                version.map(|v| format!(" v{v}")).unwrap_or_default()
            ))
        })?;
    if e.file.contains("..") || Path::new(&e.file).is_absolute() {
        return Err(DsmlError::security("hub entry escapes the hub directory"));
    }
    let data = std::fs::read(hub.join(&e.file))?;
    if sha256_hex(&data) != e.sha256 {
        return Err(DsmlError::security(format!(
            "{name} v{} does not match the signed index; refusing to install it",
            e.version
        )));
    }
    let tmp: PathBuf = dest.with_extension("dsmf.partial");
    std::fs::write(&tmp, &data)?;
    std::fs::rename(&tmp, dest)?;
    Ok(e)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml::backend::{MLBackend, RustBackend};
    use dsml_core::{Matrix, Params};

    #[test]
    fn publish_verify_pull_and_detect_tampering() {
        let dir = std::env::temp_dir().join(format!("dsml-hub-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let x = Matrix::from_fn(30, 2, |i, j| (i * (j + 1)) as f64);
        let y: Vec<f64> = (0..30).map(|i| i as f64).collect();
        let mut b = RustBackend::new("LinearRegression", &Params::new()).unwrap();
        b.fit(&x, &y).unwrap();
        b.save(&dir.join("m.dsmf"), None).unwrap();
        std::fs::write(dir.join("card.md"), "# card").unwrap();
        let (seed_hex, pub_hex) = keygen();
        let (seed, public) = (parse_key(&seed_hex).unwrap(), parse_key(&pub_hex).unwrap());
        let hub = dir.join("hub");
        assert_eq!(
            publish(
                &hub,
                "price",
                &dir.join("m.dsmf"),
                Some(&dir.join("card.md")),
                &seed,
                "k1"
            )
            .unwrap()
            .version,
            1
        );
        assert_eq!(
            publish(&hub, "price", &dir.join("m.dsmf"), None, &seed, "k1")
                .unwrap()
                .version,
            2
        );
        assert!(publish(&hub, "../evil", &dir.join("m.dsmf"), None, &seed, "k1").is_err());
        assert!(publish(&hub, "notamodel", &dir.join("card.md"), None, &seed, "k1").is_err());
        assert_eq!(verify(&hub, &public).unwrap().len(), 2);
        let got = pull(&hub, "price", None, &public, &dir.join("pulled.dsmf")).unwrap();
        assert_eq!(got.version, 2);
        RustBackend::load(&dir.join("pulled.dsmf"), None).unwrap();
        assert_eq!(
            pull(&hub, "price", Some(1), &public, &dir.join("v1.dsmf"))
                .unwrap()
                .card
                .as_deref(),
            Some("models/price/1/MODEL_CARD.md")
        );
        // an old copy of the hub is still signed, but refused by a consumer that saw a newer one
        let state = dir.join("state.json");
        let newest = |to: &str| pull_newest(&hub, "price", None, &public, &dir.join(to), &state);
        let old = [INDEX, SIG].map(|f| (hub.join(f), std::fs::read(hub.join(f)).unwrap()));
        newest("n.dsmf").unwrap();
        publish(&hub, "price", &dir.join("m.dsmf"), None, &seed, "k1").unwrap();
        assert_eq!(newest("n.dsmf").unwrap().version, 3);
        old.iter().for_each(|(p, b)| std::fs::write(p, b).unwrap());
        assert_eq!(verified_index(&hub, &public).unwrap().len(), 2);
        assert!(newest("n.dsmf")
            .unwrap_err()
            .to_string()
            .contains("rollback"));
        // wrong key
        let (_, other) = keygen();
        assert!(pull(
            &hub,
            "price",
            None,
            &parse_key(&other).unwrap(),
            &dir.join("x.dsmf")
        )
        .is_err());
        // a swapped model file is caught
        std::fs::write(hub.join("models/price/2/model.dsmf"), b"tampered").unwrap();
        assert!(verify(&hub, &public).is_err());
        assert!(pull(&hub, "price", Some(2), &public, &dir.join("x.dsmf")).is_err());
        // and so is an edited index
        std::fs::write(
            hub.join("models/price/2/model.dsmf"),
            std::fs::read(dir.join("m.dsmf")).unwrap(),
        )
        .unwrap();
        let idx = std::fs::read_to_string(hub.join(INDEX))
            .unwrap()
            .replace("\"version\": 1", "\"version\": 7");
        std::fs::write(hub.join(INDEX), idx).unwrap();
        assert!(verified_index(&hub, &public).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
