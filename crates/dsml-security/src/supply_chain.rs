//! Supply-chain security: hash-pinned file manifests (for plugins, datasets and
//! model files), a plugin allow-list and SBOM generation from `Cargo.lock`.

use crate::crypto::sha256_hex;
use dsml_core::{DsmlError, Json, Result};
use std::collections::BTreeMap;
use std::path::Path;

/// A manifest of expected SHA-256 hashes, keyed by logical name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HashManifest {
    pub entries: BTreeMap<String, String>,
}

impl HashManifest {
    pub fn pin(&mut self, name: &str, bytes: &[u8]) {
        self.entries.insert(name.to_string(), sha256_hex(bytes));
    }
    pub fn pin_file(&mut self, name: &str, path: &Path) -> Result<()> {
        let bytes = std::fs::read(path)?;
        self.pin(name, &bytes);
        Ok(())
    }
    /// Verify bytes against the pinned hash (fails closed for unknown names).
    pub fn verify(&self, name: &str, bytes: &[u8]) -> Result<()> {
        let expected = self
            .entries
            .get(name)
            .ok_or_else(|| DsmlError::security(format!("`{name}` is not in the hash manifest")))?;
        let got = sha256_hex(bytes);
        if &got == expected {
            Ok(())
        } else {
            Err(DsmlError::security(format!(
                "hash mismatch for `{name}`: expected {expected}, got {got}"
            )))
        }
    }
    pub fn to_json(&self) -> Json {
        let mut o = Json::object();
        for (k, v) in &self.entries {
            o.insert(k.clone(), v.as_str());
        }
        o
    }
    pub fn from_json(j: &Json) -> Result<Self> {
        let o = j
            .as_object()
            .ok_or_else(|| DsmlError::serialization("manifest must be a JSON object"))?;
        let mut m = HashManifest::default();
        for (k, v) in o {
            let h = v
                .as_str()
                .ok_or_else(|| DsmlError::serialization("manifest values must be hex strings"))?;
            if h.len() != 64 || !h.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(DsmlError::serialization(format!(
                    "invalid sha256 for `{k}`"
                )));
            }
            m.entries.insert(k.clone(), h.to_ascii_lowercase());
        }
        Ok(m)
    }
}

/// Plugins must be explicitly allow-listed *and* hash-pinned before DSML will accept
/// them. (DSML never dynamically loads native code itself; this registry is the
/// gate host applications such as MLPilot consult before enabling an extension.)
#[derive(Default)]
pub struct PluginRegistry {
    manifest: HashManifest,
    enabled: Vec<String>,
}

impl PluginRegistry {
    pub fn allow(&mut self, name: &str, sha256: &str) {
        self.manifest
            .entries
            .insert(name.to_string(), sha256.to_ascii_lowercase());
    }
    pub fn enable(&mut self, name: &str, plugin_bytes: &[u8]) -> Result<()> {
        self.manifest.verify(name, plugin_bytes)?;
        self.enabled.push(name.to_string());
        Ok(())
    }
    pub fn is_enabled(&self, name: &str) -> bool {
        self.enabled.iter().any(|n| n == name)
    }
}

/// A package entry in the software bill of materials.
#[derive(Clone, Debug, PartialEq)]
pub struct Component {
    pub name: String,
    pub version: String,
    pub source: Option<String>,
    pub checksum: Option<String>,
}

/// Parse `Cargo.lock` into SBOM components.
pub fn parse_cargo_lock(lock: &str) -> Vec<Component> {
    let mut out = Vec::new();
    let mut cur: Option<Component> = None;
    for line in lock.lines() {
        let line = line.trim();
        if line == "[[package]]" {
            if let Some(c) = cur.take() {
                out.push(c);
            }
            cur = Some(Component {
                name: String::new(),
                version: String::new(),
                source: None,
                checksum: None,
            });
        } else if let (Some(c), Some((k, v))) = (cur.as_mut(), line.split_once(" = ")) {
            let v = v.trim_matches('"').to_string();
            match k {
                "name" => c.name = v,
                "version" => c.version = v,
                "source" => c.source = Some(v),
                "checksum" => c.checksum = Some(v),
                _ => {}
            }
        }
    }
    if let Some(c) = cur {
        out.push(c);
    }
    out
}

/// Produce a CycloneDX-1.5-style JSON SBOM.
pub fn sbom_json(components: &[Component], root_name: &str, root_version: &str) -> Json {
    let comps: Vec<Json> = components
        .iter()
        .map(|c| {
            let mut j = Json::object()
                .with("type", "library")
                .with("name", c.name.as_str())
                .with("version", c.version.as_str())
                .with("purl", format!("pkg:cargo/{}@{}", c.name, c.version));
            if let Some(h) = &c.checksum {
                j.insert(
                    "hashes",
                    Json::Array(vec![Json::object()
                        .with("alg", "SHA-256")
                        .with("content", h.as_str())]),
                );
            }
            if let Some(s) = &c.source {
                j.insert("source", s.as_str());
            }
            j
        })
        .collect();
    Json::object()
        .with("bomFormat", "CycloneDX")
        .with("specVersion", "1.5")
        .with("version", 1usize)
        .with(
            "metadata",
            Json::object().with(
                "component",
                Json::object()
                    .with("type", "library")
                    .with("name", root_name)
                    .with("version", root_version),
            ),
        )
        .with("components", Json::Array(comps))
}

/// ISO-8601 UTC timestamp (`YYYY-MM-DDThh:mm:ssZ`) for SBOM metadata.
pub fn utc_timestamp(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    // civil-from-days (H. Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

fn spdx_id(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' {
                c
            } else {
                '-'
            }
        })
        .collect()
}

/// Produce an SPDX 2.3 JSON SBOM. `created` is an ISO-8601 UTC timestamp (see [`utc_timestamp`]).
pub fn spdx_json(
    components: &[Component],
    root_name: &str,
    root_version: &str,
    created: &str,
) -> Json {
    let root_id = format!("SPDXRef-Package-{}", spdx_id(root_name));
    let mut packages = vec![Json::object()
        .with("SPDXID", root_id.as_str())
        .with("name", root_name)
        .with("versionInfo", root_version)
        .with("downloadLocation", "NOASSERTION")
        .with("filesAnalyzed", false)];
    let mut rels = vec![Json::object()
        .with("spdxElementId", "SPDXRef-DOCUMENT")
        .with("relationshipType", "DESCRIBES")
        .with("relatedSpdxElement", root_id.as_str())];
    for c in components {
        if c.name == root_name {
            continue;
        }
        let id = format!(
            "SPDXRef-Package-{}-{}",
            spdx_id(&c.name),
            spdx_id(&c.version)
        );
        let mut j = Json::object()
            .with("SPDXID", id.as_str())
            .with("name", c.name.as_str())
            .with("versionInfo", c.version.as_str())
            .with(
                "downloadLocation",
                if c.source.is_some() {
                    format!("https://crates.io/crates/{}/{}", c.name, c.version)
                } else {
                    "NOASSERTION".to_string()
                },
            )
            .with("filesAnalyzed", false)
            .with(
                "externalRefs",
                Json::Array(vec![Json::object()
                    .with("referenceCategory", "PACKAGE-MANAGER")
                    .with("referenceType", "purl")
                    .with(
                        "referenceLocator",
                        format!("pkg:cargo/{}@{}", c.name, c.version),
                    )]),
            );
        if let Some(h) = &c.checksum {
            j.insert(
                "checksums",
                Json::Array(vec![Json::object()
                    .with("algorithm", "SHA256")
                    .with("checksumValue", h.as_str())]),
            );
        }
        packages.push(j);
        rels.push(
            Json::object()
                .with("spdxElementId", root_id.as_str())
                .with("relationshipType", "DEPENDS_ON")
                .with("relatedSpdxElement", id.as_str()),
        );
    }
    Json::object()
        .with("spdxVersion", "SPDX-2.3")
        .with("dataLicense", "CC0-1.0")
        .with("SPDXID", "SPDXRef-DOCUMENT")
        .with("name", format!("{root_name}-{root_version}-sbom"))
        .with(
            "documentNamespace",
            format!(
                "https://spdx.org/spdxdocs/{root_name}-{root_version}-{}",
                crate::crypto::sha256_hex(created.as_bytes())
                    .get(..16)
                    .unwrap_or("0")
            ),
        )
        .with(
            "creationInfo",
            Json::object()
                .with("created", created)
                .with("creators", Json::Array(vec![Json::from("Tool: dsml")])),
        )
        .with("packages", Json::Array(packages))
        .with("relationships", Json::Array(rels))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn manifest_plugins_sbom() {
        let mut m = HashManifest::default();
        m.pin("model.dsmf", b"abc");
        assert!(m.verify("model.dsmf", b"abc").is_ok());
        assert!(m.verify("model.dsmf", b"abd").is_err());
        assert!(m.verify("other", b"abc").is_err());
        assert_eq!(HashManifest::from_json(&m.to_json()).unwrap(), m);

        let mut reg = PluginRegistry::default();
        reg.allow("fast-kernel", &sha256_hex(b"plugin-v1"));
        assert!(reg.enable("fast-kernel", b"plugin-v2-trojan").is_err());
        assert!(reg.enable("fast-kernel", b"plugin-v1").is_ok());
        assert!(reg.is_enabled("fast-kernel"));

        let lock = "version = 3\n\n[[package]]\nname = \"dsml-core\"\nversion = \"0.1.0\"\n\n[[package]]\nname = \"pyo3\"\nversion = \"0.22.0\"\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"\nchecksum = \"abcd\"\n";
        let c = parse_cargo_lock(lock);
        assert_eq!(c.len(), 2);
        let s = sbom_json(&c, "dsml", "0.1.0");
        assert_eq!(s.get("components").unwrap().as_array().unwrap().len(), 2);
        let sp = spdx_json(&c, "dsml", "0.1.0", &utc_timestamp(0));
        assert_eq!(sp.get("spdxVersion").unwrap().as_str(), Some("SPDX-2.3"));
        // dsml-core + pyo3 + root
        assert_eq!(sp.get("packages").unwrap().as_array().unwrap().len(), 3);
        assert_eq!(utc_timestamp(0), "1970-01-01T00:00:00Z");
        assert_eq!(utc_timestamp(1_796_601_600), "2026-12-07T00:00:00Z");
    }
}
