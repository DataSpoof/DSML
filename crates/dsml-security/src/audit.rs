//! Tamper-evident audit log: every entry contains the hash of the previous entry, so
//! any modification or deletion breaks the chain and is detected by `verify`.

use crate::crypto::sha256_hex;
use crate::redact::redact_secrets;
use dsml_core::{DsmlError, Json, Result};
use std::io::Write;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

/// One audit record.
#[derive(Clone, Debug, PartialEq)]
pub struct AuditEntry {
    pub seq: u64,
    pub timestamp_ms: u128,
    pub actor: String,
    pub action: String,
    pub resource: String,
    pub outcome: String,
    pub details: String,
    pub prev_hash: String,
    pub hash: String,
}

impl AuditEntry {
    fn payload(&self) -> String {
        format!(
            "{}|{}|{}|{}|{}|{}|{}|{}",
            self.seq,
            self.timestamp_ms,
            self.actor,
            self.action,
            self.resource,
            self.outcome,
            self.details,
            self.prev_hash
        )
    }
    pub fn to_json(&self) -> Json {
        Json::object()
            .with("seq", self.seq)
            .with("timestamp_ms", self.timestamp_ms as f64)
            .with("actor", self.actor.as_str())
            .with("action", self.action.as_str())
            .with("resource", self.resource.as_str())
            .with("outcome", self.outcome.as_str())
            .with("details", self.details.as_str())
            .with("prev_hash", self.prev_hash.as_str())
            .with("hash", self.hash.as_str())
    }
}

/// Append-only, hash-chained audit log (optionally mirrored to a JSON-lines file).
#[derive(Default)]
pub struct AuditLog {
    entries: Mutex<Vec<AuditEntry>>,
    sink: Option<Mutex<std::fs::File>>,
}

impl AuditLog {
    pub fn new() -> Self {
        Self::default()
    }
    /// Mirror every entry to `path` (append mode).
    pub fn with_file(path: &std::path::Path) -> Result<Self> {
        let f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        Ok(AuditLog {
            entries: Mutex::new(Vec::new()),
            sink: Some(Mutex::new(f)),
        })
    }
    /// Record an event. Secrets in `details` are redacted before storage.
    pub fn record(
        &self,
        actor: &str,
        action: &str,
        resource: &str,
        outcome: &str,
        details: &str,
    ) -> AuditEntry {
        let mut entries = self.entries.lock().expect("audit lock");
        let prev_hash = entries
            .last()
            .map(|e| e.hash.clone())
            .unwrap_or_else(|| "0".repeat(64));
        let mut e = AuditEntry {
            seq: entries.len() as u64,
            timestamp_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0),
            actor: actor.to_string(),
            action: action.to_string(),
            resource: resource.to_string(),
            outcome: outcome.to_string(),
            details: redact_secrets(details),
            prev_hash,
            hash: String::new(),
        };
        e.hash = sha256_hex(e.payload().as_bytes());
        if let Some(sink) = &self.sink {
            if let Ok(mut f) = sink.lock() {
                let _ = writeln!(f, "{}", e.to_json().to_string_compact());
            }
        }
        entries.push(e.clone());
        e
    }
    pub fn entries(&self) -> Vec<AuditEntry> {
        self.entries.lock().expect("audit lock").clone()
    }
    pub fn len(&self) -> usize {
        self.entries.lock().expect("audit lock").len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Verify the hash chain of the in-memory log.
    pub fn verify(&self) -> Result<()> {
        verify_chain(&self.entries())
    }
}

/// Verify any sequence of entries (e.g. loaded from disk).
pub fn verify_chain(entries: &[AuditEntry]) -> Result<()> {
    let mut prev = "0".repeat(64);
    for (i, e) in entries.iter().enumerate() {
        if e.seq != i as u64 || e.prev_hash != prev || sha256_hex(e.payload().as_bytes()) != e.hash
        {
            return Err(DsmlError::security(format!(
                "audit log tampering detected at entry {i}"
            )));
        }
        prev = e.hash.clone();
    }
    Ok(())
}

/// Parse a JSON-lines audit file written by [`AuditLog::with_file`].
pub fn load_jsonl(text: &str) -> Result<Vec<AuditEntry>> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let j = Json::parse(l)?;
            Ok(AuditEntry {
                seq: j.req_f64("seq")? as u64,
                timestamp_ms: j.req_f64("timestamp_ms")? as u128,
                actor: j.req_str("actor")?.to_string(),
                action: j.req_str("action")?.to_string(),
                resource: j.req_str("resource")?.to_string(),
                outcome: j.req_str("outcome")?.to_string(),
                details: j.req_str("details")?.to_string(),
                prev_hash: j.req_str("prev_hash")?.to_string(),
                hash: j.req_str("hash")?.to_string(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chain_detects_tampering() {
        let log = AuditLog::new();
        log.record("alice", "train", "model:churn", "ok", "rows=1000");
        log.record(
            "bob",
            "load_model",
            "model:churn",
            "denied",
            "api_key=sk-abcdefghijklmnopqrstuvwx",
        );
        assert!(log.verify().is_ok());
        let mut e = log.entries();
        assert!(
            !e[1].details.contains("sk-abcdefghijklmnop"),
            "secrets are redacted"
        );
        e[0].actor = "mallory".into();
        assert!(verify_chain(&e).is_err());
        let text: String = log
            .entries()
            .iter()
            .map(|e| e.to_json().to_string_compact() + "\n")
            .collect();
        assert!(verify_chain(&load_jsonl(&text).unwrap()).is_ok());
    }
}
