//! Tamper-evident audit log.
//!
//! Every entry contains the hash of the previous one, so an edit in the middle breaks the chain
//! ([`AuditLog::verify`]). A chain alone does not stop someone who can write to the log file: they
//! can recompute every hash, or cut entries off the end. Two additions close that gap:
//!
//! * **Signed checkpoints** ([`AuditLog::with_signer`]): the length and last hash are signed every few
//!   entries. Without the key nobody can rebuild the history before a checkpoint. Use an
//!   Ed25519 signer, and verify with the public key on another machine.
//! * **An anchor**: keep the newest [`Checkpoint`] somewhere the writer of the log cannot change
//!   (a SIEM, object storage with retention) and pass it to [`verify_signed`]. A log that was cut
//!   back to an earlier state is then rejected.

use crate::crypto::sha256_hex;
use crate::redact::redact_secrets;
use crate::signing::{Signature, Signer};
use dsml_core::{DsmlError, Json, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};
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
    /// How `hash` was computed: 2 for new entries. Entries written before format 2 joined their
    /// fields with `|`, which let two different entries share a hash.
    pub format: u8,
}

impl AuditEntry {
    fn payload(&self) -> String {
        if self.format >= 2 {
            // every text field is preceded by its length, so moving text between fields changes the hash
            let mut p = format!("dsml-audit/2;{};{};", self.seq, self.timestamp_ms);
            for f in [
                &self.actor,
                &self.action,
                &self.resource,
                &self.outcome,
                &self.details,
                &self.prev_hash,
            ] {
                p.push_str(&format!("{}:{f};", f.len()));
            }
            return p;
        }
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
            .with("format", self.format as usize)
    }
}

/// A signed statement that the log had `entries` entries ending in `head`.
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    pub entries: u64,
    pub head: String,
    pub timestamp_ms: u128,
    pub signature: Signature,
}

impl Checkpoint {
    fn message(entries: u64, head: &str, timestamp_ms: u128) -> String {
        format!("dsml-audit-checkpoint/1;{entries};{head};{timestamp_ms}")
    }
    /// Check the signature only.
    pub fn verify(&self, keys: &Signer) -> Result<()> {
        let m = Self::message(self.entries, &self.head, self.timestamp_ms);
        keys.verify(m.as_bytes(), &self.signature)
    }
    pub fn to_json(&self) -> Json {
        Json::object()
            .with("entries", self.entries)
            .with("head", self.head.as_str())
            .with("timestamp_ms", self.timestamp_ms as f64)
            .with("signature", self.signature.encode())
    }
    pub fn from_json(j: &Json) -> Result<Self> {
        Ok(Checkpoint {
            entries: j.req_f64("entries")? as u64,
            head: j.req_str("head")?.to_string(),
            timestamp_ms: j.req_f64("timestamp_ms")? as u128,
            signature: Signature::decode(j.req_str("signature")?)?,
        })
    }
}

#[derive(Default)]
struct Inner {
    entries: Vec<AuditEntry>,
    checkpoints: Vec<Checkpoint>,
    sink: Option<(std::fs::File, PathBuf)>,
}

/// Append-only, hash-chained audit log (optionally mirrored to a JSON-lines file).
#[derive(Default)]
pub struct AuditLog {
    inner: Mutex<Inner>,
    signer: Option<(Signer, u64)>,
    write_errors: AtomicU64,
}

fn now_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

/// Where the checkpoints of the log at `path` are stored: `<path>.checkpoints`.
pub fn checkpoint_path(path: &Path) -> PathBuf {
    let mut p = path.as_os_str().to_os_string();
    p.push(".checkpoints");
    PathBuf::from(p)
}

impl AuditLog {
    pub fn new() -> Self {
        Self::default()
    }
    /// Mirror every entry to `path`. An existing log is verified and continued; a damaged one is an
    /// error, so that new entries cannot hide the damage.
    pub fn with_file(path: &Path) -> Result<Self> {
        let old = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(e.into()),
        };
        let entries = load_jsonl(&old)?;
        verify_chain(&entries)?;
        let checkpoints = match std::fs::read_to_string(checkpoint_path(path)) {
            Ok(t) => load_checkpoints(&t)?,
            Err(_) => vec![],
        };
        let f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        Ok(AuditLog {
            inner: Mutex::new(Inner {
                entries,
                checkpoints,
                sink: Some((f, path.to_path_buf())),
            }),
            ..Default::default()
        })
    }
    /// Sign a checkpoint after every `every` entries (and whenever [`checkpoint`](Self::checkpoint)
    /// is called). Checkpoints already in the log must verify with the same key ring.
    pub fn with_signer(mut self, signer: Signer, every: u64) -> Result<Self> {
        {
            let g = self.lock();
            if !g.checkpoints.is_empty() {
                verify_signed(&g.entries, &g.checkpoints, &signer, None)?;
            }
        }
        self.signer = Some((signer, every.max(1)));
        Ok(self)
    }
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().expect("audit lock")
    }
    /// Record an event. Secrets in `details` are redacted before storage.
    ///
    /// If the file cannot be written the entry is kept in memory and counted in
    /// [`write_errors`](Self::write_errors). Use [`try_record`](Self::try_record) where an action must
    /// not go ahead unless it was logged.
    pub fn record(
        &self,
        actor: &str,
        action: &str,
        resource: &str,
        outcome: &str,
        details: &str,
    ) -> AuditEntry {
        self.append(actor, action, resource, outcome, details).0
    }
    /// Like [`record`](Self::record), but fails when the entry could not be written to the file.
    pub fn try_record(
        &self,
        actor: &str,
        action: &str,
        resource: &str,
        outcome: &str,
        details: &str,
    ) -> Result<AuditEntry> {
        let (e, written) = self.append(actor, action, resource, outcome, details);
        written.map(|()| e)
    }
    fn append(
        &self,
        actor: &str,
        action: &str,
        resource: &str,
        outcome: &str,
        details: &str,
    ) -> (AuditEntry, Result<()>) {
        let mut g = self.lock();
        let mut e = AuditEntry {
            seq: g.entries.len() as u64,
            timestamp_ms: now_ms(),
            actor: actor.to_string(),
            action: action.to_string(),
            resource: resource.to_string(),
            outcome: outcome.to_string(),
            details: redact_secrets(details),
            prev_hash: head(&g.entries),
            hash: String::new(),
            format: 2,
        };
        e.hash = sha256_hex(e.payload().as_bytes());
        let mut written = Ok(());
        if let Some((f, _)) = &mut g.sink {
            let line = e.to_json().to_string_compact() + "\n";
            // one write per entry, so a crash cannot interleave two entries
            written = f
                .write_all(line.as_bytes())
                .and_then(|()| f.sync_data())
                .map_err(|x| DsmlError::Io(format!("audit log: {x}")));
        }
        g.entries.push(e.clone());
        if let Some((signer, every)) = &self.signer {
            if g.entries.len() as u64 % every == 0 {
                written = written.and(sign_checkpoint(&mut g, signer).map(|_| ()));
            }
        }
        if written.is_err() {
            self.write_errors.fetch_add(1, Ordering::Relaxed);
        }
        (e, written)
    }
    /// Sign the current state. Store the result outside the reach of whoever can write the log.
    pub fn checkpoint(&self) -> Result<Checkpoint> {
        let (signer, _) = self
            .signer
            .as_ref()
            .ok_or_else(|| DsmlError::security("this audit log has no signing key"))?;
        sign_checkpoint(&mut self.lock(), signer)
    }
    pub fn checkpoints(&self) -> Vec<Checkpoint> {
        self.lock().checkpoints.clone()
    }
    /// How many entries or checkpoints could not be written to the file.
    pub fn write_errors(&self) -> u64 {
        self.write_errors.load(Ordering::Relaxed)
    }
    pub fn entries(&self) -> Vec<AuditEntry> {
        self.lock().entries.clone()
    }
    pub fn len(&self) -> usize {
        self.lock().entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Verify the in-memory log: the hash chain, and the checkpoints if there is a signer.
    pub fn verify(&self) -> Result<()> {
        let g = self.lock();
        match &self.signer {
            Some((s, _)) => verify_signed(&g.entries, &g.checkpoints, s, None).map(|_| ()),
            None => verify_chain(&g.entries),
        }
    }
}

fn head(entries: &[AuditEntry]) -> String {
    entries
        .last()
        .map_or_else(|| "0".repeat(64), |e| e.hash.clone())
}

fn sign_checkpoint(g: &mut Inner, signer: &Signer) -> Result<Checkpoint> {
    let (entries, head, timestamp_ms) = (g.entries.len() as u64, head(&g.entries), now_ms());
    let signature = signer.sign(Checkpoint::message(entries, &head, timestamp_ms).as_bytes())?;
    let c = Checkpoint {
        entries,
        head,
        timestamp_ms,
        signature,
    };
    g.checkpoints.push(c.clone());
    if let Some((_, path)) = &g.sink {
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(checkpoint_path(path))?;
        f.write_all((c.to_json().to_string_compact() + "\n").as_bytes())?;
        f.sync_data()?;
    }
    Ok(c)
}

/// Parse a `.checkpoints` file.
pub fn load_checkpoints(text: &str) -> Result<Vec<Checkpoint>> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| Checkpoint::from_json(&Json::parse(l)?))
        .collect()
}

/// Verify a log against its signed checkpoints and, if given, an `anchor` checkpoint that was stored
/// elsewhere. Returns how many entries are covered by a signature; the ones after that are only
/// protected by the hash chain.
pub fn verify_signed(
    entries: &[AuditEntry],
    checkpoints: &[Checkpoint],
    keys: &Signer,
    anchor: Option<&Checkpoint>,
) -> Result<u64> {
    verify_chain(entries)?;
    let mut covered = 0;
    for c in checkpoints.iter().chain(anchor) {
        c.verify(keys)?;
        let n = usize::try_from(c.entries).unwrap_or(usize::MAX);
        if n > entries.len() {
            return Err(DsmlError::security(format!(
                "audit log was truncated: a signed checkpoint covers {n} entries, the log has {}",
                entries.len()
            )));
        }
        if head(&entries[..n]) != c.head {
            return Err(DsmlError::security(format!(
                "audit log was rewritten before entry {n}: a signed checkpoint does not match"
            )));
        }
        covered = covered.max(c.entries);
    }
    if covered == 0 && !entries.is_empty() {
        return Err(DsmlError::security("no signed checkpoint covers this log"));
    }
    Ok(covered)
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
                format: j.get("format").and_then(Json::as_f64).unwrap_or(1.0) as u8,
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

    #[test]
    fn text_cannot_move_between_fields() {
        let log = AuditLog::new();
        let mut a = log.record("a|b", "c", "", "", "");
        (a.actor, a.action) = ("a".into(), "b|c".into());
        assert!(verify_chain(&[a.clone()]).is_err());
        // logs from before format 2 still verify
        a.format = 1;
        a.hash = sha256_hex(a.payload().as_bytes());
        assert!(verify_chain(&[a]).is_ok());
    }

    #[test]
    fn checkpoints_catch_rewriting_and_truncation() {
        let dir = std::env::temp_dir().join(format!("dsml-audit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("audit.jsonl");
        let key = Signer::ed25519("audit", &[9; 32]).unwrap();
        let public = Signer::ed25519_verifier("audit", &key.public_key().unwrap()).unwrap();
        let open = || {
            AuditLog::with_file(&path)
                .unwrap()
                .with_signer(key.clone(), 2)
                .unwrap()
        };
        let log = open();
        for i in 0..3 {
            log.try_record("alice", "predict", &format!("m{i}"), "ok", "")
                .unwrap();
        }
        drop(log);
        // a restart continues the same chain
        let log = open();
        log.record("bob", "delete", "m0", "ok", "");
        log.record("bob", "logout", "", "ok", "");
        let anchor = log.checkpoint().unwrap();
        assert!(log.verify().is_ok() && log.write_errors() == 0);
        let entries = load_jsonl(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let cps = std::fs::read_to_string(checkpoint_path(&path)).unwrap();
        let cps = load_checkpoints(&cps).unwrap();
        assert_eq!((entries.len(), cps.len()), (5, 3));
        assert_eq!(verify_signed(&entries, &cps, &public, None).unwrap(), 5);

        // an attacker with write access hides Bob's deletion and recomputes every hash
        let mut forged = entries.clone();
        forged[3].actor = "nobody".into();
        for i in 3..5 {
            forged[i].prev_hash = head(&forged[..i]);
            forged[i].hash = sha256_hex(forged[i].payload().as_bytes());
        }
        assert!(verify_chain(&forged).is_ok(), "the chain alone is fooled");
        assert!(verify_signed(&forged, &cps, &public, None).is_err());
        // cutting the log and its checkpoints back is caught by the anchor
        assert!(verify_signed(&entries[..2], &cps[..1], &public, None).is_ok());
        assert!(verify_signed(&entries[..2], &cps[..1], &public, Some(&anchor)).is_err());
        assert!(verify_signed(&entries, &[], &public, None).is_err());
        // and a damaged file is not continued
        std::fs::write(&path, "{}").unwrap();
        assert!(AuditLog::with_file(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
