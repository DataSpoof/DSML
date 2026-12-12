//! DSML Security Guard: security policies, artifact inspection and dataset scanning.

use crate::audit::AuditLog;
use crate::signing::{Signature, Signer};
use dsml_core::{DsmlError, Matrix, Result};
use std::collections::HashMap;
use std::sync::Arc;

/// Configurable security policy. Defaults are secure ("secure by default").
#[derive(Clone, Debug)]
pub struct SecurityPolicy {
    /// Maximum accepted model artifact size.
    pub max_artifact_bytes: usize,
    /// Refuse to load unsigned artifacts.
    pub require_signed_artifacts: bool,
    /// Maximum dataset rows / columns accepted for training.
    pub max_rows: usize,
    pub max_cols: usize,
    /// Block training when the dataset scan finds high-severity issues.
    pub block_on_poisoning_signals: bool,
    /// Third-party plugins are disabled unless explicitly allow-listed.
    pub allow_plugins: bool,
    /// Maximum wall-clock seconds for a single job.
    pub max_job_seconds: u64,
}

impl Default for SecurityPolicy {
    fn default() -> Self {
        SecurityPolicy {
            max_artifact_bytes: 2 * 1024 * 1024 * 1024,
            require_signed_artifacts: true,
            max_rows: 500_000_000,
            max_cols: 10_000_000,
            block_on_poisoning_signals: false,
            allow_plugins: false,
            max_job_seconds: 24 * 3600,
        }
    }
}

/// Severity of a scan finding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Info,
    Warning,
    High,
}

/// One dataset-scan finding.
#[derive(Clone, Debug, PartialEq)]
pub struct Finding {
    pub severity: Severity,
    pub code: &'static str,
    pub message: String,
}

/// Result of scanning a training dataset.
#[derive(Clone, Debug, Default)]
pub struct DatasetScanReport {
    pub findings: Vec<Finding>,
    pub suspicious_rows: Vec<usize>,
}

impl DatasetScanReport {
    pub fn max_severity(&self) -> Option<Severity> {
        self.findings.iter().map(|f| f.severity).max()
    }
    pub fn is_clean(&self) -> bool {
        self.findings.iter().all(|f| f.severity == Severity::Info)
    }
}

/// The Security Guard enforces a [`SecurityPolicy`] and records decisions in an audit log.
pub struct SecurityGuard {
    pub policy: SecurityPolicy,
    pub audit: Arc<AuditLog>,
    signer: Option<Signer>,
}

impl SecurityGuard {
    pub fn new(policy: SecurityPolicy) -> Self {
        SecurityGuard {
            policy,
            audit: Arc::new(AuditLog::new()),
            signer: None,
        }
    }
    pub fn with_signer(mut self, signer: Signer) -> Self {
        self.signer = Some(signer);
        self
    }
    pub fn with_audit(mut self, audit: Arc<AuditLog>) -> Self {
        self.audit = audit;
        self
    }

    /// Inspect a model artifact before it is parsed: size limit and signature.
    pub fn check_artifact(
        &self,
        actor: &str,
        name: &str,
        bytes: &[u8],
        signature: Option<&str>,
    ) -> Result<()> {
        let res = self.check_artifact_inner(bytes, signature);
        self.audit.record(
            actor,
            "inspect_artifact",
            name,
            if res.is_ok() { "allowed" } else { "blocked" },
            &res.as_ref()
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default(),
        );
        res
    }

    fn check_artifact_inner(&self, bytes: &[u8], signature: Option<&str>) -> Result<()> {
        if bytes.len() > self.policy.max_artifact_bytes {
            return Err(DsmlError::security(format!(
                "artifact of {} bytes exceeds the {} byte limit",
                bytes.len(),
                self.policy.max_artifact_bytes
            )));
        }
        match (signature, &self.signer) {
            (Some(sig), Some(signer)) => signer.verify(bytes, &Signature::decode(sig)?),
            (Some(_), None) => Err(DsmlError::security("artifact is signed but no verification key is configured")),
            (None, _) if self.policy.require_signed_artifacts => {
                Err(DsmlError::security("unsigned artifact rejected by policy (set require_signed_artifacts=false to allow trusted local files)"))
            }
            (None, _) => Ok(()),
        }
    }

    /// Enforce size limits on a training dataset.
    pub fn check_dataset_shape(&self, rows: usize, cols: usize) -> Result<()> {
        if rows > self.policy.max_rows || cols > self.policy.max_cols {
            return Err(DsmlError::security(format!(
                "dataset {rows}x{cols} exceeds policy limits {}x{}",
                self.policy.max_rows, self.policy.max_cols
            )));
        }
        Ok(())
    }

    /// Scan a dataset for integrity and poisoning signals before training.
    pub fn scan_dataset(
        &self,
        actor: &str,
        x: &Matrix,
        y: Option<&[f64]>,
    ) -> Result<DatasetScanReport> {
        self.check_dataset_shape(x.nrows(), x.ncols())?;
        let report = scan_dataset(x, y);
        let outcome = if self.policy.block_on_poisoning_signals
            && report.max_severity() == Some(Severity::High)
        {
            "blocked"
        } else {
            "scanned"
        };
        self.audit.record(
            actor,
            "scan_dataset",
            &format!("{}x{}", x.nrows(), x.ncols()),
            outcome,
            &format!("{} findings", report.findings.len()),
        );
        if outcome == "blocked" {
            return Err(DsmlError::security(format!(
                "training blocked: {}",
                report
                    .findings
                    .iter()
                    .filter(|f| f.severity == Severity::High)
                    .map(|f| f.message.clone())
                    .collect::<Vec<_>>()
                    .join("; ")
            )));
        }
        Ok(report)
    }
}

/// Stand-alone dataset scan (no policy, no audit).
pub fn scan_dataset(x: &Matrix, y: Option<&[f64]>) -> DatasetScanReport {
    let mut r = DatasetScanReport::default();
    let (n, d) = x.shape();
    // 1. non-finite values
    let bad = x.as_slice().iter().filter(|v| !v.is_finite()).count();
    if bad > 0 {
        r.findings.push(Finding {
            severity: Severity::Warning,
            code: "NON_FINITE",
            message: format!("{bad} NaN/inf values in X"),
        });
    }
    // 2. extreme outliers (robust z-score via median/MAD)
    let mut outlier_rows = vec![false; n];
    for c in 0..d {
        let mut col: Vec<f64> = x.col(c).into_iter().filter(|v| v.is_finite()).collect();
        if col.len() < 10 {
            continue;
        }
        col.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        let med = col[col.len() / 2];
        let mut dev: Vec<f64> = col.iter().map(|v| (v - med).abs()).collect();
        dev.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
        let mad = dev[dev.len() / 2].max(1e-12);
        for rr in 0..n {
            let v = x.get(rr, c);
            if v.is_finite() && (0.6745 * (v - med) / mad).abs() > 20.0 {
                outlier_rows[rr] = true;
            }
        }
    }
    let n_out = outlier_rows.iter().filter(|b| **b).count();
    if n_out > 0 {
        r.findings.push(Finding {
            severity: if n_out as f64 > 0.05 * n as f64 {
                Severity::High
            } else {
                Severity::Warning
            },
            code: "EXTREME_OUTLIERS",
            message: format!(
                "{n_out} rows contain extreme outliers (robust z > 20); possible injected samples"
            ),
        });
        r.suspicious_rows.extend(
            outlier_rows
                .iter()
                .enumerate()
                .filter(|(_, b)| **b)
                .map(|(i, _)| i),
        );
    }
    // 3. exact duplicate rows with conflicting labels (classic poisoning / label-flip signal)
    if let Some(y) = y {
        let mut seen: HashMap<Vec<u64>, (usize, f64)> = HashMap::new();
        let mut conflicts = 0;
        for rr in 0..n {
            let key: Vec<u64> = x.row(rr).iter().map(|v| v.to_bits()).collect();
            match seen.get(&key) {
                Some(&(first, label)) if label != y[rr] => {
                    conflicts += 1;
                    r.suspicious_rows.push(rr);
                    r.suspicious_rows.push(first);
                }
                Some(_) => {}
                None => {
                    seen.insert(key, (rr, y[rr]));
                }
            }
        }
        if conflicts > 0 {
            r.findings.push(Finding {
                severity: if conflicts as f64 > 0.01 * n as f64 { Severity::High } else { Severity::Warning },
                code: "CONFLICTING_DUPLICATES",
                message: format!("{conflicts} identical feature rows carry different labels (label flipping / poisoning signal)"),
            });
        }
        // 4. label noise: points whose 5 nearest neighbours all disagree with them
        if n <= 5000 && n > 10 && is_discrete(y) {
            let mut noisy = 0;
            for i in 0..n {
                let mut dists: Vec<(f64, usize)> = (0..n)
                    .filter(|&j| j != i)
                    .map(|j| (dsml_core::matrix::sq_euclidean(x.row(i), x.row(j)), j))
                    .collect();
                let k = 5.min(dists.len());
                dists.select_nth_unstable_by(k - 1, |a, b| {
                    a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
                });
                if dists[..k].iter().all(|&(_, j)| y[j] != y[i]) {
                    noisy += 1;
                    r.suspicious_rows.push(i);
                }
            }
            if noisy > 0 {
                r.findings.push(Finding {
                    severity: if noisy as f64 > 0.1 * n as f64 { Severity::High } else { Severity::Info },
                    code: "LABEL_NOISE",
                    message: format!("{noisy} samples disagree with all 5 nearest neighbours (possible mislabelled or poisoned samples)"),
                });
            }
        }
    }
    r.suspicious_rows.sort_unstable();
    r.suspicious_rows.dedup();
    r
}

fn is_discrete(y: &[f64]) -> bool {
    let mut u: Vec<u64> = y.iter().map(|v| v.to_bits()).collect();
    u.sort_unstable();
    u.dedup();
    u.len() <= 50 && y.iter().all(|v| v.fract() == 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signing::Signer;

    #[test]
    fn artifact_policy() {
        let signer = Signer::new("reg", &[1u8; 32]).unwrap();
        let guard = SecurityGuard::new(SecurityPolicy::default()).with_signer(signer.clone());
        let bytes = b"DSMF....";
        assert!(
            guard.check_artifact("u", "m", bytes, None).is_err(),
            "unsigned rejected by default"
        );
        let sig = signer.sign(bytes).unwrap().encode();
        assert!(guard.check_artifact("u", "m", bytes, Some(&sig)).is_ok());
        assert!(guard
            .check_artifact("u", "m", b"tampered", Some(&sig))
            .is_err());
        assert_eq!(guard.audit.len(), 3);
        assert!(guard.audit.verify().is_ok());
    }

    #[test]
    fn detects_poisoning_signals() {
        let mut rows: Vec<Vec<f64>> = (0..40)
            .map(|i| vec![(i % 10) as f64, (i / 10) as f64])
            .collect();
        let mut y: Vec<f64> = rows
            .iter()
            .map(|r| if r[0] < 5.0 { 0.0 } else { 1.0 })
            .collect();
        rows.push(rows[3].clone());
        y.push(1.0 - y[3]); // conflicting duplicate
        rows.push(vec![1e9, 0.0]); // extreme outlier
        y.push(0.0);
        let x = Matrix::from_rows(rows).unwrap();
        let rep = scan_dataset(&x, Some(&y));
        let codes: Vec<_> = rep.findings.iter().map(|f| f.code).collect();
        assert!(codes.contains(&"CONFLICTING_DUPLICATES"), "{codes:?}");
        assert!(codes.contains(&"EXTREME_OUTLIERS"), "{codes:?}");
        assert!(rep.suspicious_rows.contains(&41));
    }
}
