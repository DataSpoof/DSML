# Compliance mapping

DSML is a library, not a certified service. Certification (SOC 2, ISO/IEC 27001, ISO/IEC 42001)
applies to the **organisation** that operates a system, not to the software it uses. This page
maps DSML's features to the controls that auditors usually ask about, to help you collect
evidence. It is not legal advice.

## SOC 2 (Trust Services Criteria) and ISO/IEC 27001:2022 Annex A

| Control area | SOC 2 | ISO 27001 | DSML evidence |
|---|---|---|---|
| Change management | CC8.1 | A.8.32 | Registry approvals with separation of duties, stage transitions, and an append-only `history` (`dsml-serve registry history`) |
| Logical access | CC6.1–CC6.3 | A.5.15, A.8.5 | Bearer tokens (≥ 16 characters, constant-time comparison); OIDC SSO with role mapping (`dsml-identity`); non-root, read-only containers |
| Integrity of software and models | CC7.1, PI1 | A.8.24, A.8.28 | SHA-256 pinning; Ed25519 model signatures; signed hub index; Sigstore-signed releases with SLSA provenance |
| Logging and monitoring | CC7.2–CC7.3 | A.8.15, A.8.16 | JSON access logs with request ids; audit log export to a SIEM (CEF, OCSF, syslog); Prometheus metrics; drift monitoring |
| Vulnerability management | CC7.1 | A.8.8 | Nightly fuzzing of 27 parsers; Trivy image scan; SBOMs (SPDX, CycloneDX); zero third-party crates in the core |
| Cryptographic key management | CC6.1 | A.8.24 | Keys from environment or files, never on the command line; Vault integration (`dsml-secrets`), with Transit signing so keys never leave Vault |
| Secure development | CC8.1 | A.8.25–A.8.29 | `unsafe` denied workspace-wide (two audited exceptions); clippy with `-D warnings`; property, regression and fuzz tests in CI |
| Availability | A1.2 | A.8.14 | Health and readiness probes, HPA, PodDisruptionBudget, instant rollback |

## EU AI Act (Regulation (EU) 2024/1689): high-risk system obligations

| Article | Obligation | DSML support |
|---|---|---|
| Art. 10 Data governance | quality, relevance and bias examination of training data | `dsml data-card` covers statistics, missing values, a quality score, a PII scan and a dataset fingerprint |
| Art. 11 and Annex IV Technical documentation | system description, training, metrics, limitations | `dsml model-card` covers intended use, out-of-scope use, metrics, permutation importance, fairness by group, limitations, risk level and artifact hash |
| Art. 12 Record-keeping | automatic logging over the lifetime | registry history, access logs with request ids, SIEM export |
| Art. 13 Transparency | information for deployers | model cards; per-prediction explanations (`dsml explain`, Shapley values) |
| Art. 14 Human oversight | ability to intervene and stop | required human approval before production; rollback; `/v1/admin/shutdown` |
| Art. 15 Accuracy, robustness, cybersecurity | resilience to errors and attacks | drift monitoring, robustness checks, signed artifacts, fuzzed parsers, code-free model format |
| Art. 17 Quality management | documented procedures | reproducibility manifests (`dsml manifest` / `verify-manifest`) |

## Privacy (GDPR, HIPAA)

* **Data minimisation:** data cards report PII *findings* (column, type, count) and never copy the
  values. `dsml-security::redact` removes secrets and PII from logs.
* **Privacy by design (GDPR Art. 25):** differential privacy (Laplace, Gaussian, budget accounting),
  DP-FedAvg and secure aggregation let you train without centralising raw data.
* **Encryption:** ChaCha20-Poly1305 for distributed training traffic. Run the HTTP server behind
  TLS (ingress or mesh) when it handles PHI. Vault Transit encrypts data at the application layer.
* **Right to erasure:** the reproducibility manifest records which data snapshot trained each
  model, so you can identify models to retrain after an erasure request.
* **HIPAA:** DSML contains no PHI handling of its own. The technical safeguards in 45 CFR
  §164.312 (access control, audit controls, integrity, transmission security) map to the access,
  logging, integrity and encryption rows above. A Business Associate Agreement is between you and
  your hosting provider.

## What DSML does not provide

* An independent security audit of its cryptography (see [SECURITY.md](../SECURITY.md)).
* Certification of any kind, or contractual support.
* Legal determination of whether your system is "high-risk" under the AI Act.
