# DSML integrations

These are optional crates that connect DSML to enterprise systems. They live in a separate Cargo
workspace, so the core library stays free of third-party dependencies. Each one uses widely used,
audited ecosystem crates.

| Crate | Connects to | Built on |
|---|---|---|
| `dsml-cloud` | Amazon S3, Azure Blob/ADLS, Google Cloud Storage, local files | `object_store` |
| `dsml-identity` | OIDC SSO (Okta, Entra ID, Google, Auth0, Keycloak, Ping, Cognito) plus role mapping; plugs into `dsml-serve` | `jsonwebtoken`, `ureq` (rustls) |
| `dsml-secrets` | HashiCorp Vault KV v2 and Transit, with AppRole or Kubernetes auth. Model-signing keys come from Vault; cloud KMS is reached via Vault. `VaultKey` encrypts model files with a Transit key that never leaves Vault | `ureq` (rustls) |
| `dsml-tls` | TLS and mutual TLS for the inference server; the `dsml-serve-tls` program is `dsml-serve` plus `--tls-*` options | `rustls` |
| `dsml-sandbox` | Runs untrusted programs with limits on files, network, memory and time (complete on Linux, resources only on Windows) | Landlock, seccomp, Job Objects |
| `dsml-tracking` | MLflow and Weights & Biases | `ureq` (rustls) |
| `dsml-sql` | PostgreSQL (and Redshift, AlloyDB, CockroachDB), Snowflake SQL API, BigQuery | `postgres`, `ureq` |
| `dsml-grpc` | gRPC inference service (`proto/dsml.proto`) | `tonic`, `prost` |
| `dsml-kafka` | Kafka streaming inference with at-least-once delivery and a dead-letter topic | `rdkafka` (librdkafka) |
| `orchestration/airflow` | Airflow DAG: data card, streaming training, model card, manifest, register | KubernetesPodOperator |
| `orchestration/kubeflow` | Kubeflow Pipelines v2 pipeline | KFP IR YAML |

SIEM export does not need a separate crate. `dsml_security::siem` in the core produces CEF,
OCSF and RFC 5424 syslog with no dependencies.

```bash
cd integrations
cargo test                 # every crate except Kafka
cargo test -p dsml-kafka   # needs cmake and a C compiler (librdkafka is built from source)
```

Note on SAML: identity providers that use SAML also expose OIDC. Alternatively, bridge SAML to OIDC
with Keycloak or Dex. DSML deliberately does not parse SAML XML signatures itself.
