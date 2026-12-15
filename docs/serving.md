# Serving models in production

`dsml-serve` is a model registry and inference server built on the standard library only. This
page covers the full lifecycle: register, approve, promote, serve, monitor, roll back.

## 1. Registry and governance

```bash
dsml-serve registry init --root registry --approvals 1 --require-signature
dsml-serve registry register --root registry --name churn --artifact model.dsmf \
    --reference reference.csv --by alice --description "weekly retrain" --verify
dsml-serve registry approve  --root registry --name churn --version 3 --by bob --note "reviewed model card"
dsml-serve registry promote  --root registry --name churn --version 3 --stage production --by bob
dsml-serve registry rollback --root registry --name churn --by bob        # previous production version
dsml-serve registry history  --root registry --name churn                 # append-only audit trail
```

* Every version is pinned by SHA-256 when it is registered, and the hash is checked again on
  every load. With `--require-signature`, unsigned artifacts are refused.
* **Separation of duties:** with the default policy, the person who registers a version cannot
  approve it, and one person cannot approve the same version twice. Promotion to production needs
  the configured number of approvals.
* `reference.csv` (feature columns only) is stored with the version and serves as the baseline
  for drift monitoring.

## 2. Serving

```bash
export DSML_TOKEN=$(openssl rand -hex 24)
dsml-serve serve --root registry --model churn --host 0.0.0.0 --port 8080 \
    --token-env DSML_TOKEN --verify --access-log
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/models/{name}/predict` | `{"instances": [[...], ...]}` or `{"inputs": {"col": [...]}}`; add `"proba": true` for class probabilities |
| `GET /v1/models` | deployed models, versions and features |
| `GET /healthz`, `GET /readyz` | liveness and readiness (Kubernetes probes) |
| `GET /metrics` | Prometheus: request, error, row and batch counters, a latency histogram, `model_info`, shadow agreement, per-feature drift PSI |
| `GET /drift` | live drift report against the registered reference |
| `POST /reload` | reload the production versions after a promotion or rollback (no restart) |

Requests are micro-batched (`--max-batch`, `--batch-wait-ms`). Bodies, rows and connections are
capped, and every response carries an `X-Request-Id`.

### A/B tests and shadow deployments

```bash
dsml-serve serve --root registry --model churn --split churn=3:90,4:10 --shadow churn=5
```

`--split` routes traffic by weight. Send an `X-Variant-Key` header (for example a user id) to
keep each caller on the same variant. `--shadow` scores every request with an extra version
without returning its answers; agreement and latency appear in `/metrics`.

### Single sign-on

The `dsml-identity` integration crate validates OIDC access tokens (Okta, Entra ID, Google,
Auth0, Keycloak) and maps roles to endpoints. Pass its `authorizer()` as
`ServeConfig::authorizer` when you embed the server as a library.

## 3. Deploying

* **Container:** `docker build -t dsml-serve .` builds a distroless, non-root image that contains
  `dsml-serve` and `dsml`.
* **Docker Compose:** `deploy/compose` runs the server with Prometheus scraping it. Put the
  token in `deploy/compose/dsml-token`; the file is gitignored.
* **Kubernetes:** `helm install churn deploy/helm/dsml-serve --set registry.existingClaim=dsml-registry`.
  The chart runs as non-root on a read-only root filesystem with all capabilities dropped and the
  default seccomp profile. It includes probes, an HPA, a PodDisruptionBudget, a NetworkPolicy
  with no egress, and an optional ServiceMonitor.
* **gRPC:** the `dsml-grpc` integration crate serves the same registry over `dsml.v1.Inference`.
* **Streaming:** `dsml-kafka` consumes feature records, predicts, and produces results with
  at-least-once delivery and a dead-letter topic.

## 4. Model hub

To distribute models between teams or air-gapped sites, publish them to a signed hub:

```bash
dsml-serve hub keygen  --seed-out /secure/hub.seed            # prints the public key
dsml-serve hub publish --hub ./hub --name churn --artifact model.dsmf --card MODEL_CARD.md --seed-file /secure/hub.seed
dsml-serve hub verify  --hub ./hub --public-key <hex>
dsml-serve hub pull    --hub ./hub --name churn --public-key <hex> --out churn.dsmf
```

The hub directory can be copied anywhere: a bucket, a CDN or a USB drive. `pull` checks the
Ed25519-signed index and the file hash before writing anything, so a mirror cannot substitute a
model. Keep the seed in a secret manager (`dsml-secrets` reads it from Vault). Never commit it.

## 5. Documentation and audit evidence

```bash
dsml data-card  --data train.csv --target churned --out DATA_CARD.md     # stats, quality, PII scan
dsml model-card --artifact model.dsmf --data holdout.csv --target churned --sensitive region --out MODEL_CARD.md
dsml manifest   --artifact model.dsmf --train train.csv --target churned --out manifest.json
dsml verify-manifest manifest.json                                       # reproducibility check
dsml explain    --artifact model.dsmf --data holdout.csv --row 17          # per-prediction attribution
```

To export audit logs to a SIEM, use `dsml_security::siem`, which writes CEF, OCSF and RFC 5424
syslog over UDP or TCP.
