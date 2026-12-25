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

### API keys

One shared token cannot be limited or withdrawn for a single client. Issue keys instead:

```bash
dsml-serve keys issue  --file keys.json --owner billing --scope predict --model churn --days 90 --rows-per-sec 200
dsml-serve keys list   --file keys.json
dsml-serve keys revoke --file keys.json --id <id>
dsml-serve serve --root registry --model churn --api-keys keys.json --watch-extraction 50000
```

* `keys issue` prints the key once; the file holds only its hash. A running server follows changes to
  the file, so revoking needs no restart.
* Scopes are `predict` (the default), `read` (model list, drift, metrics) and `admin` (reload, shutdown).
* `--rows-per-sec` limits every client; a key can have its own limit. Clients over it get `429`.
* `--watch-extraction ROWS` reports clients that ask about more than ROWS different rows per day, or
  mostly about rows near the decision boundary, as model copiers do. `--block-extraction` also refuses them.

### TLS and client certificates

The core has no third-party code, so TLS is in the `dsml-tls` integration, which provides the same command
line under another name:

```bash
cd integrations && cargo build --release -p dsml-tls
target/release/dsml-serve-tls serve --root registry --model churn --host 0.0.0.0 --api-keys keys.json \
    --tls-cert server.pem --tls-key server.key --tls-client-ca clients-ca.pem
```

`--tls-client-ca` is optional and requires every client to present a certificate. Renewed certificate files
are picked up without a restart.

### Encrypted registries

```bash
dsml keygen --kind encryption --out /secure/models.key
export DSML_ENCRYPTION_KEY_FILE=/secure/models.key      # for `registry register` and for `serve`
```

Registered models and reference data are then stored encrypted. When you embed the server, pass
`dsml_secrets::VaultKey` as `ServeConfig::model_keys`, and the wrapping key never leaves Vault.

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
model. Add `--state trusted.json` to also refuse a hub that is older than the last one you saw. Keep the seed in a secret manager (`dsml-secrets` reads it from Vault). Never commit it.

Outside a hub, sign single releases and record how a model was made:

```bash
export DSML_ED25519_SEED_FILE=/secure/release.seed
dsml release    --artifact model.dsmf --name churn --version 7 --min-version 5
dsml provenance --artifact model.dsmf --materials train.csv --repository https://github.com/me/churn --commit <sha>
# on the other side, with DSML_ED25519_PUBLIC set
dsml accept-release    --artifact model.dsmf --name churn --state trusted.json   # refuses older versions
dsml verify-provenance --artifact model.dsmf
```

`dsml keygen --kind hybrid` and `DSML_HYBRID=1` add a post-quantum ML-DSA-65 signature to each of these.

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
