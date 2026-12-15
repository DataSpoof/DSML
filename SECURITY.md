# Security policy

Security is one of DSML's design pillars, not an add-on. This document describes the threat model, the
controls DSML implements today, and how to report a vulnerability.

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x | ✅ (current development line) |

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Report privately through GitHub's
"Report a vulnerability" (private security advisory) on this repository, and include:

* the affected crate and version;
* a minimal reproduction (input file or code);
* the impact you observed (crash, wrong result, resource exhaustion, code execution, data leak).

We aim to acknowledge reports within 3 working days and to publish a fix or mitigation within 30 days
for high-severity issues. Reporters are credited in the advisory unless they prefer otherwise.

## Threat model

| Asset / entry point | Threat | Control in DSML |
|---|---|---|
| Model files from untrusted sources | Code execution on load (the pickle/joblib problem) | DSMF artifacts contain only typed tensors, strings and JSON metadata, so no code is ever deserialised. Loaders validate shapes and structure; for example, tree child pointers must point forward, which rules out cyclic trees. |
| Model files in transit or storage | Tampering, model substitution | Detached signatures (`save_signed` / `load_verified`, `dsml fit --sign`, `predict --verify`): Ed25519 public-key signatures (`dsml keygen`) or HMAC-SHA256 with a shared key. |
| Third-party model files (PyTorch `.pt`, GGUF, ONNX, HF `tokenizer.json`, GPT-2 safetensors) | Code execution through pickle; memory exhaustion | The PyTorch loader interprets pickle opcodes with an allow-list of four rebuild functions and refuses any other global (for example `os.system`). GGUF, safetensors, ONNX protobuf and zip readers bound every count, offset and allocation; the ONNX interpreter caps every tensor at `MAX_ELEMENTS` and runs only the listed operators (no custom ops or external data). |
| Data files (CSV, JSONL, Parquet, Arrow, ORC, HDF5, WAV, FLAC, MP3, Ogg Vorbis, PNM, PNG, JPEG, safetensors, `.npy`, YAML, JSON) | Memory exhaustion, crashes from malformed input | Parsers enforce byte, row, column, field, pixel, sample and nesting limits, and every malformed case returns `Err`, never a panic. These paths are covered by tests. |
| Library code | Memory-safety bugs | `unsafe_code = "deny"` workspace-wide. The only exceptions are two audited, item-level `#[allow(unsafe_code)]` sites: the AVX2 dot/axpy kernels in `dsml-core/src/simd.rs`, which run only after runtime CPU-feature detection, and the opt-in tracking `GlobalAlloc` in `dsml-observability/src/alloc.rs`. CI rejects `unsafe` anywhere else. |
| Dependencies | Supply-chain compromise | The main workspace has **zero third-party crates**. The optional pyo3 bindings live in a separate workspace. `dsml-security::supply_chain` produces hash manifests and CycloneDX/SPDX SBOMs (`dsml sbom`). Release artifacts ship with SHA-256 checksums. |
| Training data | Membership/attribute inference | Differential-privacy mechanisms (Laplace, Gaussian, privacy budget accounting), DP-FedAvg with clipping and noise, secure-aggregation masks. |
| LLM / RAG applications | Prompt injection, PII leakage, control-token forgery | `dsml-llm::guard` (injection heuristics, PII redaction), ChatML control-marker neutralisation, injection-looking documents filtered out of retrieval results. |
| Logs | Secret leakage | `dsml-security::redact` masks API keys, tokens, card numbers (Luhn-checked) and e-mail addresses before logging. |
| Network services (`dsml-distributed::net`, `elastic`, `dsml gym-serve`) | Eavesdropping, impersonation, request floods | The ring and elastic training use a mutually authenticated handshake (HMAC-SHA256 + ephemeral X25519) and ChaCha20-Poly1305 frames with per-direction keys and sequence-number nonces. The Gym server binds to `127.0.0.1` by default, requires a bearer token of ≥ 16 characters on any other address (compared in constant time), and caps headers, bodies, connections and live environments. |
| Inference server (`dsml-serve`) | Unauthorised use, request floods, model substitution | Bearer token (≥ 16 characters, constant-time comparison) or a pluggable authoriser (OIDC SSO through `integrations/dsml-identity`). Headers, bodies, rows, batch sizes and connections are capped, I/O times out, and chunked encoding is refused. Models load only from the registry, where they are SHA-256 pinned and optionally signature-checked. The server warns when it binds a non-local address without a token. Put TLS in front of it with an ingress or mesh. |
| Model registry and hub | Unreviewed or tampered models reaching production | Required approvals with separation of duties, a stage audit history, and atomic index writes. The hub index is Ed25519-signed, and `pull` verifies the signature and hash before writing. |
| Parsers (continuous) | Crashes or unbounded allocation from crafted files | 27 cargo-fuzz targets plus an in-tree mutation fuzzer run nightly (`.github/workflows/fuzz.yml`). Findings are fixed with regression tests. |
| Model robustness | Adversarial inputs | `dsml-security::robustness` checks (perturbation stability). |

## Out of scope / known limitations

* HMAC signatures prove integrity only to holders of the shared key. Use Ed25519 when verifiers
  must not be able to sign. `std` has no CSPRNG API, so Ed25519 seeds are derived from the OS-seeded
  `RandomState`, `/dev/urandom` where present, and timing data (see `ed25519::generate_seed`).
  For high-value keys, generate the seed with an OS tool and pass it through `DSML_ED25519_SEED_FILE`.
* The prompt-injection detector is heuristic. Treat it as defence in depth, not a guarantee.
* `dsml-distributed::net` encrypts and authenticates ring traffic with std-only implementations of
  X25519, HMAC-SHA256 and ChaCha20-Poly1305. They pass the RFC test vectors (ChaCha20-Poly1305 is
  also cross-checked against the `cryptography` package in CI), but have **not been externally
  audited**, and frame
  lengths are visible on the wire. Pass the ring key through `DSML_RING_KEY`, never on the
  command line.
* The Gym server speaks plain HTTP. The bearer token stops unauthorised use but travels in
  clear text, so put the server behind TLS (or an SSH tunnel) before exposing it beyond the
  local machine.
* The GPU backend (`bindings/dsml-gpu`) depends on wgpu and its transitive crates, so it is
  outside the zero-dependency guarantee of the main workspace. It is opt-in.
* The scikit-learn backend in the Python package refuses to save with pickle and requires `skops`.
  Models you load through scikit-learn yourself are outside DSML's control.
