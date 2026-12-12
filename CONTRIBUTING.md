# Contributing to DSML

Thanks for helping build a secure, Rust-native ML library. This guide covers the essentials.

## Ground rules

1. **No `unsafe`.** The workspace denies it. The two audited exceptions (the AVX2 kernels in `dsml-core/src/simd.rs`
   and the tracking allocator in `dsml-observability/src/alloc.rs`) are enforced by CI. Adding to that list
   needs a written safety argument, tests and maintainer review.
2. **No new third-party dependencies** in the main workspace without an issue discussing why. Each dependency
   enlarges the supply-chain attack surface.
3. **Every algorithm ships with a test that shows it works.** Tests check behaviour, not only "it runs":
   * it recovers known parameters;
   * it beats a baseline;
   * it matches finite-difference gradients.
4. **Parsers never panic.** Untrusted input must return `Err(DsmlError::...)`. Add a malformed-input test.
5. **Be honest in docs.** If something is approximate, partial or missing, say so and update [ROADMAP.md](ROADMAP.md).

## Development workflow

```bash
cargo build                       # whole workspace (no network needed)
cargo test                        # all crates
cargo test -p dsml-learn          # one crate
cargo clippy --all-targets -- -D warnings
cargo fmt --all
cargo build -p dsml --bin dsml && python -m unittest discover -s python/tests
```

## Pull requests

* Keep each PR focused; one feature or fix per PR.
* Fill in the PR template: what changed, how it was tested, and the security impact.
* Add an entry under "Unreleased" in [CHANGELOG.md](CHANGELOG.md).
* New public items need rustdoc comments. Estimators need a "Parameters" note and a cited reference.

## Adding an estimator

1. Implement `dsml_core::Estimator` (and `Persist` if it can be saved).
2. Use `hyper_params!` and `estimator_common!` in `dsml-learn` so that `get_params` and `set_params` work.
3. Register it in `dsml-learn/src/registry.rs` (or `dsml/src/registry.rs` for estimators outside `dsml-learn`).
4. The registry test fits every registered model automatically, so make sure yours passes it.

## Code of conduct

Participation is governed by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
