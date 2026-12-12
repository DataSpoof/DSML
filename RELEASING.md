# Releasing DSML

The `Release artifacts` workflow (`.github/workflows/release.yml`) runs on `v*` tags and on
manual dispatch. It builds the following and attaches them to the workflow run:

| Artifact | Contents |
|----------|----------|
| `wheel-native-*` | `dsml-native` (pyo3 bindings) wheels for Linux x86_64/aarch64 (manylinux 2.28), macOS x86_64/arm64 and Windows x64. Built with abi3, so one wheel per platform covers CPython ≥ 3.9. |
| `sdist-native` | `dsml-native` source distribution |
| `mlpilot` | `dsml-mlpilot` wheel and sdist (pure Python) |
| `cli-*` | `dsml` and `dsml-ring-worker` binaries for Linux, macOS (arm64) and Windows |
| `SHA256SUMS` | Checksums of everything above |

**Nothing is published automatically.** Publishing needs the maintainers' own accounts:

1. Bump the version in `Cargo.toml` (workspace), `bindings/dsml-python/Cargo.toml`,
   `bindings/dsml-python/pyproject.toml` and `python/pyproject.toml`, and update
   `CHANGELOG.md`.
2. Make sure CI is green, including the `interop` job.
3. Tag `vX.Y.Z` and push the tag. Wait for `Release artifacts` to finish and download its
   artifacts.
4. Verify the checksums: `sha256sum -c SHA256SUMS`.
5. PyPI: `twine upload` the wheels and sdists. Prefer a PyPI *trusted publisher* (OIDC)
   over a long-lived API token.
6. crates.io: `cargo publish -p <crate>` in dependency order (`dsml-core`, `dsml-derive`,
   then the crates that depend on them, finally `dsml`). Every crate needs `description`,
   `license` and `repository` metadata, which the workspace already sets.
7. Attach the CLI binaries and `SHA256SUMS` to the GitHub release.
8. Optionally add GitHub artifact attestations or detached signatures for the downloads.
   The `dsml` CLI signs *model* artifacts (`dsml keygen`, `fit --sign`); it has no command
   for signing arbitrary release files.
