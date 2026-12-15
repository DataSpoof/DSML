# Releasing DSML

The `Release artifacts` workflow (`.github/workflows/release.yml`) runs on `v*` tags and on
manual dispatch. Every run builds, scans, signs and attests the artifacts below.

| Artifact | Contents |
|----------|----------|
| `wheel-native-*` | `dsml-native` (pyo3) wheels: Linux x86_64/aarch64 (manylinux 2.28), macOS x86_64/arm64, Windows x64. They use abi3, so one wheel per platform covers CPython 3.9 and later. |
| `sdist-native` | `dsml-native` source distribution |
| `mlpilot` | the pure-Python wheel and sdist (`dsml` scikit-learn API, `dsml_mlpilot`, `dsml_gym`) |
| `cli-*` | `dsml`, `dsml-serve` and `dsml-ring-worker` binaries for Linux, macOS (arm64) and Windows |
| `container` | the `dsml-serve` image (docker archive), its SPDX SBOM, and a Trivy scan that fails on fixable critical issues |
| `sbom-source` | SPDX SBOM of the source tree |
| `SHA256SUMS` | checksums of everything above, a Sigstore bundle (`SHA256SUMS.sigstore.json`, keyless cosign), and SLSA build-provenance attestations for every file |

The `dry-run` job runs `cargo publish --dry-run`, packages every crate, and runs `twine check`
on all Python distributions.

## Publishing is opt-in

The `publish-pypi`, `publish-image` and `publish-crates` jobs run only when **both** of these hold:

* the run was triggered by a `v*` tag, and
* the repository variable `PUBLISH` is set to `true` (Settings → Secrets and variables →
  Actions → Variables).

Until you set that variable, a tag produces a complete, signed dry run and publishes nothing.

### One-time setup

1. **PyPI:** add a *trusted publisher* for `dsml-native` and `dsml-mlpilot` pointing at this
   repository, workflow `release.yml`, environment `pypi`. No token is stored.
2. **crates.io:** create a scoped token that can only publish new versions of `dsml-*`. Store it
   as the secret `CARGO_REGISTRY_TOKEN` in an environment named `crates-io`. Add required
   reviewers to that environment.
3. **GHCR:** no setup. The job uses `GITHUB_TOKEN` and pushes
   `ghcr.io/<owner>/dsml-serve:<version>`, signed with cosign and carrying SBOM and provenance
   attestations. Restrict the `release` environment to protected tags.

### Each release

1. Bump the version in `Cargo.toml` (workspace), `bindings/dsml-python/Cargo.toml`,
   `bindings/dsml-python/pyproject.toml`, `python/pyproject.toml` and
   `deploy/helm/dsml-serve/Chart.yaml` (`version` and `appVersion`). Update `CHANGELOG.md`.
2. Make sure CI is green, including `interop`, `container` and `benchmark`.
3. Tag `vX.Y.Z` and push the tag.
4. Check the run, then attach the CLI binaries, `SHA256SUMS` and its Sigstore bundle to the
   GitHub release.

## Verifying a release (for users)

```bash
sha256sum -c SHA256SUMS
cosign verify-blob SHA256SUMS --bundle SHA256SUMS.sigstore.json \
  --certificate-identity-regexp 'https://github.com/DataSpoof/DSML/.github/workflows/release.yml@refs/tags/v.*' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
gh attestation verify dsml-linux-x86_64 --repo DataSpoof/DSML
cosign verify ghcr.io/dataspoof/dsml-serve:X.Y.Z \
  --certificate-identity-regexp 'https://github.com/DataSpoof/DSML/.*' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

Model artifacts carry their own signatures, separate from release signing: `dsml keygen`,
`dsml fit --sign`, and the signed model hub (`dsml-serve hub`).
