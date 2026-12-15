# API stability, support and deprecation policy

## Versioning

DSML follows [Semantic Versioning](https://semver.org/). While the version is 0.x:

* **0.x.y → 0.x.(y+1)**: bug fixes, performance work and additions only. No breaking changes.
* **0.x → 0.(x+1)**: may break APIs. Every break is listed under "Breaking" in `CHANGELOG.md`,
  with a migration note.

Starting with 1.0, breaking changes happen only in major versions.

## What is covered

| Surface | Stability |
|---|---|
| Public Rust items of `dsml`, `dsml-core`, `dsml-learn`, `dsml-data`, `dsml-serialization`, `dsml-security`, `dsml-serve` | stable under the rules above |
| Python `dsml` (scikit-learn API) and `dsml_native.Model` | stable |
| `dsml` and `dsml-serve` CLI flags and JSON output keys | stable; new keys may be added |
| REST and gRPC APIs (`/v1/...`, `dsml.v1`) | stable within `v1`; breaking changes get a `v2` path or package and both run in parallel for at least one minor release |
| DSMF model format | **forward-readable:** every release reads artifacts written by the previous two minor releases. Format changes bump the format version, which the reader checks. |
| Registry (`registry.json`) and hub (`dsml-hub/1`) formats | versioned; old layouts are migrated on open |
| Items marked `#[doc(hidden)]`, the `fuzz` module, `experimental` features, integration crates under `integrations/` | not covered; may change in any release |

## Deprecation

1. The item gets `#[deprecated(since = "...", note = "use X")]` (Rust), a `DeprecationWarning`
   (Python), or a warning on stderr (CLI).
2. It keeps working for **at least two minor releases**, or six months, whichever is longer.
3. It is removed in a release whose changelog says so.

## Support windows

| Line | Support |
|---|---|
| Latest minor | all fixes |
| Previous minor | security and data-corruption fixes for 6 months after the next minor ships |
| LTS (from 1.0: every fourth minor is LTS) | security and critical fixes for 18 months |

Minimum supported Rust version: 1.75 for the core workspace. Raising the MSRV is a minor-version
change and is noted in the changelog. Python: 3.9 or later, following CPython end-of-life dates.

## Commercial support

DSML is community-maintained under the MIT licence. No SLA is offered. Organisations that need
contractual support or response times should arrange it with a vendor. For security reports, see
[SECURITY.md](../SECURITY.md).
