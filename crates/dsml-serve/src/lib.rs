//! # dsml-serve
//!
//! Production model serving for DSML, using only the standard library:
//!
//! * [`registry`]: a versioned model registry on disk. It records stages (none, staging,
//!   production, archived), approvals with separation of duties, SHA-256 pinning, optional
//!   signature enforcement, rollback, and an append-only audit history.
//! * [`server`]: a REST inference server. It provides micro-batching, Prometheus `/metrics`,
//!   `/healthz` and `/readyz`, bearer-token auth, request limits, live drift monitoring against
//!   registered reference data, weighted A/B splits (sticky per key), shadow deployment and
//!   hot reload after a promotion or rollback. Clients can have expiring API keys limited to
//!   some models and actions, rate limits, and are watched for attempts to copy a model. TLS and
//!   client certificates come with the optional `dsml-tls` integration.
//!
//! * [`hub`]: a signed model hub. It publishes models under an Ed25519-signed index, and
//!   `pull` verifies the signature and file hash before installing anything.
//!
//! The `dsml-serve` binary wraps both: `dsml-serve registry ...` manages models and
//! `dsml-serve serve ...` runs the server.

pub mod cli;
pub mod conn;
pub mod http;
pub mod hub;
pub mod registry;
pub mod server;

pub use conn::{Accepted, Acceptor, Connection};
pub use registry::{ModelRegistry, Policy, Stage, VersionInfo};
pub use server::{Authorizer, Deployment, ServeConfig, Server};
