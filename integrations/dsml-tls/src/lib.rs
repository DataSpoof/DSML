//! TLS for the DSML inference server, with [rustls](https://docs.rs/rustls): encrypted connections and,
//! if wanted, client certificates (mutual TLS).
//!
//! ```no_run
//! use dsml_serve::ServeConfig;
//! # fn main() -> dsml_core::Result<()> {
//! let cfg = ServeConfig {
//!     acceptor: Some(dsml_tls::acceptor("server.pem", "server.key", Some("clients-ca.pem"))?),
//!     ..ServeConfig::default()
//! };
//! # Ok(()) }
//! ```
//!
//! TLS 1.2 and 1.3 are offered. Renewed certificate files are picked up without a restart. With a
//! client CA, connections without a valid client certificate are refused during the handshake; the
//! server then knows a client as `cert:` and the start of its certificate's SHA-256. A client
//! certificate alone gives full access, so combine it with API keys if clients should be limited.
//!
//! The key exchange is classical (X25519, P-256): rustls's `ring` backend has no post-quantum one, so
//! traffic recorded today could be decrypted by a future quantum computer. If that matters to you, put a
//! proxy with X25519MLKEM768 in front.

use dsml_core::{DsmlError, Result};
use dsml_serve::cli::Args;
use dsml_serve::{Accepted, Acceptor, Connection};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::WebPkiClientVerifier;
use rustls::{RootCertStore, ServerConfig, ServerConnection, StreamOwned};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

fn bad(path: &Path, e: impl std::fmt::Display) -> DsmlError {
    DsmlError::security(format!("{}: {e}", path.display()))
}

fn certificates(path: &Path) -> Result<Vec<CertificateDer<'static>>> {
    let c = CertificateDer::pem_file_iter(path)
        .and_then(Iterator::collect::<std::result::Result<Vec<_>, _>>)
        .map_err(|e| bad(path, e))?;
    if c.is_empty() {
        return Err(bad(path, "no certificate in this file"));
    }
    Ok(c)
}

struct Files {
    cert: PathBuf,
    key: PathBuf,
    client_ca: Option<PathBuf>,
}

impl Files {
    fn load(&self) -> Result<Arc<ServerConfig>> {
        #[allow(deprecated)] // deprecated for lacking post-quantum key exchange; see the crate docs
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        let builder = ServerConfig::builder_with_provider(provider.clone())
            .with_safe_default_protocol_versions()
            .map_err(|e| DsmlError::security(e.to_string()))?;
        let builder = match &self.client_ca {
            None => builder.with_no_client_auth(),
            Some(path) => {
                let mut roots = RootCertStore::empty();
                for c in certificates(path)? {
                    roots.add(c).map_err(|e| bad(path, e))?;
                }
                let verifier =
                    WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider)
                        .build()
                        .map_err(|e| bad(path, e))?;
                builder.with_client_cert_verifier(verifier)
            }
        };
        let key = PrivateKeyDer::from_pem_file(&self.key).map_err(|e| bad(&self.key, e))?;
        let mut cfg = builder
            .with_single_cert(certificates(&self.cert)?, key)
            .map_err(|e| bad(&self.cert, e))?;
        cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
        Ok(Arc::new(cfg))
    }
    fn stamps(&self) -> Vec<Option<SystemTime>> {
        [Some(&self.cert), Some(&self.key), self.client_ca.as_ref()]
            .into_iter()
            .flatten()
            .map(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
            .collect()
    }
}

/// An acceptor for [`dsml_serve::ServeConfig`] from PEM files: the server's certificate chain, its private
/// key, and the CA whose client certificates are accepted (`None` accepts everyone).
pub fn acceptor(
    cert: impl AsRef<Path>,
    key: impl AsRef<Path>,
    client_ca: Option<impl AsRef<Path>>,
) -> Result<Acceptor> {
    let files = Files {
        cert: cert.as_ref().into(),
        key: key.as_ref().into(),
        client_ca: client_ca.map(|p| p.as_ref().into()),
    };
    let current = Mutex::new((files.stamps(), files.load()?));
    Ok(Arc::new(move |c: Connection| {
        let config = {
            let mut now = current.lock().unwrap_or_else(|e| e.into_inner());
            let stamps = files.stamps();
            if stamps != now.0 {
                // half-written files keep the old certificate; the next change tries again
                match files.load() {
                    Ok(cfg) => *now = (stamps, cfg),
                    Err(e) => eprintln!("keeping the old TLS certificate: {e}"),
                }
            }
            now.1.clone()
        };
        accept(config, c)
    }))
}

/// [`acceptor`] from the options `--tls-cert`, `--tls-key` and `--tls-client-ca`.
pub fn from_args(a: &Args) -> Result<Acceptor> {
    acceptor(
        a.req("tls-cert")?,
        a.req("tls-key")?,
        a.get("tls-client-ca"),
    )
}

fn accept(cfg: Arc<ServerConfig>, mut sock: Connection) -> io::Result<Accepted> {
    let mut tls = ServerConnection::new(cfg).map_err(io::Error::other)?;
    while tls.is_handshaking() {
        // on failure rustls still sends the alert that tells the client why
        tls.complete_io(&mut sock)?;
    }
    let client = tls.peer_certificates().and_then(|c| c.first()).map(|c| {
        let hash = dsml_security::sha256_hex(c.as_ref());
        format!("cert:{}", &hash[..32])
    });
    Ok(Accepted {
        stream: Box::new(Secure(StreamOwned::new(tls, sock))),
        client,
    })
}

/// Announces the end of the data when dropped, so that a cut connection can be told from a finished one.
struct Secure(StreamOwned<ServerConnection, Connection>);

impl Read for Secure {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        self.0.read(b)
    }
}
impl Write for Secure {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        self.0.write(b)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}
impl Drop for Secure {
    fn drop(&mut self) {
        self.0.conn.send_close_notify();
        let _ = self.0.flush();
    }
}
