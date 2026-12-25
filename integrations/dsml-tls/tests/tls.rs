//! A real server and real rustls clients, with certificates made on the spot.

use dsml::backend::{MLBackend, RustBackend};
use dsml_core::{Matrix, Params};
use dsml_security::ed25519;
use dsml_serve::{Deployment, ModelRegistry, Policy, ServeConfig, Server, Stage};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};
use rustls::{ClientConfig, ClientConnection, RootCertStore, StreamOwned};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

// ---- just enough DER to write certificates

fn tlv(tag: u8, body: &[u8]) -> Vec<u8> {
    let n = body.len();
    let mut out = vec![tag];
    match n {
        0..=127 => out.push(n as u8),
        128..=255 => out.extend([0x81, n as u8]),
        _ => out.extend([0x82, (n >> 8) as u8, n as u8]),
    }
    out.extend(body);
    out
}
fn seq(parts: &[Vec<u8>]) -> Vec<u8> {
    tlv(0x30, &parts.concat())
}
const ED25519: [u8; 5] = [0x06, 0x03, 0x2b, 0x65, 0x70];

fn name(cn: &str) -> Vec<u8> {
    let attribute = seq(&[vec![6, 3, 0x55, 4, 3], tlv(0x0c, cn.as_bytes())]);
    seq(&[tlv(0x31, &attribute)])
}
fn extension(oid: [u8; 3], critical: bool, value: Vec<u8>) -> Vec<u8> {
    let mut parts = vec![tlv(6, &oid)];
    if critical {
        parts.push(vec![1, 1, 0xff]);
    }
    parts.push(tlv(4, &value));
    seq(&parts)
}

/// A certificate for `subject` with key `seed`, signed by `issuer` with key `ca`.
fn certificate(subject: &str, seed: [u8; 32], issuer: &str, ca: [u8; 32], is_ca: bool) -> Vec<u8> {
    let algorithm = seq(&[ED25519.to_vec()]);
    let key = [&[0u8][..], &ed25519::public_key(&seed)].concat();
    let ext = if is_ca {
        extension([0x55, 0x1d, 0x13], true, seq(&[vec![1, 1, 0xff]]))
    } else {
        extension([0x55, 0x1d, 0x11], false, seq(&[tlv(0x82, b"localhost")]))
    };
    let body = seq(&[
        tlv(0xa0, &[2, 1, 2]),
        vec![2, 1, seed[0]],
        algorithm.clone(),
        name(issuer),
        seq(&[tlv(0x17, b"240101000000Z"), tlv(0x17, b"490101000000Z")]),
        name(subject),
        seq(&[algorithm.clone(), tlv(3, &key)]),
        tlv(0xa3, &seq(&[ext])),
    ]);
    let signature = [&[0u8][..], &ed25519::sign(&ca, &body)].concat();
    seq(&[body, algorithm, tlv(3, &signature)])
}
fn pem(kind: &str, der: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut b = String::new();
    for c in der.chunks(3) {
        let n = c.iter().fold(0u32, |a, x| a << 8 | u32::from(*x)) << (8 * (3 - c.len()));
        for i in 0..4 {
            b.push(match i <= c.len() {
                true => T[(n >> (18 - 6 * i) & 63) as usize] as char,
                false => '=',
            });
        }
    }
    let lines: Vec<String> = b
        .as_bytes()
        .chunks(64)
        .map(|l| String::from_utf8_lossy(l).into())
        .collect();
    format!(
        "-----BEGIN {kind}-----\n{}\n-----END {kind}-----\n",
        lines.join("\n")
    )
}
fn write_pair(dir: &Path, file: &str, seed: u8, issuer: (&str, u8), is_ca: bool) {
    let c = certificate(file, [seed; 32], issuer.0, [issuer.1; 32], is_ca);
    std::fs::write(dir.join(format!("{file}.pem")), pem("CERTIFICATE", &c)).unwrap();
    let k = seq(&[
        vec![2, 1, 0],
        seq(&[ED25519.to_vec()]),
        tlv(4, &tlv(4, &[seed; 32])),
    ]);
    std::fs::write(dir.join(format!("{file}.key")), pem("PRIVATE KEY", &k)).unwrap();
}

/// GET `path`, optionally presenting a client certificate.
fn get(
    addr: SocketAddr,
    dir: &Path,
    ca: &str,
    cert: Option<&str>,
    path: &str,
) -> Result<String, String> {
    let mut roots = RootCertStore::empty();
    roots
        .add(CertificateDer::from_pem_file(dir.join(format!("{ca}.pem"))).unwrap())
        .unwrap();
    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let b = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots);
    let cfg = match cert {
        None => b.with_no_client_auth(),
        Some(c) => b
            .with_client_auth_cert(
                vec![CertificateDer::from_pem_file(dir.join(format!("{c}.pem"))).unwrap()],
                PrivateKeyDer::from_pem_file(dir.join(format!("{c}.key"))).unwrap(),
            )
            .unwrap(),
    };
    let conn =
        ClientConnection::new(Arc::new(cfg), ServerName::try_from("localhost").unwrap()).unwrap();
    let mut s = StreamOwned::new(conn, TcpStream::connect(addr).unwrap());
    let mut out = String::new();
    write!(s, "GET {path} HTTP/1.1\r\n\r\n")
        .and_then(|()| s.read_to_string(&mut out))
        .map(|_| out)
        .map_err(|e| e.to_string())
}

#[test]
fn tls_mutual_tls_and_certificate_renewal() {
    let dir = std::env::temp_dir().join(format!("dsml-tls-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    write_pair(&dir, "ca", 1, ("ca", 1), true);
    write_pair(&dir, "server", 2, ("ca", 1), false);
    write_pair(&dir, "client", 3, ("ca", 1), false);
    write_pair(&dir, "other-ca", 4, ("other-ca", 4), true);
    write_pair(&dir, "intruder", 5, ("other-ca", 4), false);

    let x = Matrix::from_fn(20, 1, |i, _| i as f64);
    let y: Vec<f64> = (0..20).map(f64::from).collect();
    let mut m = RustBackend::new("LinearRegression", &Params::new()).unwrap();
    m.fit(&x, &y).unwrap();
    m.save(&dir.join("m.dsmf"), None).unwrap();
    let policy = Policy {
        required_approvals: 0,
        ..Policy::default()
    };
    let reg = ModelRegistry::init(&dir.join("reg"), policy).unwrap();
    reg.register("m", &dir.join("m.dsmf"), None, None, "ann", "")
        .unwrap();
    reg.transition("m", 1, Stage::Production, "bob").unwrap();

    let serve = |client_ca: Option<&str>| {
        let cfg = ServeConfig {
            acceptor: Some(
                dsml_tls::acceptor(
                    dir.join("server.pem"),
                    dir.join("server.key"),
                    client_ca.map(|c| dir.join(c)),
                )
                .unwrap(),
            ),
            ..ServeConfig::default()
        };
        let s = Server::new(&dir.join("reg"), vec![Deployment::production("m")], cfg).unwrap();
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let (addr, stop) = (l.local_addr().unwrap(), s.shutdown_flag());
        (addr, stop, std::thread::spawn(move || s.serve(l).unwrap()))
    };

    let (addr, stop, t) = serve(None);
    let r = get(addr, &dir, "ca", None, "/v1/models").unwrap();
    assert!(
        r.starts_with("HTTP/1.1 200") && r.contains("\"model\":\"m\""),
        "{r}"
    );
    let e = get(addr, &dir, "other-ca", None, "/healthz").unwrap_err();
    assert!(
        e.contains("UnknownIssuer"),
        "the client checks the server: {e}"
    );
    // plain HTTP gets no answer
    let mut s = TcpStream::connect(addr).unwrap();
    s.write_all(b"GET /healthz HTTP/1.1\r\n\r\n").unwrap();
    let mut out = vec![];
    let _ = s.read_to_end(&mut out);
    assert!(!String::from_utf8_lossy(&out).contains("HTTP"));
    // a renewed certificate from another CA is used without a restart, a broken one is not
    std::fs::write(dir.join("server.pem"), "garbage").unwrap();
    get(addr, &dir, "ca", None, "/healthz").unwrap();
    write_pair(&dir, "server", 6, ("other-ca", 4), false);
    get(addr, &dir, "other-ca", None, "/healthz").unwrap();
    write_pair(&dir, "server", 2, ("ca", 1), false);
    stop.store(true, Ordering::SeqCst);
    t.join().unwrap();

    let (addr, stop, t) = serve(Some("ca.pem"));
    get(addr, &dir, "ca", Some("client"), "/v1/models").unwrap();
    assert!(
        get(addr, &dir, "ca", None, "/healthz").is_err(),
        "no certificate"
    );
    assert!(get(addr, &dir, "ca", Some("intruder"), "/healthz").is_err());
    stop.store(true, Ordering::SeqCst);
    t.join().unwrap();
    assert!(dsml_tls::acceptor(dir.join("ca.key"), dir.join("server.key"), None::<&str>).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
