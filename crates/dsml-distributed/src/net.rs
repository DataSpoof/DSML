//! Ring all-reduce across processes or machines over TCP, with mutual authentication and
//! authenticated encryption.
//!
//! Every rank listens on `addrs[rank]`, connects to its successor
//! `addrs[(rank + 1) % world]` and accepts a connection from its predecessor. The collectives
//! are the same bandwidth-optimal ring algorithms as [`crate::allreduce`].
//!
//! ## Security
//!
//! * **Mutual authentication.** All ranks share a secret key of at least 16 bytes. Each
//!   connection runs a challenge–response handshake: both sides contribute a fresh 32-byte
//!   nonce and an ephemeral X25519 public key, and prove knowledge of the key with
//!   HMAC-SHA256 over the protocol name, both ranks, the world size, both nonces and both
//!   ephemeral keys. A peer without the key, or one claiming the wrong rank or world size,
//!   is rejected. Because the ephemeral keys are authenticated, a man in the middle cannot
//!   substitute its own.
//! * **Confidentiality with forward secrecy.** Each direction gets its own 256-bit key,
//!   derived with HMAC-SHA256 from the shared key, the handshake transcript and the X25519
//!   shared secret. Frames are sealed with ChaCha20-Poly1305 (RFC 8439). The ephemeral
//!   secrets are discarded after the handshake, so a later leak of the shared ring key does
//!   not decrypt recorded traffic.
//! * **Integrity and replay protection.** The frame header (length and 64-bit sequence
//!   number) is the AEAD's associated data and the sequence number is the nonce, so
//!   tampered, reordered, replayed or reflected frames fail authentication.
//! * **Resource limits.** Frames above `max_message` bytes are refused before any
//!   allocation, and every socket has read and write timeouts.
//!
//! The primitives are implemented in `dsml-security` without third-party crates and are
//! checked against the RFC 8439 and RFC 7748 test vectors. They have not had an external
//! audit; see `SECURITY.md`. The frame length is visible on the wire.
//!
//! Pass the key through the environment or a file, never on the command line, where
//! other local users can read it from the process list.

use dsml_core::{DsmlError, Result};
use dsml_security::aead::{self, TAG_LEN};
use dsml_security::crypto::{constant_time_eq, hmac_sha256};
use dsml_security::ed25519::{generate_seed, x25519_public, x25519_shared};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, Instant};

const MAGIC: &[u8; 8] = b"DSMLRNG2";

/// Configuration of one rank.
#[derive(Clone, Debug)]
pub struct RingConfig {
    /// Listening address of every rank, indexed by rank.
    pub addrs: Vec<SocketAddr>,
    pub rank: usize,
    /// Shared secret (≥ 16 bytes).
    pub key: Vec<u8>,
    /// Connect / handshake deadline and per-operation socket timeout.
    pub timeout: Duration,
    /// Largest accepted frame payload in bytes.
    pub max_message: usize,
}
impl RingConfig {
    pub fn new(addrs: Vec<SocketAddr>, rank: usize, key: Vec<u8>) -> Self {
        RingConfig {
            addrs,
            rank,
            key,
            timeout: Duration::from_secs(30),
            max_message: 1 << 28,
        }
    }
    fn check(&self) -> Result<()> {
        if self.addrs.is_empty() || self.rank >= self.addrs.len() {
            return Err(DsmlError::invalid("rank must index into addrs"));
        }
        if self.key.len() < 16 {
            return Err(DsmlError::security("ring key must be at least 16 bytes"));
        }
        if self.addrs.len() > u32::MAX as usize {
            return Err(DsmlError::invalid("world too large"));
        }
        Ok(())
    }
}

fn io(e: std::io::Error, what: &str) -> DsmlError {
    DsmlError::Io(format!("{what}: {e}"))
}

/// Handshake transcript bound into every MAC and key derivation.
struct Transcript {
    client: u32,
    server: u32,
    world: u32,
    na: [u8; 32],
    nb: [u8; 32],
    ea: [u8; 32],
    eb: [u8; 32],
}
impl Transcript {
    fn bytes(&self) -> Vec<u8> {
        let mut c = MAGIC.to_vec();
        c.extend(self.client.to_le_bytes());
        c.extend(self.server.to_le_bytes());
        c.extend(self.world.to_le_bytes());
        for part in [&self.na, &self.nb, &self.ea, &self.eb] {
            c.extend(part);
        }
        c
    }
}
fn tagged(key: &[u8], label: &[u8], ctx: &[u8], extra: &[u8]) -> [u8; 32] {
    let mut m = label.to_vec();
    m.extend(ctx);
    m.extend(extra);
    hmac_sha256(key, &m)
}

/// Directional keys `(clientâ†’server, serverâ†’client)` from the transcript and the X25519
/// shared secret.
fn traffic_keys(key: &[u8], ctx: &[u8], shared: &[u8; 32]) -> ([u8; 32], [u8; 32]) {
    (
        tagged(key, b"c2s", ctx, shared),
        tagged(key, b"s2c", ctx, shared),
    )
}

/// An authenticated, encrypted connection to one ring neighbour.
pub struct AuthStream {
    stream: TcpStream,
    send_key: [u8; 32],
    recv_key: [u8; 32],
    send_seq: u64,
    recv_seq: u64,
    max_message: usize,
}

fn frame_nonce(seq: u64) -> [u8; 12] {
    let mut n = [0u8; 12];
    n[4..].copy_from_slice(&seq.to_le_bytes());
    n
}

impl AuthStream {
    fn new(stream: TcpStream, keys: ([u8; 32], [u8; 32]), client: bool, max: usize) -> Self {
        let (c2s, s2c) = keys;
        let (send_key, recv_key) = if client { (c2s, s2c) } else { (s2c, c2s) };
        AuthStream {
            stream,
            send_key,
            recv_key,
            send_seq: 0,
            recv_seq: 0,
            max_message: max,
        }
    }
    fn header(len: usize, seq: u64) -> [u8; 16] {
        let mut h = [0u8; 16];
        h[..8].copy_from_slice(&(len as u64).to_le_bytes());
        h[8..].copy_from_slice(&seq.to_le_bytes());
        h
    }
    /// Encrypt one frame without sending it (also used by tests to craft bad frames).
    fn seal_frame(&self, key: &[u8; 32], seq: u64, payload: &[u8]) -> Vec<u8> {
        let header = Self::header(payload.len(), seq);
        let mut frame = header.to_vec();
        frame.extend(aead::seal(key, &frame_nonce(seq), &header, payload));
        frame
    }
    /// Encrypt and send one frame.
    pub fn send(&mut self, payload: &[u8]) -> Result<()> {
        if payload.len() > self.max_message {
            return Err(DsmlError::invalid("message exceeds max_message"));
        }
        if self.send_seq == u64::MAX {
            return Err(DsmlError::security("ring connection exhausted its nonces"));
        }
        let frame = self.seal_frame(&self.send_key, self.send_seq, payload);
        self.stream
            .write_all(&frame)
            .map_err(|e| io(e, "ring send"))?;
        self.send_seq += 1;
        Ok(())
    }
    /// Receive, authenticate and decrypt one frame.
    pub fn recv(&mut self) -> Result<Vec<u8>> {
        let mut header = [0u8; 16];
        self.stream
            .read_exact(&mut header)
            .map_err(|e| io(e, "ring recv"))?;
        let len = u64::from_le_bytes(header[..8].try_into().expect("8"));
        let seq = u64::from_le_bytes(header[8..].try_into().expect("8"));
        if len > self.max_message as u64 {
            return Err(DsmlError::security(format!(
                "peer frame of {len} bytes exceeds max_message"
            )));
        }
        let mut body = vec![0u8; len as usize + TAG_LEN];
        self.stream
            .read_exact(&mut body)
            .map_err(|e| io(e, "ring recv"))?;
        // The nonce is the expected sequence number, so a replayed or reordered frame
        // fails authentication even if its header was rewritten.
        let payload = aead::open(&self.recv_key, &frame_nonce(self.recv_seq), &header, &body)
            .map_err(|_| DsmlError::security("ring frame failed authentication"))?;
        if seq != self.recv_seq {
            return Err(DsmlError::security(format!(
                "ring frame out of sequence (got {seq}, expected {})",
                self.recv_seq
            )));
        }
        self.recv_seq += 1;
        Ok(payload)
    }
}

fn configure(s: &TcpStream, t: Duration) -> Result<()> {
    s.set_read_timeout(Some(t)).map_err(|e| io(e, "timeout"))?;
    s.set_write_timeout(Some(t)).map_err(|e| io(e, "timeout"))?;
    s.set_nodelay(true).map_err(|e| io(e, "nodelay"))?;
    Ok(())
}

/// Client side: connect to `addr` (retrying until the deadline) and authenticate.
pub(crate) fn client_handshake(
    addr: SocketAddr,
    me: u32,
    server: u32,
    world: u32,
    key: &[u8],
    timeout: Duration,
    max_message: usize,
) -> Result<AuthStream> {
    let deadline = Instant::now() + timeout;
    let mut s = loop {
        match TcpStream::connect_timeout(&addr, timeout.min(Duration::from_secs(2))) {
            Ok(s) => break s,
            Err(_) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => return Err(io(e, "connect to ring successor")),
        }
    };
    configure(&s, timeout)?;
    let na = generate_seed();
    let secret = generate_seed();
    let ea = x25519_public(&secret);
    let mut hello = MAGIC.to_vec();
    hello.extend(me.to_le_bytes());
    hello.extend(world.to_le_bytes());
    hello.extend(na);
    hello.extend(ea);
    s.write_all(&hello).map_err(|e| io(e, "handshake"))?;
    let mut reply = [0u8; 96];
    s.read_exact(&mut reply).map_err(|e| io(e, "handshake"))?;
    let t = Transcript {
        client: me,
        server,
        world,
        na,
        nb: reply[..32].try_into().expect("32"),
        ea,
        eb: reply[32..64].try_into().expect("32"),
    };
    let ctx = t.bytes();
    if !constant_time_eq(&reply[64..], &tagged(key, b"server", &ctx, &[])) {
        return Err(DsmlError::security(
            "ring successor failed authentication (wrong key or rank)",
        ));
    }
    let shared = x25519_shared(&secret, &t.eb)?;
    s.write_all(&tagged(key, b"client", &ctx, &[]))
        .map_err(|e| io(e, "handshake"))?;
    Ok(AuthStream::new(
        s,
        traffic_keys(key, &ctx, &shared),
        true,
        max_message,
    ))
}

/// Server side: accept the predecessor and authenticate it.
fn server_handshake(
    listener: &TcpListener,
    me: u32,
    expect_client: u32,
    world: u32,
    key: &[u8],
    timeout: Duration,
    max_message: usize,
) -> Result<AuthStream> {
    listener
        .set_nonblocking(true)
        .map_err(|e| io(e, "listener"))?;
    let deadline = Instant::now() + timeout;
    let s = loop {
        match listener.accept() {
            Ok((s, _)) => break s,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(io(e, "accept ring predecessor")),
        }
    };
    Ok(accept_handshake(s, me, Some(expect_client), world, key, timeout, max_message)?.0)
}

/// Server side of the handshake on an accepted connection. `expect_client: None` accepts any
/// client id (the elastic coordinator); returns the stream and the authenticated client id.
pub(crate) fn accept_handshake(
    mut s: TcpStream,
    me: u32,
    expect_client: Option<u32>,
    world: u32,
    key: &[u8],
    timeout: Duration,
    max_message: usize,
) -> Result<(AuthStream, u32)> {
    s.set_nonblocking(false).map_err(|e| io(e, "socket"))?;
    configure(&s, timeout)?;
    let mut hello = [0u8; 80];
    s.read_exact(&mut hello).map_err(|e| io(e, "handshake"))?;
    if &hello[..8] != MAGIC {
        return Err(DsmlError::security("ring peer spoke an unknown protocol"));
    }
    let client = u32::from_le_bytes(hello[8..12].try_into().expect("4"));
    let w = u32::from_le_bytes(hello[12..16].try_into().expect("4"));
    if expect_client.is_some_and(|e| e != client) || w != world {
        return Err(DsmlError::security(format!(
            "unexpected peer: rank {client} of {w}, expected rank {} of {world}",
            expect_client.map_or("any".to_string(), |e| e.to_string())
        )));
    }
    let secret = generate_seed();
    let t = Transcript {
        client,
        server: me,
        world,
        na: hello[16..48].try_into().expect("32"),
        nb: generate_seed(),
        ea: hello[48..80].try_into().expect("32"),
        eb: x25519_public(&secret),
    };
    let ctx = t.bytes();
    let mut reply = t.nb.to_vec();
    reply.extend(t.eb);
    reply.extend(tagged(key, b"server", &ctx, &[]));
    s.write_all(&reply).map_err(|e| io(e, "handshake"))?;
    let mut fin = [0u8; 32];
    s.read_exact(&mut fin).map_err(|e| io(e, "handshake"))?;
    if !constant_time_eq(&fin, &tagged(key, b"client", &ctx, &[])) {
        return Err(DsmlError::security(
            "ring predecessor failed authentication (wrong key)",
        ));
    }
    let shared = x25519_shared(&secret, &t.ea)?;
    Ok((
        AuthStream::new(s, traffic_keys(key, &ctx, &shared), false, max_message),
        client,
    ))
}

/// A connected member of a TCP ring.
pub struct TcpRing {
    pub rank: usize,
    pub world: usize,
    next: Option<AuthStream>,
    prev: Option<AuthStream>,
}

fn chunk_bounds(n: usize, p: usize, i: usize) -> (usize, usize) {
    let (base, rem) = (n / p, n % p);
    let start = i * base + i.min(rem);
    (start, start + base + usize::from(i < rem))
}
fn to_bytes(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn from_bytes(b: &[u8], want: usize) -> Result<Vec<f64>> {
    if b.len() != want * 8 {
        return Err(DsmlError::invalid(format!(
            "ring peer sent {} values, expected {want}",
            b.len() / 8
        )));
    }
    Ok(b.chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().expect("8")))
        .collect())
}

impl TcpRing {
    /// Bind `addrs[rank]` and join the ring.
    pub fn connect(cfg: &RingConfig) -> Result<TcpRing> {
        cfg.check()?;
        let listener =
            TcpListener::bind(cfg.addrs[cfg.rank]).map_err(|e| io(e, "bind ring listener"))?;
        Self::with_listener(listener, cfg)
    }
    /// Join the ring using an already-bound listener for `addrs[rank]`.
    pub fn with_listener(listener: TcpListener, cfg: &RingConfig) -> Result<TcpRing> {
        cfg.check()?;
        let (world, rank) = (cfg.addrs.len(), cfg.rank);
        if world == 1 {
            return Ok(TcpRing {
                rank,
                world,
                next: None,
                prev: None,
            });
        }
        let (w, r) = (world as u32, rank as u32);
        let next_rank = (r + 1) % w;
        let prev_rank = (r + w - 1) % w;
        // accept and connect concurrently, otherwise every rank would wait in its client
        // handshake for a successor that is itself waiting in its own
        let (next, prev) = std::thread::scope(|sc| {
            let acc = sc.spawn(|| {
                server_handshake(
                    &listener,
                    r,
                    prev_rank,
                    w,
                    &cfg.key,
                    cfg.timeout,
                    cfg.max_message,
                )
            });
            let next = client_handshake(
                cfg.addrs[next_rank as usize],
                r,
                next_rank,
                w,
                &cfg.key,
                cfg.timeout,
                cfg.max_message,
            );
            let prev = acc
                .join()
                .unwrap_or_else(|_| Err(DsmlError::Io("accept thread panicked".into())));
            (next, prev)
        });
        Ok(TcpRing {
            rank,
            world,
            next: Some(next?),
            prev: Some(prev?),
        })
    }
    /// Send `out` to the successor while receiving `want` values from the predecessor.
    fn exchange(&mut self, out: &[f64], want: usize) -> Result<Vec<f64>> {
        let (next, prev) = match (self.next.as_mut(), self.prev.as_mut()) {
            (Some(n), Some(p)) => (n, p),
            _ => return Ok(out.to_vec()),
        };
        let bytes = to_bytes(out);
        // sending on its own thread avoids a deadlock when payloads exceed socket buffers
        std::thread::scope(|sc| {
            let tx = sc.spawn(move || next.send(&bytes));
            let rx = prev.recv();
            let sent = tx
                .join()
                .unwrap_or_else(|_| Err(DsmlError::Io("send thread panicked".into())));
            sent?;
            from_bytes(&rx?, want)
        })
    }
    /// In-place sum all-reduce; every rank must pass a vector of the same length.
    pub fn all_reduce_sum(&mut self, data: &mut [f64]) -> Result<()> {
        let (p, r, n) = (self.world, self.rank, data.len());
        if p == 1 {
            return Ok(());
        }
        for step in 0..p - 1 {
            let (s, e) = chunk_bounds(n, p, (r + p - step) % p);
            let (rs, re) = chunk_bounds(n, p, (r + p - step - 1) % p);
            let inc = self.exchange(&data[s..e], re - rs)?;
            data[rs..re].iter_mut().zip(inc).for_each(|(d, v)| *d += v);
        }
        for step in 0..p - 1 {
            let (s, e) = chunk_bounds(n, p, (r + 1 + p - step) % p);
            let (rs, re) = chunk_bounds(n, p, (r + p - step) % p);
            let inc = self.exchange(&data[s..e], re - rs)?;
            data[rs..re].copy_from_slice(&inc);
        }
        Ok(())
    }
    pub fn all_reduce_mean(&mut self, data: &mut [f64]) -> Result<()> {
        self.all_reduce_sum(data)?;
        let p = self.world as f64;
        data.iter_mut().for_each(|v| *v /= p);
        Ok(())
    }
    /// Block until every rank reaches the barrier.
    pub fn barrier(&mut self) -> Result<()> {
        let mut x = [1.0];
        self.all_reduce_sum(&mut x)?;
        if x[0] as usize != self.world {
            return Err(DsmlError::invalid("barrier count mismatch"));
        }
        Ok(())
    }
    /// Rank 0's `data` is copied to every rank (ring pass).
    pub fn broadcast(&mut self, data: &mut [f64]) -> Result<()> {
        if self.world == 1 {
            return Ok(());
        }
        let n = data.len();
        if self.rank != 0 {
            let p = self.prev.as_mut().expect("connected");
            data.copy_from_slice(&from_bytes(&p.recv()?, n)?);
        }
        if self.rank != self.world - 1 {
            self.next
                .as_mut()
                .expect("connected")
                .send(&to_bytes(data))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn listeners(n: usize) -> (Vec<TcpListener>, Vec<SocketAddr>) {
        let ls: Vec<TcpListener> = (0..n)
            .map(|_| TcpListener::bind("127.0.0.1:0").unwrap())
            .collect();
        let addrs = ls.iter().map(|l| l.local_addr().unwrap()).collect();
        (ls, addrs)
    }

    fn run(keys: Vec<Vec<u8>>, n_values: usize) -> Vec<Result<Vec<f64>>> {
        let p = keys.len();
        let (ls, addrs) = listeners(p);
        let hs: Vec<_> = ls
            .into_iter()
            .zip(keys)
            .enumerate()
            .map(|(r, (l, key))| {
                let mut cfg = RingConfig::new(addrs.clone(), r, key);
                cfg.timeout = Duration::from_secs(5);
                std::thread::spawn(move || -> Result<Vec<f64>> {
                    let mut ring = TcpRing::with_listener(l, &cfg)?;
                    let mut v: Vec<f64> = (0..n_values).map(|i| (r * 1000 + i) as f64).collect();
                    ring.all_reduce_sum(&mut v)?;
                    ring.barrier()?;
                    let mut b = vec![r as f64; 3];
                    ring.broadcast(&mut b)?;
                    assert_eq!(b, vec![0.0; 3]);
                    Ok(v)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    }

    #[test]
    fn tcp_ring_all_reduce() {
        for (p, n) in [(1, 5), (2, 7), (3, 100_000), (4, 3)] {
            let out = run(vec![b"0123456789abcdef-shared".to_vec(); p], n);
            let want: Vec<f64> = (0..n)
                .map(|i| (0..p).map(|r| (r * 1000 + i) as f64).sum())
                .collect();
            for o in out {
                assert_eq!(o.unwrap(), want, "p={p} n={n}");
            }
        }
    }

    #[test]
    fn wrong_key_is_rejected() {
        let mut keys = vec![b"0123456789abcdef-shared".to_vec(); 3];
        keys[1] = b"0123456789abcdef-WRONG!".to_vec();
        let out = run(keys, 4);
        assert!(out.iter().all(|r| r.is_err()));
        let msg = format!("{}", out.iter().find_map(|r| r.as_ref().err()).unwrap());
        assert!(
            msg.contains("authentication") || msg.contains("ring"),
            "{msg}"
        );
        assert!(
            RingConfig::new(vec!["127.0.0.1:1".parse().unwrap()], 0, b"short".to_vec())
                .check()
                .is_err()
        );
    }

    #[test]
    fn tampered_replayed_reflected_and_oversized_frames_are_rejected() {
        let (l, addrs) = listeners(1);
        let addr = addrs[0];
        let key = b"0123456789abcdef".to_vec();
        let k2 = key.clone();
        let srv = std::thread::spawn(move || {
            let mut s = server_handshake(&l[0], 1, 0, 2, &k2, Duration::from_secs(5), 64).unwrap();
            let first = s.recv().unwrap();
            let bad: Vec<bool> = (0..3).map(|_| s.recv().is_err()).collect();
            let good = s.recv().unwrap();
            let big = s.recv().is_err();
            (first, bad, good, big)
        });
        let mut c = client_handshake(addr, 0, 1, 2, &key, Duration::from_secs(5), 64).unwrap();
        c.send(b"hello").unwrap();
        // tampered: flip one ciphertext byte of a correctly sealed frame
        let mut f = c.seal_frame(&c.send_key, 1, b"world");
        f[16] ^= 1;
        c.stream.write_all(&f).unwrap();
        // replay of a correctly sealed frame with an old sequence number
        let f = c.seal_frame(&c.send_key, 0, b"hello");
        c.stream.write_all(&f).unwrap();
        // reflection: a frame sealed under the other direction's key
        let f = c.seal_frame(&c.recv_key, 1, b"world");
        c.stream.write_all(&f).unwrap();
        // the connection is still usable after rejected frames
        c.send_seq = 1;
        c.send(b"world").unwrap();
        // oversized frame header
        let mut h = [0u8; 16];
        h[..8].copy_from_slice(&(1u64 << 40).to_le_bytes());
        c.stream.write_all(&h).unwrap();
        let (first, bad, good, big) = srv.join().unwrap();
        assert_eq!(first, b"hello");
        assert_eq!(bad, vec![true; 3]);
        assert_eq!(good, b"world");
        assert!(big);
    }

    #[test]
    fn frames_are_encrypted_and_keys_differ_per_connection() {
        let key = b"0123456789abcdef".to_vec();
        let mut keys = vec![];
        for _ in 0..2 {
            let (l, addrs) = listeners(1);
            let k2 = key.clone();
            let srv = std::thread::spawn(move || {
                server_handshake(&l[0], 1, 0, 2, &k2, Duration::from_secs(5), 1 << 20).unwrap()
            });
            let c =
                client_handshake(addrs[0], 0, 1, 2, &key, Duration::from_secs(5), 1 << 20).unwrap();
            let s = srv.join().unwrap();
            assert_eq!(c.send_key, s.recv_key);
            assert_eq!(c.recv_key, s.send_key);
            assert_ne!(c.send_key, c.recv_key);
            let secret = b"gradient values that must stay private";
            let f = c.seal_frame(&c.send_key, 0, secret);
            assert_eq!(f.len(), 16 + secret.len() + TAG_LEN);
            assert!(!f.windows(8).any(|w| secret.windows(8).any(|s| s == w)));
            keys.push(c.send_key);
        }
        // fresh ephemeral keys and nonces give every connection new traffic keys
        assert_ne!(keys[0], keys[1]);
    }
}
