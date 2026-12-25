//! Client connections with a deadline, and the hook for TLS.

use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A byte stream to a client: plain TCP or TLS.
pub trait Stream: Read + Write + Send {}
impl<T: Read + Write + Send> Stream for T {}

/// The time by which the current step must be finished. A limit on every single read is not enough:
/// a client that sends one byte per second would keep a connection open for hours.
#[derive(Clone)]
pub struct Deadline(Arc<Mutex<Instant>>);

impl Deadline {
    fn new(after: Duration) -> Self {
        Deadline(Arc::new(Mutex::new(Instant::now() + after)))
    }
    /// Allow `after` from now.
    pub fn restart(&self, after: Duration) {
        if let Ok(mut d) = self.0.lock() {
            *d = Instant::now() + after;
        }
    }
    fn left(&self) -> io::Result<Duration> {
        let left = self
            .0
            .lock()
            .map(|d| d.saturating_duration_since(Instant::now()))
            .unwrap_or_default();
        if left.is_zero() {
            Err(io::ErrorKind::TimedOut.into())
        } else {
            Ok(left)
        }
    }
}

/// A TCP connection that obeys a [`Deadline`].
pub struct Connection {
    tcp: TcpStream,
    idle: Duration,
    deadline: Deadline,
}

impl Connection {
    /// `idle` limits every single read and write, `total` all of them together.
    pub fn new(tcp: TcpStream, idle: Duration, total: Duration) -> Self {
        Connection {
            tcp,
            idle,
            deadline: Deadline::new(total),
        }
    }
    pub fn deadline(&self) -> Deadline {
        self.deadline.clone()
    }
}

impl Read for Connection {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let t = self.idle.min(self.deadline.left()?);
        self.tcp.set_read_timeout(Some(t))?;
        self.tcp.read(buf)
    }
}

impl Write for Connection {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let t = self.idle.min(self.deadline.left()?);
        self.tcp.set_write_timeout(Some(t))?;
        self.tcp.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.tcp.flush()
    }
}

/// A connection after the handshake.
pub struct Accepted {
    pub stream: Box<dyn Stream>,
    /// Who the client is, if it proved that (for example with a TLS client certificate).
    pub client: Option<String>,
}

/// Turns a TCP connection into a protected one, such as `dsml_tls::acceptor` from the integrations.
pub type Acceptor = Arc<dyn Fn(Connection) -> io::Result<Accepted> + Send + Sync>;
