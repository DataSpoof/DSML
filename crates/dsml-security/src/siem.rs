//! Export audit entries to a SIEM: ArcSight CEF, OCSF (JSON) and RFC 5424 syslog over UDP/TCP.
//!
//! Splunk, Elastic, Sentinel, QRadar, Chronicle and ArcSight all ingest at least one of these.
//! Details are already redacted by [`crate::audit::AuditLog`]; the hash chain fields are
//! included so the SIEM copy can be verified against the source log.

use crate::audit::AuditEntry;
use dsml_core::{DsmlError, Json, Result};
use std::io::Write;
use std::net::{TcpStream, ToSocketAddrs, UdpSocket};

fn cef_escape_header(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('|', "\\|")
        .replace(['\r', '\n'], " ")
}

fn cef_escape_ext(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('=', "\\=")
        .replace('\r', "\\r")
        .replace('\n', "\\n")
}

/// Severity 0-10 used by CEF: failures and security events rank higher.
fn severity(e: &AuditEntry) -> u8 {
    let o = e.outcome.to_ascii_lowercase();
    if o.contains("denied") || o.contains("tamper") || o.contains("violation") {
        8
    } else if o.contains("fail") || o.contains("error") {
        5
    } else {
        3
    }
}

/// One CEF line: `CEF:0|DataSpoof|DSML|<version>|<action>|<action>|<sev>|ext...`.
pub fn to_cef(e: &AuditEntry) -> String {
    format!(
        "CEF:0|DataSpoof|DSML|{}|{}|{}|{}|rt={} suser={} act={} outcome={} cs1Label=resource cs1={} cs2Label=details cs2={} cn1Label=seq cn1={} cs3Label=hash cs3={} cs4Label=prevHash cs4={}",
        cef_escape_header(dsml_core::VERSION),
        cef_escape_header(&e.action),
        cef_escape_header(&e.action),
        severity(e),
        e.timestamp_ms,
        cef_escape_ext(&e.actor),
        cef_escape_ext(&e.action),
        cef_escape_ext(&e.outcome),
        cef_escape_ext(&e.resource),
        cef_escape_ext(&e.details),
        e.seq,
        e.hash,
        e.prev_hash
    )
}

/// An OCSF 1.x "API Activity" (class 6003) event.
pub fn to_ocsf(e: &AuditEntry) -> Json {
    let failed = severity(e) >= 5;
    Json::object()
        .with("class_uid", 6003usize)
        .with("category_uid", 6usize)
        .with("activity_name", e.action.as_str())
        .with("time", e.timestamp_ms as f64)
        .with(
            "severity_id",
            if severity(e) >= 8 {
                4usize
            } else if failed {
                3
            } else {
                1
            },
        )
        .with("status", if failed { "Failure" } else { "Success" })
        .with("status_detail", e.outcome.as_str())
        .with(
            "actor",
            Json::object().with("user", Json::object().with("name", e.actor.as_str())),
        )
        .with("api", Json::object().with("operation", e.action.as_str()))
        .with(
            "resources",
            vec![Json::object().with("name", e.resource.as_str())],
        )
        .with("message", e.details.as_str())
        .with(
            "metadata",
            Json::object()
                .with("version", "1.1.0")
                .with(
                    "product",
                    Json::object()
                        .with("name", "DSML")
                        .with("vendor_name", "DataSpoof")
                        .with("version", dsml_core::VERSION),
                )
                .with("sequence", e.seq)
                .with("uid", e.hash.as_str())
                .with("correlation_uid", e.prev_hash.as_str()),
        )
}

/// Where to send syslog messages.
pub enum SyslogTarget {
    Udp(String),
    /// RFC 6587 octet-counted framing over TCP.
    Tcp(String),
}

/// Sends audit entries as RFC 5424 syslog messages with a CEF payload.
pub struct SyslogExporter {
    target: SyslogTarget,
    hostname: String,
    app: String,
}

impl SyslogExporter {
    pub fn new(target: SyslogTarget, hostname: &str, app: &str) -> Self {
        SyslogExporter {
            target,
            hostname: hostname
                .chars()
                .filter(|c| c.is_ascii_graphic())
                .take(255)
                .collect(),
            app: app
                .chars()
                .filter(|c| c.is_ascii_graphic())
                .take(48)
                .collect(),
        }
    }

    /// RFC 5424 line (facility 13 = log audit).
    pub fn format(&self, e: &AuditEntry) -> String {
        let pri = 13 * 8
            + if severity(e) >= 8 {
                2
            } else if severity(e) >= 5 {
                4
            } else {
                6
            };
        let secs = (e.timestamp_ms / 1000) as u64;
        format!(
            "<{pri}>1 {} {} {} - dsml-audit - {}",
            rfc3339(secs, (e.timestamp_ms % 1000) as u32),
            if self.hostname.is_empty() {
                "-"
            } else {
                &self.hostname
            },
            if self.app.is_empty() {
                "dsml"
            } else {
                &self.app
            },
            to_cef(e)
        )
    }

    /// Send entries; returns how many were sent.
    pub fn send(&self, entries: &[AuditEntry]) -> Result<usize> {
        let io = |e: std::io::Error| DsmlError::Io(e.to_string());
        match &self.target {
            SyslogTarget::Udp(addr) => {
                let sock = UdpSocket::bind("0.0.0.0:0").map_err(io)?;
                let to = addr
                    .to_socket_addrs()
                    .map_err(io)?
                    .next()
                    .ok_or_else(|| DsmlError::invalid("bad syslog address"))?;
                for e in entries {
                    sock.send_to(self.format(e).as_bytes(), to).map_err(io)?;
                }
            }
            SyslogTarget::Tcp(addr) => {
                let mut s = TcpStream::connect(addr).map_err(io)?;
                for e in entries {
                    let m = self.format(e);
                    write!(s, "{} {m}", m.len()).map_err(io)?;
                }
                s.flush().map_err(io)?;
            }
        }
        Ok(entries.len())
    }
}

/// UTC RFC 3339 timestamp from Unix seconds (civil-from-days algorithm).
fn rfc3339(secs: u64, millis: u32) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{millis:03}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::AuditLog;

    #[test]
    fn formats_cef_ocsf_and_syslog_and_delivers_over_udp() {
        let log = AuditLog::new();
        log.record(
            "alice",
            "model.promote",
            "price|v2",
            "denied",
            "needs approval token=abc123secretvalue sk-proj0123456789abcdefXYZ",
        );
        log.record("bob", "model.predict", "price", "ok", "rows=3");
        let es = log.entries();
        let cef = to_cef(&es[0]);
        assert!(
            cef.starts_with("CEF:0|DataSpoof|DSML|")
                && cef.contains("|8|")
                && cef.contains("cs1=price|v2")
        );
        assert!(
            !cef.contains("sk-abc123secret"),
            "secrets must stay redacted"
        );
        assert!(to_cef(&es[1]).contains("|3|"));
        let o = to_ocsf(&es[0]).to_string_compact();
        assert!(o.contains("\"class_uid\":6003") && o.contains("\"status\":\"Failure\""));
        assert_eq!(rfc3339(0, 0), "1970-01-01T00:00:00.000Z");
        assert_eq!(rfc3339(1_700_000_000, 5), "2023-11-14T22:13:20.005Z");
        let rx = UdpSocket::bind("127.0.0.1:0").unwrap();
        rx.set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let ex = SyslogExporter::new(
            SyslogTarget::Udp(rx.local_addr().unwrap().to_string()),
            "host1",
            "dsml-serve",
        );
        assert_eq!(ex.send(&es).unwrap(), 2);
        let mut buf = [0u8; 4096];
        let n = rx.recv(&mut buf).unwrap();
        let msg = String::from_utf8_lossy(&buf[..n]);
        assert!(
            msg.starts_with("<106>1 ") && msg.contains(" host1 dsml-serve - dsml-audit - CEF:0"),
            "{msg}"
        );
    }
}
