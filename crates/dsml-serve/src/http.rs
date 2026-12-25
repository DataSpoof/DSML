//! Minimal, bounded HTTP/1.1 request reader and response writer (one request per connection).

use std::io::{Read, Write};

/// Largest accepted header block.
pub const MAX_HEADER: usize = 16 * 1024;

/// A parsed request.
pub struct Request {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    /// Header value by case-insensitive name.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Why a request could not be read.
pub enum ReadError {
    /// Connection closed or timed out: nothing to answer.
    Closed,
    /// Answer with this status and message.
    Reject(u16, &'static str),
}

/// Read one request, enforcing header and body limits. Timeouts are the stream's business.
pub fn read_request<S: Read + ?Sized>(s: &mut S, max_body: usize) -> Result<Request, ReadError> {
    let mut buf = Vec::with_capacity(2048);
    let mut chunk = [0u8; 8192];
    let head_end = loop {
        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break p;
        }
        if buf.len() > MAX_HEADER {
            return Err(ReadError::Reject(431, "request headers too large"));
        }
        match s.read(&mut chunk) {
            Ok(0) | Err(_) => return Err(ReadError::Closed),
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or("").split_whitespace();
    let method = first.next().unwrap_or("").to_string();
    let target = first.next().unwrap_or("/");
    let path = target.split('?').next().unwrap_or("/").to_string();
    let mut headers = vec![];
    let mut content_length = None;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            // "Name : value" and continuation lines are read differently by different proxies
            if k.is_empty() || k.contains(|c: char| c.is_whitespace() || c.is_control()) {
                return Err(ReadError::Reject(400, "malformed header"));
            }
            let (k, v) = (k.to_string(), v.trim().to_string());
            if k.eq_ignore_ascii_case("content-length") {
                // two lengths, or "+5", are a way to smuggle a second request past a proxy
                if content_length.is_some() || !v.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(ReadError::Reject(400, "bad Content-Length"));
                }
                content_length = match v.parse::<usize>() {
                    Ok(n) if n <= max_body => Some(n),
                    Ok(_) => return Err(ReadError::Reject(413, "request body too large")),
                    Err(_) => return Err(ReadError::Reject(400, "bad Content-Length")),
                };
            } else if k.eq_ignore_ascii_case("transfer-encoding") {
                return Err(ReadError::Reject(
                    411,
                    "send a Content-Length (chunked bodies are not accepted)",
                ));
            }
            headers.push((k, v));
        } else {
            return Err(ReadError::Reject(400, "malformed header"));
        }
    }
    let content_length = content_length.unwrap_or(0);
    let mut body = buf[head_end + 4..].to_vec();
    while body.len() < content_length {
        match s.read(&mut chunk) {
            Ok(0) | Err(_) => return Err(ReadError::Closed),
            Ok(n) => body.extend_from_slice(&chunk[..n]),
        }
    }
    body.truncate(content_length);
    Ok(Request {
        method,
        path,
        headers,
        body,
    })
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

/// Write a complete response and close.
pub fn respond<S: Write + ?Sized>(
    s: &mut S,
    status: u16,
    content_type: &str,
    body: &[u8],
    extra: &[(&str, String)],
) {
    let mut head = format!(
        "HTTP/1.1 {status} {}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\nCache-Control: no-store\r\n",
        reason(status),
        body.len()
    );
    for (k, v) in extra {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    let _ = s.write_all(head.as_bytes());
    let _ = s.write_all(body);
    let _ = s.flush();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refuses_ambiguous_requests() {
        let read = |t: &str| match read_request(&mut t.as_bytes(), 100) {
            Ok(r) => (200, r.body),
            Err(ReadError::Reject(c, _)) => (c, vec![]),
            Err(ReadError::Closed) => (0, vec![]),
        };
        let req = |h: &str| read(&format!("POST / HTTP/1.1\r\n{h}\r\n\r\nhello"));
        assert_eq!(req("Content-Length: 5"), (200, b"hello".to_vec()));
        for bad in [
            "Content-Length: 5\r\nContent-Length: 0",
            "Content-Length: +5",
            "Content-Length : 5",
            "Content-Length: 5\r\n folded",
            "Content-Length: x",
        ] {
            assert_eq!(req(bad).0, 400, "{bad}");
        }
        assert_eq!(req("Transfer-Encoding: chunked").0, 411);
        assert_eq!(req("Content-Length: 101").0, 413);
        assert_eq!(req("Content-Length: 6").0, 0);
    }
}
