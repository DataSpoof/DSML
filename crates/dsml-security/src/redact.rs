//! Sensitive-data redaction for logs, error messages and reports.

/// Redact common secret / PII patterns:
/// API keys (`sk-…`, `AKIA…`, `ghp_…`, bearer tokens, `key=value` secrets),
/// e-mail addresses and card-like digit runs that pass the Luhn check.
pub fn redact_secrets(text: &str) -> String {
    let toks = split_keep(text);
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < toks.len() {
        if let Some(end) = grouped_card_span(&toks, i) {
            out.push_str("[REDACTED_CARD]");
            i = end;
            continue;
        }
        out.push_str(&redact_token(&toks[i]));
        i += 1;
    }
    out
}

/// A card number written in space-separated groups (`4111 1111 1111 1111`) starting at
/// token `start`: returns the index after its last group, if the digits pass the Luhn check.
fn grouped_card_span(toks: &[String], start: usize) -> Option<usize> {
    let is_group = |t: &str| (1..=6).contains(&t.len()) && t.bytes().all(|b| b.is_ascii_digit());
    let mut digits = String::new();
    let mut groups = 0;
    let mut best = None;
    let mut j = start;
    while j < toks.len() && is_group(&toks[j]) {
        digits.push_str(&toks[j]);
        groups += 1;
        if groups >= 2 && (13..=19).contains(&digits.len()) && luhn(&digits) {
            best = Some(j + 1);
        }
        if digits.len() > 19 || j + 2 >= toks.len() || toks[j + 1] != " " {
            break;
        }
        j += 2;
    }
    best
}

fn split_keep(s: &str) -> Vec<String> {
    let mut v = Vec::new();
    let mut cur = String::new();
    for c in s.chars() {
        if c.is_whitespace() || c == ',' || c == ';' || c == '"' || c == '\'' {
            if !cur.is_empty() {
                v.push(std::mem::take(&mut cur));
            }
            v.push(c.to_string());
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        v.push(cur);
    }
    v
}

const SECRET_KEYS: [&str; 9] = [
    "password",
    "passwd",
    "secret",
    "token",
    "api_key",
    "apikey",
    "access_key",
    "private_key",
    "authorization",
];

fn redact_token(t: &str) -> String {
    // key=value / key:value secrets
    if let Some(pos) = t.find(['=', ':']) {
        let key = t[..pos].to_ascii_lowercase();
        if SECRET_KEYS.iter().any(|k| key.ends_with(k)) && pos + 1 < t.len() {
            return format!("{}[REDACTED]", &t[..=pos]);
        }
    }
    let looks_key = (t.starts_with("sk-") && t.len() >= 20)
        || (t.starts_with("AKIA")
            && t.len() >= 16
            && t[4..]
                .chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit()))
        || (t.starts_with("ghp_") && t.len() >= 20)
        || (t.starts_with("xox") && t.len() >= 20);
    if looks_key {
        return "[REDACTED_KEY]".to_string();
    }
    if is_email(t) {
        return "[REDACTED_EMAIL]".to_string();
    }
    let digits: String = t.chars().filter(|c| c.is_ascii_digit()).collect();
    if (13..=19).contains(&digits.len())
        && t.chars().all(|c| c.is_ascii_digit() || c == '-')
        && luhn(&digits)
    {
        return "[REDACTED_CARD]".to_string();
    }
    t.to_string()
}

fn is_email(t: &str) -> bool {
    let t = t.trim_matches(|c: char| !c.is_alphanumeric());
    match t.split_once('@') {
        Some((local, domain)) => {
            !local.is_empty()
                && domain.contains('.')
                && !domain.starts_with('.')
                && !domain.ends_with('.')
        }
        None => false,
    }
}

/// Luhn checksum.
pub fn luhn(digits: &str) -> bool {
    let mut sum = 0;
    for (i, c) in digits.chars().rev().enumerate() {
        let mut d = c.to_digit(10).unwrap_or(0);
        if i % 2 == 1 {
            d *= 2;
            if d > 9 {
                d -= 9;
            }
        }
        sum += d;
    }
    sum % 10 == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn redacts() {
        let s = redact_secrets("user bob@example.com used sk-abcdefghijklmnopqrstu and password=hunter2 card 4111111111111111");
        assert!(!s.contains("bob@example.com"));
        assert!(!s.contains("sk-abc"));
        assert!(!s.contains("hunter2"));
        assert!(!s.contains("4111111111111111"));
        assert!(s.contains("user"));
        assert_eq!(
            redact_secrets("accuracy=0.93 rows=1000"),
            "accuracy=0.93 rows=1000"
        );
        let g = redact_secrets("card 4111 1111 1111 1111, thanks");
        assert_eq!(g, "card [REDACTED_CARD], thanks");
        // digit groups that fail the Luhn check are kept
        assert_eq!(
            redact_secrets("ids 1234 5678 9012 3456"),
            "ids 1234 5678 9012 3456"
        );
    }
}
