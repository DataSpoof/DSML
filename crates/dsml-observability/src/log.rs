//! Structured JSON-lines logging with automatic secret redaction.

use dsml_core::Json;
use dsml_security::redact::redact_secrets;
use std::io::Write;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

impl Level {
    pub fn as_str(self) -> &'static str {
        match self {
            Level::Trace => "TRACE",
            Level::Debug => "DEBUG",
            Level::Info => "INFO",
            Level::Warn => "WARN",
            Level::Error => "ERROR",
        }
    }
}

enum Sink {
    Stderr,
    Memory(Vec<String>),
    File(std::fs::File),
}

/// Thread-safe structured logger.
pub struct Logger {
    min_level: Level,
    component: String,
    sink: Mutex<Sink>,
}

impl Logger {
    pub fn stderr(component: &str, min_level: Level) -> Self {
        Logger {
            min_level,
            component: component.to_string(),
            sink: Mutex::new(Sink::Stderr),
        }
    }
    pub fn memory(component: &str, min_level: Level) -> Self {
        Logger {
            min_level,
            component: component.to_string(),
            sink: Mutex::new(Sink::Memory(Vec::new())),
        }
    }
    pub fn file(
        component: &str,
        min_level: Level,
        path: &std::path::Path,
    ) -> std::io::Result<Self> {
        let f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        Ok(Logger {
            min_level,
            component: component.to_string(),
            sink: Mutex::new(Sink::File(f)),
        })
    }
    /// Log a message with structured fields.
    pub fn log(&self, level: Level, message: &str, fields: &[(&str, Json)]) {
        if level < self.min_level {
            return;
        }
        let mut j = Json::object()
            .with(
                "ts_ms",
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_millis() as f64)
                    .unwrap_or(0.0),
            )
            .with("level", level.as_str())
            .with("component", self.component.as_str())
            .with("msg", redact_secrets(message));
        for (k, v) in fields {
            let v = match v {
                Json::String(s) => Json::String(redact_secrets(s)),
                other => other.clone(),
            };
            j.insert(*k, v);
        }
        let line = j.to_string_compact();
        let mut sink = self.sink.lock().expect("logger lock");
        match &mut *sink {
            Sink::Stderr => eprintln!("{line}"),
            Sink::Memory(v) => v.push(line),
            Sink::File(f) => {
                let _ = writeln!(f, "{line}");
            }
        }
    }
    pub fn info(&self, m: &str) {
        self.log(Level::Info, m, &[]);
    }
    pub fn warn(&self, m: &str) {
        self.log(Level::Warn, m, &[]);
    }
    pub fn error(&self, m: &str) {
        self.log(Level::Error, m, &[]);
    }
    pub fn debug(&self, m: &str) {
        self.log(Level::Debug, m, &[]);
    }
    /// Lines captured by a memory logger.
    pub fn captured(&self) -> Vec<String> {
        match &*self.sink.lock().expect("logger lock") {
            Sink::Memory(v) => v.clone(),
            _ => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn structured_and_redacted() {
        let l = Logger::memory("train", Level::Info);
        l.debug("hidden");
        l.log(
            Level::Info,
            "loaded data token=abc123",
            &[("rows", Json::from(100usize))],
        );
        let c = l.captured();
        assert_eq!(c.len(), 1);
        let j = Json::parse(&c[0]).unwrap();
        assert_eq!(j.get("rows").unwrap().as_f64(), Some(100.0));
        assert!(!c[0].contains("abc123"));
    }
}
