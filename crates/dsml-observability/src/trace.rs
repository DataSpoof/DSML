//! Lightweight tracing: nested, timed spans collected per thread.

use std::cell::RefCell;
use std::time::{Duration, Instant};

/// A finished span record.
#[derive(Clone, Debug)]
pub struct SpanRecord {
    pub name: String,
    pub depth: usize,
    pub duration: Duration,
}

thread_local! {
    static STACK: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static FINISHED: RefCell<Vec<SpanRecord>> = const { RefCell::new(Vec::new()) };
}

/// RAII span: timing starts at creation and is recorded on drop.
pub struct Span {
    name: String,
    start: Instant,
    depth: usize,
}

impl Span {
    pub fn enter(name: &str) -> Span {
        let depth = STACK.with(|s| {
            let mut s = s.borrow_mut();
            s.push(name.to_string());
            s.len() - 1
        });
        Span {
            name: name.to_string(),
            start: Instant::now(),
            depth,
        }
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        let rec = SpanRecord {
            name: self.name.clone(),
            depth: self.depth,
            duration: self.start.elapsed(),
        };
        STACK.with(|s| {
            s.borrow_mut().pop();
        });
        FINISHED.with(|f| f.borrow_mut().push(rec));
    }
}

/// Take all finished spans recorded on this thread.
pub fn drain() -> Vec<SpanRecord> {
    FINISHED.with(|f| std::mem::take(&mut *f.borrow_mut()))
}

/// Render spans as an indented tree (in completion order).
pub fn render(spans: &[SpanRecord]) -> String {
    spans
        .iter()
        .map(|s| {
            format!(
                "{}{} {:.3} ms\n",
                "  ".repeat(s.depth),
                s.name,
                s.duration.as_secs_f64() * 1e3
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_spans() {
        {
            let _a = Span::enter("pipeline");
            {
                let _b = Span::enter("fit");
            }
        }
        let s = drain();
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].name, "fit");
        assert_eq!(s[0].depth, 1);
        assert!(render(&s).contains("pipeline"));
    }
}
