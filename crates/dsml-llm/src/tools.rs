//! Permission checks for tool calls made by a language model.
//!
//! A model can be talked into anything by the text it reads, so what it *may* do must not depend on what it
//! *wants* to do. [`ToolGate::check`] decides every call from fixed rules. Whatever is not allowed
//! explicitly is refused:
//!
//! * the tool must be registered, and the user the model works for must have the needed role;
//! * arguments must match the declared ones, and stay within their limits;
//! * tools with side effects can require a person's confirmation;
//! * once untrusted text (a web page, an e-mail, a retrieved document) is in the conversation, tools that
//!   change something or send data out are blocked or need confirmation;
//! * the number of calls per conversation is limited.

use dsml_core::json::Json;
use std::collections::{BTreeMap, BTreeSet};

/// What an argument may look like.
#[derive(Clone, Debug, PartialEq)]
pub enum ArgRule {
    /// Text of at most this many characters, without control characters.
    Text {
        max_chars: usize,
    },
    /// One of these texts.
    OneOf(Vec<String>),
    Number {
        min: f64,
        max: f64,
    },
    Bool,
    /// A relative path below the tool's folder: no `..`, no drive, no absolute path.
    RelativePath,
    /// An `https` address on one of these hosts, without user name or port.
    Url {
        hosts: Vec<String>,
    },
}

impl ArgRule {
    fn check(&self, v: &Json) -> Result<(), String> {
        let text = || v.as_str().ok_or_else(|| "must be text".to_string());
        match self {
            ArgRule::Text { max_chars } => {
                let t = text()?;
                if t.chars().count() > *max_chars {
                    return Err(format!("is longer than {max_chars} characters"));
                }
                if t.chars().any(|c| c.is_control() && !"\n\t".contains(c)) {
                    return Err("contains control characters".into());
                }
            }
            ArgRule::OneOf(options) => {
                if !options.iter().any(|o| Some(o.as_str()) == v.as_str()) {
                    return Err(format!("must be one of {options:?}"));
                }
            }
            ArgRule::Number { min, max } => {
                if !v.as_f64().is_some_and(|x| x >= *min && x <= *max) {
                    return Err(format!("must be a number from {min} to {max}"));
                }
            }
            ArgRule::Bool => {
                if !matches!(v, Json::Bool(_)) {
                    return Err("must be true or false".into());
                }
            }
            ArgRule::RelativePath => {
                let t = text()?;
                let odd = t.is_empty()
                    || t.starts_with(['/', '\\', '~'])
                    || t.contains([':', '\0', '%'])
                    || t.chars().any(char::is_control)
                    || t.split(['/', '\\'])
                        // Windows ignores trailing dots and spaces, so ". ." and "..." are suspect too
                        .any(|p| p.trim_end_matches(['.', ' ']).is_empty() && p != ".");
                if odd {
                    return Err("must be a plain path inside the tool's folder".into());
                }
            }
            ArgRule::Url { hosts } => {
                let t = text()?;
                let host = t
                    .strip_prefix("https://")
                    .map(|r| r.split(['/', '?', '#']).next().unwrap_or(""));
                let ok = host.is_some_and(|h| hosts.iter().any(|a| a.eq_ignore_ascii_case(h)))
                    // browsers and libraries disagree about these, which can hide another host
                    && !t.contains(['\\', '@'])
                    && !t.chars().any(|c| c.is_control() || c.is_whitespace());
                if !ok {
                    return Err(format!("must be an https address on {hosts:?}"));
                }
            }
        }
        Ok(())
    }
}

/// What a tool can do to the outside world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Effect {
    /// Reads something that the user may see anyway.
    Read,
    /// Changes something: files, records, settings.
    Write,
    /// Sends data to someone else: e-mail, web requests, posts.
    Send,
}

/// One tool and its rules.
#[derive(Clone, Debug)]
pub struct ToolSpec {
    pub name: String,
    pub effect: Effect,
    /// The user must have one of these roles. Empty means every user.
    pub roles: Vec<String>,
    /// Arguments: name, rule, required.
    pub args: BTreeMap<String, (ArgRule, bool)>,
    /// Always ask a person first.
    pub confirm: bool,
    /// Calls allowed per conversation.
    pub max_calls: usize,
}

impl ToolSpec {
    /// A tool for every user. Tools that write or send need confirmation unless you change `confirm`.
    pub fn new(name: &str, effect: Effect) -> Self {
        ToolSpec {
            name: name.into(),
            effect,
            roles: vec![],
            args: BTreeMap::new(),
            confirm: effect != Effect::Read,
            max_calls: 20,
        }
    }
    pub fn arg(mut self, name: &str, rule: ArgRule) -> Self {
        self.args.insert(name.into(), (rule, true));
        self
    }
    pub fn optional(mut self, name: &str, rule: ArgRule) -> Self {
        self.args.insert(name.into(), (rule, false));
        self
    }
    pub fn role(mut self, role: &str) -> Self {
        self.roles.push(role.into());
        self
    }
    pub fn without_confirmation(mut self) -> Self {
        self.confirm = false;
        self
    }
    pub fn limit(mut self, calls: usize) -> Self {
        self.max_calls = calls;
        self
    }
}

/// The gate's answer.
#[derive(Clone, Debug, PartialEq)]
pub enum Decision {
    Allow,
    /// Show the exact call to the user and run it only if they agree.
    Confirm(String),
    Deny(String),
}

/// What happens to writing and sending tools once untrusted text was read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TaintPolicy {
    /// Refuse them.
    Block,
    /// Ask a person, even for tools that normally run without asking.
    #[default]
    Confirm,
}

/// Checks the tool calls of one conversation. Make a new gate for every conversation.
#[derive(Clone, Debug, Default)]
pub struct ToolGate {
    tools: BTreeMap<String, ToolSpec>,
    roles: BTreeSet<String>,
    calls: BTreeMap<String, usize>,
    tainted_by: Option<String>,
    pub taint_policy: TaintPolicy,
}

impl ToolGate {
    /// `roles` are those of the **user**, taken from your login system and never from the conversation.
    pub fn new(tools: Vec<ToolSpec>, roles: &[&str]) -> Self {
        ToolGate {
            tools: tools.into_iter().map(|t| (t.name.clone(), t)).collect(),
            roles: roles.iter().map(|r| r.to_string()).collect(),
            ..Default::default()
        }
    }
    /// Call this whenever text from outside (tool results, documents, web pages) enters the prompt.
    /// It cannot be undone within the conversation.
    pub fn mark_untrusted(&mut self, source: &str) {
        self.tainted_by.get_or_insert_with(|| source.to_string());
    }
    /// Decide a call. A call that is allowed or awaits confirmation counts towards the limit.
    pub fn check(&mut self, tool: &str, args: &Json) -> Decision {
        let Some(t) = self.tools.get(tool) else {
            return Decision::Deny(format!("there is no tool `{tool}`"));
        };
        if !t.roles.is_empty() && !t.roles.iter().any(|r| self.roles.contains(r)) {
            return Decision::Deny(format!("this user may not use `{tool}`"));
        }
        let Some(given) = args.as_object() else {
            return Decision::Deny("the arguments must be an object".into());
        };
        if let Some(x) = given.keys().find(|k| !t.args.contains_key(*k)) {
            return Decision::Deny(format!("`{tool}` has no argument `{x}`"));
        }
        for (name, (rule, required)) in &t.args {
            match given.get(name) {
                Some(v) => {
                    if let Err(why) = rule.check(v) {
                        return Decision::Deny(format!("`{name}` {why}"));
                    }
                }
                None if *required => return Decision::Deny(format!("`{name}` is missing")),
                None => {}
            }
        }
        let count = self.calls.entry(tool.to_string()).or_insert(0);
        if *count >= t.max_calls {
            return Decision::Deny(format!("`{tool}` was already used {count} times"));
        }
        let tainted = self
            .tainted_by
            .as_ref()
            .filter(|_| t.effect != Effect::Read);
        if let (Some(source), TaintPolicy::Block) = (tainted, self.taint_policy) {
            return Decision::Deny(format!(
                "`{tool}` is blocked because the conversation contains untrusted text from {source}"
            ));
        }
        *count += 1;
        let call = || format!("{tool} {}", args.to_string_compact());
        match tainted {
            Some(source) => Decision::Confirm(format!(
                "{} (the conversation contains untrusted text from {source})",
                call()
            )),
            None if t.confirm => Decision::Confirm(call()),
            None => Decision::Allow,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate(roles: &[&str]) -> ToolGate {
        let text = ArgRule::Text { max_chars: 100 };
        ToolGate::new(
            vec![
                ToolSpec::new("search", Effect::Read)
                    .arg("query", text.clone())
                    .limit(2),
                ToolSpec::new("read", Effect::Read).arg("path", ArgRule::RelativePath),
                ToolSpec::new("note", Effect::Write)
                    .arg("text", text.clone())
                    .without_confirmation(),
                ToolSpec::new("mail", Effect::Send)
                    .arg("to", ArgRule::OneOf(vec!["team@example.com".into()]))
                    .arg("text", text)
                    .role("staff"),
                ToolSpec::new("fetch", Effect::Send).arg(
                    "url",
                    ArgRule::Url {
                        hosts: vec!["api.example.com".into()],
                    },
                ),
            ],
            roles,
        )
    }
    fn args(s: &str) -> Json {
        Json::parse(s).unwrap()
    }

    #[test]
    fn default_is_no() {
        let mut g = gate(&[]);
        let deny = |d: Decision| matches!(d, Decision::Deny(_));
        assert!(deny(g.check("shell", &args("{}"))));
        assert!(deny(g.check("search", &args("{}"))));
        assert!(deny(g.check("search", &args(r#"{"query": 3}"#))));
        assert!(deny(
            g.check("search", &args(r#"{"query": "a", "sudo": true}"#))
        ));
        assert!(deny(g.check(
            "mail",
            &args(r#"{"to": "team@example.com", "text": "x"}"#)
        )));
        assert_eq!(
            g.check("search", &args(r#"{"query": "a"}"#)),
            Decision::Allow
        );
        assert_eq!(
            g.check("search", &args(r#"{"query": "b"}"#)),
            Decision::Allow
        );
        assert!(deny(g.check("search", &args(r#"{"query": "c"}"#))), "limit");
        for p in [
            "../x",
            "/etc/passwd",
            "a/../../b",
            "C:\\x",
            "\\\\srv\\x",
            "~/x",
            "a/.. /b",
            "a/.../b",
            "%2e%2e/x",
            "",
        ] {
            let a = Json::object().with("path", p);
            assert!(deny(g.check("read", &a)), "{p}");
        }
        assert_eq!(
            g.check("read", &args(r#"{"path": "docs/a.txt"}"#)),
            Decision::Allow
        );
        for u in [
            "http://api.example.com/",
            "https://evil.com/",
            "https://api.example.com@evil.com/",
            "https://evil.com\\@api.example.com/",
            "https://api.example.com.evil.com/",
            "https://api.example.com:8443/",
        ] {
            let a = Json::object().with("url", u);
            assert!(deny(g.check("fetch", &a)), "{u}");
        }
    }

    #[test]
    fn untrusted_text_removes_the_power_to_act() {
        let mut g = gate(&["staff"]);
        let note = args(r#"{"text": "hello"}"#);
        let mail = args(r#"{"to": "team@example.com", "text": "x"}"#);
        assert_eq!(g.check("note", &note), Decision::Allow);
        assert!(matches!(g.check("mail", &mail), Decision::Confirm(_)));
        g.mark_untrusted("https://example.org");
        assert!(
            matches!(g.check("note", &note), Decision::Confirm(m) if m.contains("example.org"))
        );
        g.taint_policy = TaintPolicy::Block;
        assert!(matches!(g.check("mail", &mail), Decision::Deny(_)));
        assert_eq!(
            g.check("search", &args(r#"{"query": "a"}"#)),
            Decision::Allow
        );
    }
}
