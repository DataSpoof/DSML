//! `mlpilot.yaml` support.
//!
//! MLPilot selects its execution backend from a YAML file. DSML ships a dependency-free parser
//! for the YAML subset these files use — nested block mappings, block sequences (`- item`),
//! inline flow sequences (`[a, b]`), scalars (strings, numbers, booleans, null) and `#` comments.
//! Anchors, tags, multi-document streams and block scalars are rejected rather than guessed at.
//!
//! ```yaml
//! project: churn
//! backend: dsml            # dsml | sklearn
//! task: classification     # classification | regression | auto
//! data:
//!   path: data/train.csv
//!   target: churned
//! model:
//!   name: RandomForestClassifier
//!   params:
//!     n_estimators: 200
//!     max_depth: 8
//! evaluation:
//!   cv_folds: 5
//!   scoring: f1
//! output:
//!   model_path: artifacts/model.dsmf
//!   sign: true             # requires DSML_SIGNING_KEY (≥ 32 bytes) in the environment
//! ```

use dsml_core::json::Json;
use dsml_core::{DsmlError, ParamValue, Params, Result};
use std::collections::BTreeMap;

const MAX_BYTES: usize = 1 << 20;
const MAX_DEPTH: usize = 32;

fn scalar(raw: &str) -> Json {
    let s = raw.trim();
    if (s.starts_with('"') && s.ends_with('"') && s.len() >= 2)
        || (s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2)
    {
        return Json::String(s[1..s.len() - 1].to_string());
    }
    match s {
        "" | "~" | "null" | "Null" | "NULL" => Json::Null,
        "true" | "True" | "TRUE" | "yes" | "on" => Json::Bool(true),
        "false" | "False" | "FALSE" | "no" | "off" => Json::Bool(false),
        _ => s
            .parse::<f64>()
            .map(Json::Number)
            .unwrap_or_else(|_| Json::String(s.to_string())),
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_s = false;
    let mut in_d = false;
    for (i, c) in line.char_indices() {
        match c {
            '\'' if !in_d => in_s = !in_s,
            '"' if !in_s => in_d = !in_d,
            '#' if !in_s && !in_d && (i == 0 || line[..i].ends_with(' ')) => return &line[..i],
            _ => {}
        }
    }
    line
}

fn value(raw: &str) -> Result<Json> {
    let s = raw.trim();
    if s.starts_with('[') {
        if !s.ends_with(']') {
            return Err(DsmlError::invalid("unterminated flow sequence"));
        }
        let inner = &s[1..s.len() - 1];
        return Ok(Json::Array(if inner.trim().is_empty() {
            vec![]
        } else {
            inner.split(',').map(scalar).collect()
        }));
    }
    if s.starts_with('{')
        || s.starts_with('&')
        || s.starts_with('*')
        || s.starts_with('!')
        || s.starts_with('|')
        || s.starts_with('>')
    {
        return Err(DsmlError::unsupported(format!(
            "YAML feature not supported in mlpilot.yaml: '{s}'"
        )));
    }
    Ok(scalar(s))
}

struct Line {
    indent: usize,
    text: String,
    no: usize,
}

/// Parse the supported YAML subset into JSON.
pub fn parse_yaml(src: &str) -> Result<Json> {
    if src.len() > MAX_BYTES {
        return Err(DsmlError::resource("YAML file exceeds 1 MiB"));
    }
    let mut lines = vec![];
    for (i, l) in src.lines().enumerate() {
        if l.contains('\t')
            && l.trim_start().len() != l.len()
            && l[..l.len() - l.trim_start().len()].contains('\t')
        {
            return Err(DsmlError::invalid(format!(
                "line {}: tabs are not allowed for indentation",
                i + 1
            )));
        }
        let t = strip_comment(l).trim_end();
        if t.trim().is_empty() {
            continue;
        }
        if t.trim() == "---" || t.trim() == "..." {
            if lines.is_empty() {
                continue;
            }
            return Err(DsmlError::unsupported("multi-document YAML"));
        }
        lines.push(Line {
            indent: t.len() - t.trim_start().len(),
            text: t.trim_start().to_string(),
            no: i + 1,
        });
    }
    let mut pos = 0;
    let v = block(&lines, &mut pos, 0, 0)?;
    if pos != lines.len() {
        return Err(DsmlError::invalid(format!(
            "line {}: unexpected indentation",
            lines[pos].no
        )));
    }
    Ok(v)
}

fn block(lines: &[Line], pos: &mut usize, indent: usize, depth: usize) -> Result<Json> {
    if depth > MAX_DEPTH {
        return Err(DsmlError::resource("YAML nesting too deep"));
    }
    if *pos >= lines.len() {
        return Ok(Json::Null);
    }
    if lines[*pos].text.starts_with("- ") || lines[*pos].text == "-" {
        let mut arr = vec![];
        while *pos < lines.len()
            && lines[*pos].indent == indent
            && (lines[*pos].text.starts_with("- ") || lines[*pos].text == "-")
        {
            let rest = lines[*pos].text[1..].trim().to_string();
            *pos += 1;
            if rest.is_empty() {
                let child = if *pos < lines.len() && lines[*pos].indent > indent {
                    block(lines, pos, lines[*pos].indent, depth + 1)?
                } else {
                    Json::Null
                };
                arr.push(child);
            } else if rest.contains(": ") || rest.ends_with(':') {
                return Err(DsmlError::unsupported(format!(
                    "line {}: mappings inside sequence items are not supported",
                    lines[*pos - 1].no
                )));
            } else {
                arr.push(value(&rest)?);
            }
        }
        return Ok(Json::Array(arr));
    }
    let mut map = BTreeMap::new();
    while *pos < lines.len() && lines[*pos].indent == indent {
        let l = &lines[*pos];
        let (k, v) = match l.text.find(": ") {
            Some(i) => (&l.text[..i], Some(&l.text[i + 2..])),
            None if l.text.ends_with(':') => (&l.text[..l.text.len() - 1], None),
            None => {
                return Err(DsmlError::invalid(format!(
                    "line {}: expected 'key: value'",
                    l.no
                )))
            }
        };
        let key = match scalar(k) {
            Json::String(s) => s,
            other => other.to_string_compact(),
        };
        if map.contains_key(&key) {
            return Err(DsmlError::invalid(format!(
                "line {}: duplicate key '{key}'",
                l.no
            )));
        }
        *pos += 1;
        let val = match v {
            Some(v) if !v.trim().is_empty() => value(v)?,
            _ => {
                if *pos < lines.len() && lines[*pos].indent > indent {
                    block(lines, pos, lines[*pos].indent, depth + 1)?
                } else {
                    Json::Null
                }
            }
        };
        map.insert(key, val);
    }
    if *pos < lines.len() && lines[*pos].indent > indent {
        return Err(DsmlError::invalid(format!(
            "line {}: unexpected indentation",
            lines[*pos].no
        )));
    }
    Ok(Json::Object(map))
}

/// Execution backend requested in `mlpilot.yaml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Dsml,
    Sklearn,
}

/// Typed view of an `mlpilot.yaml` file.
#[derive(Clone, Debug)]
pub struct MlPilotConfig {
    pub project: String,
    pub backend: BackendKind,
    pub task: String,
    pub data_path: String,
    pub target: String,
    pub model: String,
    pub params: Params,
    pub cv_folds: usize,
    pub scoring: Option<String>,
    pub model_path: Option<String>,
    pub sign: bool,
}

fn to_param(v: &Json) -> Result<ParamValue> {
    Ok(match v {
        Json::Null => ParamValue::None,
        Json::Bool(b) => ParamValue::Bool(*b),
        Json::Number(n) if n.fract() == 0.0 && n.abs() < 9e15 => ParamValue::Int(*n as i64),
        Json::Number(n) => ParamValue::Float(*n),
        Json::String(s) => ParamValue::Str(s.clone()),
        _ => return Err(DsmlError::invalid("model params must be scalars")),
    })
}

impl MlPilotConfig {
    pub fn from_yaml(src: &str) -> Result<Self> {
        let j = parse_yaml(src)?;
        let get = |path: &[&str]| -> Option<&Json> {
            let mut cur = &j;
            for p in path {
                cur = cur.get(p)?;
            }
            Some(cur)
        };
        let s = |path: &[&str]| get(path).and_then(|v| v.as_str()).map(String::from);
        let backend = match s(&["backend"])
            .unwrap_or_else(|| "dsml".into())
            .to_lowercase()
            .as_str()
        {
            "dsml" | "rust" => BackendKind::Dsml,
            "sklearn" | "scikit-learn" => BackendKind::Sklearn,
            other => {
                return Err(DsmlError::invalid(format!(
                    "unknown backend '{other}' (expected dsml or sklearn)"
                )))
            }
        };
        let mut params = Params::new();
        if let Some(Json::Object(m)) = get(&["model", "params"]) {
            for (k, v) in m {
                params.insert(k.clone(), to_param(v)?);
            }
        }
        Ok(MlPilotConfig {
            project: s(&["project"]).unwrap_or_else(|| "mlpilot".into()),
            backend,
            task: s(&["task"]).unwrap_or_else(|| "auto".into()),
            data_path: s(&["data", "path"])
                .ok_or_else(|| DsmlError::invalid("mlpilot.yaml: data.path is required"))?,
            target: s(&["data", "target"])
                .ok_or_else(|| DsmlError::invalid("mlpilot.yaml: data.target is required"))?,
            model: s(&["model", "name"]).unwrap_or_else(|| "AutoML".into()),
            params,
            cv_folds: get(&["evaluation", "cv_folds"])
                .and_then(|v| v.as_f64())
                .map(|v| v as usize)
                .unwrap_or(5),
            scoring: s(&["evaluation", "scoring"]),
            model_path: s(&["output", "model_path"]),
            sign: get(&["output", "sign"])
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const SAMPLE: &str = "# MLPilot\nproject: churn\nbackend: dsml   # or sklearn\ntask: classification\ndata:\n  path: \"data/train.csv\"\n  target: churned\nmodel:\n  name: RandomForestClassifier\n  params:\n    n_estimators: 200\n    max_features: sqrt\n    bootstrap: true\nevaluation:\n  cv_folds: 3\n  scoring: f1\n  extra: [a, 2, true]\noutput:\n  model_path: out/model.dsmf\n  sign: yes\n";
    #[test]
    fn parses_mlpilot_yaml() {
        let c = MlPilotConfig::from_yaml(SAMPLE).unwrap();
        assert_eq!(c.backend, BackendKind::Dsml);
        assert_eq!(
            (c.data_path.as_str(), c.target.as_str(), c.cv_folds),
            ("data/train.csv", "churned", 3)
        );
        assert_eq!(c.params["n_estimators"], ParamValue::Int(200));
        assert_eq!(c.params["max_features"], ParamValue::Str("sqrt".into()));
        assert!(c.sign);
        let j = parse_yaml(SAMPLE).unwrap();
        assert_eq!(
            j.get("evaluation")
                .unwrap()
                .get("extra")
                .unwrap()
                .as_array()
                .unwrap()
                .len(),
            3
        );
    }
    #[test]
    fn rejects_unsupported_and_malformed() {
        assert!(parse_yaml("a: &x 1").is_err());
        assert!(parse_yaml("a: 1\na: 2").is_err());
        assert!(parse_yaml("a:\n  b: 1\n c: 2").is_err());
        assert!(parse_yaml("a: |\n  text").is_err());
        assert!(
            MlPilotConfig::from_yaml("backend: tensorflow\ndata:\n  path: x\n  target: y").is_err()
        );
        assert!(MlPilotConfig::from_yaml("backend: dsml").is_err());
        let list = parse_yaml("xs:\n  - 1\n  - two\n").unwrap();
        assert_eq!(list.get("xs").unwrap().as_array().unwrap().len(), 2);
    }
}
