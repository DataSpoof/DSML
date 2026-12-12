//! Declarative schema validation for incoming data (training or inference).

use crate::frame::{Column, DataFrame};
use dsml_core::json::Json;
use dsml_core::{DsmlError, Result};

/// Constraint set for one column.
#[derive(Clone, Debug, PartialEq)]
pub struct ColumnRule {
    pub name: String,
    pub numeric: bool,
    pub nullable: bool,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub allowed: Option<Vec<String>>,
}

impl ColumnRule {
    pub fn numeric(name: &str) -> Self {
        ColumnRule {
            name: name.into(),
            numeric: true,
            nullable: true,
            min: None,
            max: None,
            allowed: None,
        }
    }
    pub fn categorical(name: &str) -> Self {
        ColumnRule {
            name: name.into(),
            numeric: false,
            nullable: true,
            min: None,
            max: None,
            allowed: None,
        }
    }
    pub fn range(mut self, min: f64, max: f64) -> Self {
        self.min = Some(min);
        self.max = Some(max);
        self
    }
    pub fn not_null(mut self) -> Self {
        self.nullable = false;
        self
    }
    pub fn allowed(mut self, v: &[&str]) -> Self {
        self.allowed = Some(v.iter().map(|s| s.to_string()).collect());
        self
    }
}

/// A dataset schema.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Schema {
    pub columns: Vec<ColumnRule>,
    /// Reject columns not mentioned in the schema.
    pub strict: bool,
}

impl Schema {
    pub fn new(columns: Vec<ColumnRule>) -> Self {
        Schema {
            columns,
            strict: false,
        }
    }
    /// Infer a permissive schema (types, observed ranges, categories ≤ 50) from data.
    pub fn infer(df: &DataFrame) -> Self {
        let columns = df
            .names()
            .iter()
            .zip(df.columns())
            .map(|(n, c)| match c {
                Column::Numeric(v) => {
                    let f: Vec<f64> = v.iter().cloned().filter(|x| !x.is_nan()).collect();
                    let r = ColumnRule::numeric(n);
                    let r = if f.is_empty() {
                        r
                    } else {
                        r.range(
                            f.iter().cloned().fold(f64::INFINITY, f64::min),
                            f.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
                        )
                    };
                    if c.missing_count() == 0 {
                        r.not_null()
                    } else {
                        r
                    }
                }
                Column::Categorical(v) => {
                    let mut r = ColumnRule::categorical(n);
                    if c.n_unique() <= 50 {
                        let mut a: Vec<String> = v.iter().flatten().cloned().collect();
                        a.sort();
                        a.dedup();
                        r.allowed = Some(a);
                    }
                    if c.missing_count() == 0 {
                        r.not_null()
                    } else {
                        r
                    }
                }
            })
            .collect();
        Schema {
            columns,
            strict: true,
        }
    }
    /// Validate; returns every violation (empty = valid).
    pub fn violations(&self, df: &DataFrame) -> Vec<String> {
        let mut v = Vec::new();
        for rule in &self.columns {
            let col = match df.column(&rule.name) {
                Ok(c) => c,
                Err(_) => {
                    v.push(format!("missing column '{}'", rule.name));
                    continue;
                }
            };
            if rule.numeric != col.is_numeric() {
                v.push(format!(
                    "column '{}' should be {}",
                    rule.name,
                    if rule.numeric {
                        "numeric"
                    } else {
                        "categorical"
                    }
                ));
                continue;
            }
            if !rule.nullable && col.missing_count() > 0 {
                v.push(format!(
                    "column '{}' has {} missing values but is not nullable",
                    rule.name,
                    col.missing_count()
                ));
            }
            match col {
                Column::Numeric(x) => {
                    let out = x
                        .iter()
                        .filter(|x| {
                            !x.is_nan()
                                && (rule.min.map(|m| **x < m).unwrap_or(false)
                                    || rule.max.map(|m| **x > m).unwrap_or(false))
                        })
                        .count();
                    if out > 0 {
                        v.push(format!(
                            "column '{}': {out} values outside [{:?}, {:?}]",
                            rule.name, rule.min, rule.max
                        ));
                    }
                    if x.iter().any(|x| x.is_infinite()) {
                        v.push(format!("column '{}' contains infinite values", rule.name));
                    }
                }
                Column::Categorical(x) => {
                    if let Some(a) = &rule.allowed {
                        let bad: Vec<&String> =
                            x.iter().flatten().filter(|s| !a.contains(s)).collect();
                        if !bad.is_empty() {
                            v.push(format!(
                                "column '{}': {} unseen categories (e.g. '{}')",
                                rule.name,
                                bad.len(),
                                bad[0]
                            ));
                        }
                    }
                }
            }
        }
        if self.strict {
            for n in df.names() {
                if !self.columns.iter().any(|r| &r.name == n) {
                    v.push(format!("unexpected column '{n}'"));
                }
            }
        }
        v
    }
    pub fn validate(&self, df: &DataFrame) -> Result<()> {
        let v = self.violations(df);
        if v.is_empty() {
            Ok(())
        } else {
            Err(DsmlError::invalid(format!(
                "schema validation failed:\n  - {}",
                v.join("\n  - ")
            )))
        }
    }
    pub fn to_json(&self) -> Json {
        Json::object().with("strict", self.strict).with(
            "columns",
            self.columns
                .iter()
                .map(|r| {
                    Json::object()
                        .with("name", r.name.as_str())
                        .with("numeric", r.numeric)
                        .with("nullable", r.nullable)
                        .with("min", r.min)
                        .with("max", r.max)
                        .with("allowed", r.allowed.clone())
                })
                .collect::<Vec<Json>>(),
        )
    }
    pub fn from_json(j: &Json) -> Result<Self> {
        let cols = j
            .req("columns")?
            .as_array()
            .ok_or_else(|| DsmlError::serialization("schema.columns must be an array"))?;
        let columns = cols
            .iter()
            .map(|c| {
                Ok(ColumnRule {
                    name: c.req_str("name")?.to_string(),
                    numeric: c.get("numeric").and_then(|v| v.as_bool()).unwrap_or(true),
                    nullable: c.get("nullable").and_then(|v| v.as_bool()).unwrap_or(true),
                    min: c.get("min").and_then(|v| v.as_f64()),
                    max: c.get("max").and_then(|v| v.as_f64()),
                    allowed: c.get("allowed").and_then(|v| v.as_array()).map(|a| {
                        a.iter()
                            .filter_map(|s| s.as_str().map(String::from))
                            .collect()
                    }),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Schema {
            columns,
            strict: j.get("strict").and_then(|v| v.as_bool()).unwrap_or(false),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{read_csv_str, CsvOptions};
    #[test]
    fn infer_validate_roundtrip() {
        let train = read_csv_str("age,city\n30,a\n40,b\n", &CsvOptions::default()).unwrap();
        let s = Schema::infer(&train);
        assert!(s.validate(&train).is_ok());
        let bad = read_csv_str("age,city,extra\n300,c,1\n", &CsvOptions::default()).unwrap();
        let v = s.violations(&bad);
        assert_eq!(v.len(), 3, "{v:?}");
        let back =
            Schema::from_json(&Json::parse(&s.to_json().to_string_compact()).unwrap()).unwrap();
        assert_eq!(back, s);
    }
}
