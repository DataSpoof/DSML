//! JSON-lines (one object per line) reader / writer built on the hardened core JSON parser.

use crate::frame::{Column, DataFrame};
use dsml_core::json::Json;
use dsml_core::{DsmlError, Result};
use std::collections::BTreeMap;
use std::io::{BufRead, Write};

/// Read JSON-lines into a DataFrame. Numbers become numeric columns; strings/bools
/// categorical; missing keys are missing values. Nested values are rejected.
pub fn read_jsonl<R: BufRead>(r: R, max_rows: usize) -> Result<DataFrame> {
    let mut rows: Vec<BTreeMap<String, Json>> = Vec::new();
    let mut keys: Vec<String> = Vec::new();
    for (i, line) in r.lines().enumerate() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        if rows.len() >= max_rows {
            return Err(DsmlError::resource(format!(
                "JSON-lines input exceeds {max_rows} rows"
            )));
        }
        let obj = Json::parse(&line)
            .map_err(|e| DsmlError::invalid(format!("JSON-lines row {}: {e}", i + 1)))?;
        let map = obj
            .as_object()
            .ok_or_else(|| {
                DsmlError::invalid(format!("JSON-lines row {} is not an object", i + 1))
            })?
            .clone();
        for k in map.keys() {
            if !keys.contains(k) {
                keys.push(k.clone());
            }
        }
        rows.push(map);
    }
    let mut df = DataFrame::new();
    for k in keys {
        let vals: Vec<Option<&Json>> = rows
            .iter()
            .map(|r| r.get(&k).filter(|v| !matches!(v, Json::Null)))
            .collect();
        let numeric = vals
            .iter()
            .all(|v| v.map(|v| matches!(v, Json::Number(_))).unwrap_or(true));
        let col = if numeric {
            Column::Numeric(
                vals.iter()
                    .map(|v| v.and_then(|v| v.as_f64()).unwrap_or(f64::NAN))
                    .collect(),
            )
        } else {
            Column::Categorical(
                vals.iter()
                    .map(|v| match v {
                        None => Ok(None),
                        Some(Json::String(s)) => Ok(Some(s.clone())),
                        Some(Json::Bool(b)) => Ok(Some(b.to_string())),
                        Some(Json::Number(n)) => Ok(Some(n.to_string())),
                        Some(_) => Err(DsmlError::invalid(format!(
                            "column '{k}': nested values are not supported"
                        ))),
                    })
                    .collect::<Result<_>>()?,
            )
        };
        df.add_column(k, col)?;
    }
    Ok(df)
}

/// Write a DataFrame as JSON-lines.
pub fn write_jsonl<W: Write>(df: &DataFrame, w: &mut W) -> Result<()> {
    for r in 0..df.nrows() {
        let mut o = Json::object();
        for (n, c) in df.names().iter().zip(df.columns()) {
            let v = match c {
                Column::Numeric(v) => {
                    if v[r].is_nan() {
                        Json::Null
                    } else {
                        Json::Number(v[r])
                    }
                }
                Column::Categorical(v) => v[r].clone().map(Json::String).unwrap_or(Json::Null),
            };
            o.insert(n.clone(), v);
        }
        writeln!(w, "{}", o.to_string_compact())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let s = "{\"a\":1,\"b\":\"x\"}\n{\"a\":2.5}\n\n{\"b\":\"y\",\"a\":null}\n";
        let df = read_jsonl(s.as_bytes(), 100).unwrap();
        assert_eq!(df.nrows(), 3);
        assert!(df.column("a").unwrap().as_numeric().unwrap()[2].is_nan());
        assert_eq!(df.column("b").unwrap().missing_count(), 1);
        let mut out = Vec::new();
        write_jsonl(&df, &mut out).unwrap();
        let back = read_jsonl(out.as_slice(), 100).unwrap();
        let mut out2 = Vec::new();
        write_jsonl(&back, &mut out2).unwrap();
        assert_eq!(out, out2);
        assert!(read_jsonl("{\"a\":[1]}\n{\"a\":\"s\"}".as_bytes(), 10).is_err());
    }
}
