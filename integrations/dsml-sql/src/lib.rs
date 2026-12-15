//! Read query results into DSML [`DataFrame`]s and write predictions back.
//!
//! * **PostgreSQL** (and compatible: Amazon Redshift, AlloyDB, CockroachDB, Timescale) through
//!   the native protocol. Queries are parameterised, never string-built.
//! * **Snowflake** through the SQL API v2 with an OAuth or key-pair JWT bearer token.
//! * **BigQuery** through `jobs.query` with an OAuth access token
//!   (e.g. `gcloud auth print-access-token` or workload identity).
//!
//! Numeric SQL types become numeric columns (NULL → NaN); everything else becomes a
//! categorical column (NULL → missing). Results are capped at `max_rows`.

use dsml_core::{DsmlError, Result};
use dsml_data::{Column, DataFrame};
use serde_json::{json, Value};
use std::time::Duration;

fn err(e: impl std::fmt::Display) -> DsmlError {
    DsmlError::Io(format!("sql: {e}"))
}

/// Build a frame from column names, a "numeric?" flag per column and string cells.
fn frame(
    names: Vec<String>,
    numeric: Vec<bool>,
    rows: Vec<Vec<Option<String>>>,
) -> Result<DataFrame> {
    let mut cols = vec![];
    for (j, name) in names.into_iter().enumerate() {
        let cells = rows.iter().map(|r| r.get(j).cloned().flatten());
        cols.push((
            name,
            if numeric[j] {
                Column::Numeric(
                    cells
                        .map(|c| c.and_then(|s| s.parse::<f64>().ok()).unwrap_or(f64::NAN))
                        .collect(),
                )
            } else {
                Column::Categorical(cells.collect())
            },
        ));
    }
    DataFrame::from_columns(cols)
}

// ------------------------------------------------------------------ PostgreSQL

pub use postgres::{Client as PgClient, NoTls};

/// Connect to PostgreSQL (`postgres://user@host/db`). For TLS, build a `postgres::Client`
/// with a TLS connector (e.g. `postgres-native-tls`) and use [`pg_query`] directly.
pub fn pg_connect(url: &str) -> Result<PgClient> {
    PgClient::connect(url, NoTls).map_err(err)
}

/// Run a parameterised query (`$1`, `$2`, ... bound to `params`, all sent as text).
pub fn pg_query(
    client: &mut PgClient,
    sql: &str,
    params: &[&str],
    max_rows: usize,
) -> Result<DataFrame> {
    use postgres::types::Type;
    // cast text parameters server-side: `$1::int` in the SQL where needed
    let p: Vec<&(dyn postgres::types::ToSql + Sync)> = params
        .iter()
        .map(|s| s as &(dyn postgres::types::ToSql + Sync))
        .collect();
    let stmt = client.prepare(sql).map_err(err)?;
    let names: Vec<String> = stmt
        .columns()
        .iter()
        .map(|c| c.name().to_string())
        .collect();
    let numeric: Vec<bool> = stmt
        .columns()
        .iter()
        .map(|c| {
            matches!(
                *c.type_(),
                Type::INT2
                    | Type::INT4
                    | Type::INT8
                    | Type::FLOAT4
                    | Type::FLOAT8
                    | Type::NUMERIC
                    | Type::BOOL
                    | Type::OID
            )
        })
        .collect();
    let mut rows = vec![];
    use postgres::fallible_iterator::FallibleIterator;
    let mut it = client.query_raw(&stmt, p).map_err(err)?;
    while let Some(row) = it.next().map_err(err)? {
        if rows.len() >= max_rows {
            return Err(DsmlError::resource(format!(
                "query returned more than {max_rows} rows"
            )));
        }
        let mut cells = vec![];
        for (j, c) in stmt.columns().iter().enumerate() {
            let t = c.type_();
            let cell: Option<String> = match *t {
                Type::INT2 => row
                    .try_get::<_, Option<i16>>(j)
                    .map_err(err)?
                    .map(|v| v.to_string()),
                Type::INT4 => row
                    .try_get::<_, Option<i32>>(j)
                    .map_err(err)?
                    .map(|v| v.to_string()),
                Type::INT8 => row
                    .try_get::<_, Option<i64>>(j)
                    .map_err(err)?
                    .map(|v| v.to_string()),
                Type::OID => row
                    .try_get::<_, Option<u32>>(j)
                    .map_err(err)?
                    .map(|v| v.to_string()),
                Type::FLOAT4 => row
                    .try_get::<_, Option<f32>>(j)
                    .map_err(err)?
                    .map(|v| v.to_string()),
                Type::FLOAT8 => row
                    .try_get::<_, Option<f64>>(j)
                    .map_err(err)?
                    .map(|v| v.to_string()),
                Type::BOOL => row
                    .try_get::<_, Option<bool>>(j)
                    .map_err(err)?
                    .map(|v| u8::from(v).to_string()),
                // NUMERIC and everything else: ask the server for text via a cast in the query
                _ => row.try_get::<_, Option<String>>(j).ok().flatten(),
            };
            cells.push(cell);
        }
        rows.push(cells);
    }
    frame(names, numeric, rows)
}

/// Insert `(id, prediction)` pairs into `table(id_column, prediction_column)` in one
/// transaction. Identifiers must be plain names (validated); values are parameters.
pub fn pg_write_predictions(
    client: &mut PgClient,
    table: &str,
    id_col: &str,
    pred_col: &str,
    rows: &[(String, f64)],
) -> Result<u64> {
    for ident in [table, id_col, pred_col] {
        let ok = !ident.is_empty()
            && ident
                .split('.')
                .all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'));
        if !ok {
            return Err(DsmlError::invalid(format!(
                "invalid SQL identifier '{ident}'"
            )));
        }
    }
    let mut tx = client.transaction().map_err(err)?;
    let stmt = tx
        .prepare(&format!(
            "INSERT INTO {table} ({id_col}, {pred_col}) VALUES ($1, $2)"
        ))
        .map_err(err)?;
    let mut n = 0;
    for (id, p) in rows {
        n += tx.execute(&stmt, &[id, p]).map_err(err)?;
    }
    tx.commit().map_err(err)?;
    Ok(n)
}

// ------------------------------------------------------------------ Snowflake

/// Snowflake SQL API v2 client.
pub struct Snowflake {
    account_url: String,
    token: String,
    token_type: &'static str,
    agent: ureq::Agent,
}

impl Snowflake {
    /// `account_url` like `https://<account>.snowflakecomputing.com`; `token` an OAuth token
    /// (`key_pair_jwt = false`) or a key-pair JWT (`true`).
    pub fn new(account_url: &str, token: &str, key_pair_jwt: bool) -> Result<Self> {
        if !account_url.starts_with("https://") {
            return Err(DsmlError::security("Snowflake URLs must use https"));
        }
        Ok(Snowflake {
            account_url: account_url.trim_end_matches('/').to_string(),
            token: token.to_string(),
            token_type: if key_pair_jwt { "KEYPAIR_JWT" } else { "OAUTH" },
            agent: ureq::AgentBuilder::new()
                .timeout(Duration::from_secs(120))
                .build(),
        })
    }

    /// Run a statement with `?` bindings (sent as TEXT).
    pub fn query(
        &self,
        sql: &str,
        binds: &[&str],
        warehouse: Option<&str>,
        max_rows: usize,
    ) -> Result<DataFrame> {
        let mut b = serde_json::Map::new();
        for (i, v) in binds.iter().enumerate() {
            b.insert((i + 1).to_string(), json!({"type": "TEXT", "value": v}));
        }
        let mut body = json!({"statement": sql, "timeout": 110, "bindings": b});
        if let Some(w) = warehouse {
            body["warehouse"] = w.into();
        }
        let v: Value = self
            .agent
            .post(&format!("{}/api/v2/statements", self.account_url))
            .set("Authorization", &format!("Bearer {}", self.token))
            .set("X-Snowflake-Authorization-Token-Type", self.token_type)
            .set("Accept", "application/json")
            .send_json(body)
            .map_err(err)?
            .into_json()
            .map_err(err)?;
        snowflake_frame(&v, max_rows)
    }
}

/// Parse a SQL API v2 result (first partition).
pub fn snowflake_frame(v: &Value, max_rows: usize) -> Result<DataFrame> {
    let types = v["resultSetMetaData"]["rowType"]
        .as_array()
        .ok_or_else(|| err("no rowType in the Snowflake response"))?;
    let names = types
        .iter()
        .map(|t| t["name"].as_str().unwrap_or("").to_string())
        .collect();
    let numeric = types
        .iter()
        .map(|t| {
            matches!(
                t["type"]
                    .as_str()
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .as_str(),
                "fixed" | "real" | "float" | "double" | "number" | "boolean"
            )
        })
        .collect();
    let data = v["data"].as_array().cloned().unwrap_or_default();
    if data.len() > max_rows {
        return Err(DsmlError::resource(format!(
            "query returned more than {max_rows} rows"
        )));
    }
    let rows = data
        .iter()
        .map(|r| {
            r.as_array()
                .map(|c| {
                    c.iter()
                        .map(|x| {
                            x.as_str().map(|s| {
                                if s == "true" {
                                    "1".into()
                                } else if s == "false" {
                                    "0".into()
                                } else {
                                    s.to_string()
                                }
                            })
                        })
                        .collect()
                })
                .unwrap_or_default()
        })
        .collect();
    frame(names, numeric, rows)
}

// ------------------------------------------------------------------ BigQuery

/// BigQuery REST client.
pub struct BigQuery {
    project: String,
    token: String,
    agent: ureq::Agent,
}

impl BigQuery {
    pub fn new(project: &str, access_token: &str) -> Self {
        BigQuery {
            project: project.to_string(),
            token: access_token.to_string(),
            agent: ureq::AgentBuilder::new()
                .timeout(Duration::from_secs(120))
                .build(),
        }
    }

    /// Standard-SQL query with named `@params` (all STRING).
    pub fn query(&self, sql: &str, params: &[(&str, &str)], max_rows: usize) -> Result<DataFrame> {
        let qp: Vec<Value> = params
            .iter()
            .map(|(k, v)| json!({"name": k, "parameterType": {"type": "STRING"}, "parameterValue": {"value": v}}))
            .collect();
        let v: Value = self
            .agent
            .post(&format!("https://bigquery.googleapis.com/bigquery/v2/projects/{}/queries", self.project))
            .set("Authorization", &format!("Bearer {}", self.token))
            .send_json(json!({"query": sql, "useLegacySql": false, "parameterMode": "NAMED", "queryParameters": qp, "maxResults": max_rows + 1, "timeoutMs": 110000}))
            .map_err(err)?
            .into_json()
            .map_err(err)?;
        bigquery_frame(&v, max_rows)
    }
}

/// Parse a `jobs.query` response.
pub fn bigquery_frame(v: &Value, max_rows: usize) -> Result<DataFrame> {
    if v["jobComplete"] == false {
        return Err(err(
            "the BigQuery job did not finish in time; poll getQueryResults",
        ));
    }
    let fields = v["schema"]["fields"]
        .as_array()
        .ok_or_else(|| err("no schema in the BigQuery response"))?;
    let names = fields
        .iter()
        .map(|f| f["name"].as_str().unwrap_or("").to_string())
        .collect();
    let numeric = fields
        .iter()
        .map(|f| {
            matches!(
                f["type"].as_str().unwrap_or(""),
                "INTEGER"
                    | "INT64"
                    | "FLOAT"
                    | "FLOAT64"
                    | "NUMERIC"
                    | "BIGNUMERIC"
                    | "BOOLEAN"
                    | "BOOL"
            )
        })
        .collect();
    let rows = v["rows"].as_array().cloned().unwrap_or_default();
    if rows.len() > max_rows {
        return Err(DsmlError::resource(format!(
            "query returned more than {max_rows} rows"
        )));
    }
    let rows = rows
        .iter()
        .map(|r| {
            r["f"]
                .as_array()
                .map(|c| {
                    c.iter()
                        .map(|x| {
                            x["v"].as_str().map(|s| {
                                if s == "true" {
                                    "1".into()
                                } else if s == "false" {
                                    "0".into()
                                } else {
                                    s.to_string()
                                }
                            })
                        })
                        .collect()
                })
                .unwrap_or_default()
        })
        .collect();
    frame(names, numeric, rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_snowflake_and_bigquery_results() {
        let sf = json!({"resultSetMetaData": {"rowType": [{"name": "AGE", "type": "fixed"}, {"name": "CITY", "type": "text"}, {"name": "VIP", "type": "boolean"}]},
                        "data": [["31", "Pune", "true"], [null, null, "false"]]});
        let df = snowflake_frame(&sf, 10).unwrap();
        assert_eq!(df.names(), &["AGE", "CITY", "VIP"]);
        let Column::Numeric(age) = df.column("AGE").unwrap() else {
            panic!()
        };
        assert!(age[0] == 31.0 && age[1].is_nan());
        let Column::Numeric(vip) = df.column("VIP").unwrap() else {
            panic!()
        };
        assert_eq!(vip, &vec![1.0, 0.0]);
        let Column::Categorical(city) = df.column("CITY").unwrap() else {
            panic!()
        };
        assert_eq!(city, &vec![Some("Pune".to_string()), None]);
        assert!(snowflake_frame(&sf, 1).is_err(), "row cap");
        let bq = json!({"jobComplete": true, "schema": {"fields": [{"name": "x", "type": "FLOAT"}, {"name": "s", "type": "STRING"}]},
                        "rows": [{"f": [{"v": "1.5"}, {"v": "a"}]}, {"f": [{"v": null}, {"v": "b"}]}]});
        let df = bigquery_frame(&bq, 10).unwrap();
        assert_eq!(df.nrows(), 2);
        assert!(bigquery_frame(&json!({"jobComplete": false}), 10).is_err());
        assert!(Snowflake::new("http://x.snowflakecomputing.com", "t", false).is_err());
    }

    /// Runs only when `DSML_PG_URL` points at a disposable PostgreSQL database (CI service).
    #[test]
    fn postgres_round_trip_when_configured() {
        let Some(url) = std::env::var("DSML_PG_URL").ok().filter(|u| !u.is_empty()) else {
            return;
        };
        let mut c = pg_connect(&url).unwrap();
        c.batch_execute("DROP TABLE IF EXISTS dsml_t; CREATE TABLE dsml_t (id text, x float8, n int4, label text, p float8)").unwrap();
        c.execute("INSERT INTO dsml_t (id, x, n, label) VALUES ('a', 1.5, 2, 'red'), ('b', NULL, 3, NULL)", &[]).unwrap();
        let df = pg_query(
            &mut c,
            "SELECT x, n, label FROM dsml_t WHERE id <> $1 ORDER BY n",
            &["zzz"],
            100,
        )
        .unwrap();
        assert_eq!(df.nrows(), 2);
        let Column::Numeric(x) = df.column("x").unwrap() else {
            panic!()
        };
        assert!(x[0] == 1.5 && x[1].is_nan());
        assert!(
            pg_query(&mut c, "SELECT x FROM dsml_t", &[], 1).is_err(),
            "row cap"
        );
        assert!(pg_write_predictions(&mut c, "dsml_t; DROP TABLE x", "id", "p", &[]).is_err());
        assert_eq!(
            pg_write_predictions(&mut c, "dsml_t", "id", "p", &[("c".into(), 0.7)]).unwrap(),
            1
        );
    }
}
