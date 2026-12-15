//! Out-of-core training: fit `partial_fit` models on CSV or Parquet files larger than memory.
//!
//! The file is read in bounded batches (CSV chunks or Parquet row groups, re-split to
//! `batch_rows`), and each batch is handed to [`Estimator::partial_fit`]. Memory use is about
//! one batch, whatever the file size. Models that support this: `SGDClassifier`,
//! `SGDRegressor`, `GaussianNB`, `MultinomialNB`, `BernoulliNB`, `ComplementNB` and the other
//! estimators that implement `partial_fit`.
//!
//! **Data-parallel training across machines.** Give each machine a `shard = (rank, world)`:
//! machine `rank` trains on every `world`-th batch. Combine the resulting models with
//! [`dsml_distributed::net::TcpRing`] (an authenticated ring all-reduce over TCP), for example
//! by averaging the saved coefficient tensors, or use the elastic coordinator in
//! `dsml_distributed::elastic` for synchronous SGD.
//!
//! **Classifiers.** DSML classifiers fix their class set on the first `partial_fit` call. When
//! the first batch lacks a class, a light first pass reads only the target column to find one
//! example of every class, and those rows are added to the first batch (at most one per class).

use dsml_core::{DsmlError, Estimator, Matrix, Result};
use dsml_data::{CsvOptions, DataFrame};
use std::path::{Path, PathBuf};

/// Where the training data comes from.
#[derive(Clone, Debug)]
pub enum Source {
    Csv(PathBuf),
    Parquet(PathBuf),
}

impl Source {
    /// Pick the reader by file extension (`.parquet`/`.pq`, anything else is CSV).
    pub fn from_path(p: impl AsRef<Path>) -> Source {
        let p = p.as_ref().to_path_buf();
        match p
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("parquet") | Some("pq") => Source::Parquet(p),
            _ => Source::Csv(p),
        }
    }

    /// Iterate over frames of at most `rows` rows.
    pub fn batches(&self, rows: usize) -> Result<Box<dyn Iterator<Item = Result<DataFrame>>>> {
        let rows = rows.max(1);
        Ok(match self {
            Source::Csv(p) => Box::new(dsml_data::CsvChunks::open(p, CsvOptions::default(), rows)?),
            Source::Parquet(p) => {
                let groups = dsml_data::ParquetRowGroups::open(p)?;
                Box::new(
                    groups.flat_map(move |g| -> Box<dyn Iterator<Item = Result<DataFrame>>> {
                        match g {
                            Err(e) => Box::new(std::iter::once(Err(e))),
                            Ok(df) => {
                                let n = df.nrows();
                                Box::new((0..n.div_ceil(rows)).map(move |k| {
                                    let idx: Vec<usize> =
                                        (k * rows..((k + 1) * rows).min(n)).collect();
                                    Ok(df.select_rows(&idx))
                                }))
                            }
                        }
                    }),
                )
            }
        })
    }
}

/// Settings for [`fit_stream`].
#[derive(Clone, Debug)]
pub struct StreamConfig {
    pub target: String,
    /// Feature columns (default: every numeric column except the target, from the first batch).
    pub features: Option<Vec<String>>,
    pub batch_rows: usize,
    pub epochs: usize,
    /// `(rank, world)`: train only on batches `b` with `b % world == rank`.
    pub shard: Option<(usize, usize)>,
}

impl StreamConfig {
    pub fn new(target: &str) -> Self {
        StreamConfig {
            target: target.to_string(),
            features: None,
            batch_rows: 10_000,
            epochs: 1,
            shard: None,
        }
    }
}

/// What [`fit_stream`] did.
#[derive(Clone, Debug, PartialEq)]
pub struct StreamReport {
    pub features: Vec<String>,
    pub batches: usize,
    pub rows: usize,
    pub epochs: usize,
    /// Rows added to the first batch so it contains every class.
    pub class_seed_rows: usize,
}

fn numeric_target(df: &DataFrame, target: &str) -> Result<Vec<f64>> {
    match df.column(target)? {
        dsml_data::Column::Numeric(v) => Ok(v.clone()),
        dsml_data::Column::Categorical(_) => Err(DsmlError::invalid(format!(
            "streaming training needs a numeric target; encode '{target}' as numbers first"
        ))),
    }
}

/// Train `model` with `partial_fit` over `source` without loading it into memory.
pub fn fit_stream(
    model: &mut dyn Estimator,
    source: &Source,
    cfg: &StreamConfig,
) -> Result<StreamReport> {
    if let Some((rank, world)) = cfg.shard {
        if world == 0 || rank >= world {
            return Err(DsmlError::invalid(format!("bad shard {rank}/{world}")));
        }
    }
    let mut features = cfg.features.clone();
    // classifiers: one example per class, found by a light first pass
    let mut class_seed: Option<(Matrix, Vec<f64>)> = None;
    if model.is_classifier() {
        let mut seen = std::collections::BTreeMap::<u64, (Vec<f64>, f64)>::new();
        for b in source.batches(cfg.batch_rows)? {
            let df = b?;
            let names = resolve_features(&mut features, &df, &cfg.target)?;
            let y = numeric_target(&df, &cfg.target)?;
            let x = df.to_matrix(Some(&names.iter().map(String::as_str).collect::<Vec<_>>()))?;
            for (r, v) in y.iter().enumerate() {
                if v.is_finite() {
                    seen.entry(v.to_bits())
                        .or_insert_with(|| (x.row(r).to_vec(), *v));
                }
            }
        }
        if seen.is_empty() {
            return Err(DsmlError::invalid("no labelled rows in the data"));
        }
        let rows: Vec<Vec<f64>> = seen.values().map(|v| v.0.clone()).collect();
        let ys: Vec<f64> = seen.values().map(|v| v.1).collect();
        class_seed = Some((Matrix::from_rows(rows)?, ys));
    }
    let mut report = StreamReport {
        features: vec![],
        batches: 0,
        rows: 0,
        epochs: cfg.epochs.max(1),
        class_seed_rows: 0,
    };
    for _ in 0..cfg.epochs.max(1) {
        for (b, frame) in source.batches(cfg.batch_rows)?.enumerate() {
            if let Some((rank, world)) = cfg.shard {
                if b % world != rank {
                    continue;
                }
            }
            let df = frame?;
            let names = resolve_features(&mut features, &df, &cfg.target)?;
            let mut y = numeric_target(&df, &cfg.target)?;
            let mut x =
                df.to_matrix(Some(&names.iter().map(String::as_str).collect::<Vec<_>>()))?;
            let keep: Vec<usize> = (0..y.len()).filter(|&i| y[i].is_finite()).collect();
            if keep.len() < y.len() {
                x = Matrix::from_fn(keep.len(), x.ncols(), |i, j| x.get(keep[i], j));
                y = keep.iter().map(|&i| y[i]).collect();
            }
            if let Some((sx, sy)) = class_seed.take() {
                // first call: make sure every class is present
                let mut rows: Vec<Vec<f64>> = (0..x.nrows()).map(|r| x.row(r).to_vec()).collect();
                for (r, v) in sy.iter().enumerate() {
                    if !y.contains(v) {
                        rows.push(sx.row(r).to_vec());
                        y.push(*v);
                        report.class_seed_rows += 1;
                    }
                }
                x = Matrix::from_rows(rows)?;
            }
            if y.is_empty() {
                continue;
            }
            model.partial_fit(&x, &y)?;
            report.batches += 1;
            report.rows += y.len();
        }
    }
    if report.batches == 0 {
        return Err(DsmlError::invalid(
            "no training batches (empty file, or the shard received none)",
        ));
    }
    report.features = features.unwrap_or_default();
    Ok(report)
}

fn resolve_features(
    features: &mut Option<Vec<String>>,
    df: &DataFrame,
    target: &str,
) -> Result<Vec<String>> {
    if features.is_none() {
        let names: Vec<String> = df
            .names()
            .iter()
            .zip(df.columns())
            .filter(|(n, c)| c.is_numeric() && n.as_str() != target)
            .map(|(n, _)| n.clone())
            .collect();
        if names.is_empty() {
            return Err(DsmlError::invalid("no numeric feature columns"));
        }
        *features = Some(names);
    }
    Ok(features.clone().unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Params;
    use dsml_data::Column;

    fn data(n: usize) -> DataFrame {
        // class 2 appears only near the end, so the first batch lacks it
        let a: Vec<f64> = (0..n).map(|i| ((i * 37) % 101) as f64 / 10.0).collect();
        let b: Vec<f64> = (0..n).map(|i| ((i * 53) % 97) as f64 / 10.0).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| {
                if i > n - 200 && a[i] > 7.0 {
                    2.0
                } else if a[i] + b[i] > 10.0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        DataFrame::from_columns(vec![
            ("a".into(), Column::Numeric(a)),
            ("b".into(), Column::Numeric(b)),
            ("y".into(), Column::Numeric(y)),
        ])
        .unwrap()
    }

    #[test]
    fn streams_csv_and_parquet_in_bounded_batches() {
        let dir = std::env::temp_dir().join(format!("dsml-stream-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let df = data(3000);
        let csv = dir.join("d.csv");
        let mut f = std::fs::File::create(&csv).unwrap();
        dsml_data::write_csv(&df, &mut f).unwrap();
        drop(f);
        let pq = dir.join("d.parquet");
        std::fs::write(
            &pq,
            dsml_data::write_parquet_grouped(&df, dsml_data::ParquetCodec::Snappy, 700).unwrap(),
        )
        .unwrap();
        for src in [Source::from_path(&csv), Source::from_path(&pq)] {
            let mut cfg = StreamConfig::new("y");
            cfg.batch_rows = 256;
            cfg.epochs = 3;
            let mut m = crate::make_estimator("GaussianNB", &Params::new()).unwrap();
            let r = fit_stream(m.as_mut(), &src, &cfg).unwrap();
            assert_eq!(r.features, vec!["a", "b"]);
            assert_eq!(r.rows, 3 * 3000 + r.class_seed_rows);
            assert!(
                r.class_seed_rows >= 1,
                "class 2 must be seeded into the first batch"
            );
            let x = df.to_matrix(Some(&["a", "b"])).unwrap();
            let y = numeric_target(&df, "y").unwrap();
            let p = m.predict(&x).unwrap();
            let acc = p.iter().zip(&y).filter(|(a, b)| a == b).count() as f64 / y.len() as f64;
            assert!(acc > 0.8, "{acc}");
            // sharding: two workers see disjoint batches that together cover the data once
            let mut rows = 0;
            for rank in 0..2 {
                let mut cfg = StreamConfig::new("y");
                cfg.batch_rows = 500;
                cfg.shard = Some((rank, 2));
                let mut m = crate::make_estimator("SGDRegressor", &Params::new()).unwrap();
                let r = fit_stream(m.as_mut(), &src, &cfg).unwrap();
                assert!(r.batches >= 2);
                rows += r.rows;
            }
            assert_eq!(rows, 3000);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
