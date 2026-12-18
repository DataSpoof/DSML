//! A minimal typed, column-oriented DataFrame with automatic type inference.

use dsml_core::{DsmlError, Matrix, Result};
use std::collections::BTreeMap;

/// A column: numeric (NaN = missing) or categorical (None = missing).
#[derive(Clone, Debug, PartialEq)]
pub enum Column {
    Numeric(Vec<f64>),
    Categorical(Vec<Option<String>>),
}

impl Column {
    pub fn len(&self) -> usize {
        match self {
            Column::Numeric(v) => v.len(),
            Column::Categorical(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn is_numeric(&self) -> bool {
        matches!(self, Column::Numeric(_))
    }
    pub fn missing_count(&self) -> usize {
        match self {
            Column::Numeric(v) => v.iter().filter(|x| x.is_nan()).count(),
            Column::Categorical(v) => v.iter().filter(|x| x.is_none()).count(),
        }
    }
    pub fn as_numeric(&self) -> Option<&[f64]> {
        match self {
            Column::Numeric(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_categorical(&self) -> Option<&[Option<String>]> {
        match self {
            Column::Categorical(v) => Some(v),
            _ => None,
        }
    }
    /// Number of distinct non-missing values.
    pub fn n_unique(&self) -> usize {
        match self {
            Column::Numeric(v) => {
                let mut s: Vec<u64> = v
                    .iter()
                    .filter(|x| !x.is_nan())
                    .map(|x| x.to_bits())
                    .collect();
                s.sort_unstable();
                s.dedup();
                s.len()
            }
            Column::Categorical(v) => {
                let mut s: Vec<&String> = v.iter().flatten().collect();
                s.sort();
                s.dedup();
                s.len()
            }
        }
    }
    fn select(&self, idx: &[usize]) -> Column {
        match self {
            Column::Numeric(v) => Column::Numeric(idx.iter().map(|&i| v[i]).collect()),
            Column::Categorical(v) => {
                Column::Categorical(idx.iter().map(|&i| v[i].clone()).collect())
            }
        }
    }
    /// Infer a column from raw string cells (empty / NA markers = missing).
    pub fn infer(cells: Vec<String>, na_values: &[&str]) -> Column {
        let is_na = |s: &str| s.is_empty() || na_values.iter().any(|n| n.eq_ignore_ascii_case(s));
        let numeric = cells
            .iter()
            .all(|c| is_na(c.trim()) || c.trim().parse::<f64>().is_ok());
        if numeric && cells.iter().any(|c| !is_na(c.trim())) {
            Column::Numeric(
                cells
                    .iter()
                    .map(|c| {
                        if is_na(c.trim()) {
                            f64::NAN
                        } else {
                            c.trim().parse().expect("checked")
                        }
                    })
                    .collect(),
            )
        } else {
            Column::Categorical(
                cells
                    .into_iter()
                    .map(|c| if is_na(c.trim()) { None } else { Some(c) })
                    .collect(),
            )
        }
    }
}

/// Ordered collection of equally long named columns.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DataFrame {
    names: Vec<String>,
    columns: Vec<Column>,
}

impl DataFrame {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn from_columns(cols: Vec<(String, Column)>) -> Result<Self> {
        let mut df = DataFrame::new();
        for (n, c) in cols {
            df.add_column(n, c)?;
        }
        Ok(df)
    }
    /// Build from a numeric matrix with generated or given names.
    pub fn from_matrix(m: &Matrix, names: Option<Vec<String>>) -> Result<Self> {
        let names = names.unwrap_or_else(|| (0..m.ncols()).map(|i| format!("x{i}")).collect());
        if names.len() != m.ncols() {
            return Err(DsmlError::shape(
                "DataFrame::from_matrix names",
                m.ncols(),
                names.len(),
            ));
        }
        DataFrame::from_columns(
            names
                .into_iter()
                .enumerate()
                .map(|(i, n)| (n, Column::Numeric(m.col(i))))
                .collect(),
        )
    }
    pub fn add_column(&mut self, name: impl Into<String>, col: Column) -> Result<()> {
        let name = name.into();
        if !self.columns.is_empty() && col.len() != self.nrows() {
            return Err(DsmlError::shape(
                format!("column '{name}' length"),
                self.nrows(),
                col.len(),
            ));
        }
        if self.names.contains(&name) {
            return Err(DsmlError::invalid(format!(
                "duplicate column name '{name}'"
            )));
        }
        self.names.push(name);
        self.columns.push(col);
        Ok(())
    }
    pub fn nrows(&self) -> usize {
        self.columns.first().map(|c| c.len()).unwrap_or(0)
    }
    pub fn ncols(&self) -> usize {
        self.columns.len()
    }
    pub fn names(&self) -> &[String] {
        &self.names
    }
    pub fn columns(&self) -> &[Column] {
        &self.columns
    }
    pub fn column(&self, name: &str) -> Result<&Column> {
        self.names
            .iter()
            .position(|n| n == name)
            .map(|i| &self.columns[i])
            .ok_or_else(|| {
                DsmlError::invalid(format!(
                    "no column named '{name}'; available: {:?}",
                    self.names
                ))
            })
    }
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }
    pub fn drop_column(&mut self, name: &str) -> Result<Column> {
        let i = self
            .column_index(name)
            .ok_or_else(|| DsmlError::invalid(format!("no column named '{name}'")))?;
        self.names.remove(i);
        Ok(self.columns.remove(i))
    }
    pub fn select_rows(&self, idx: &[usize]) -> DataFrame {
        DataFrame {
            names: self.names.clone(),
            columns: self.columns.iter().map(|c| c.select(idx)).collect(),
        }
    }
    pub fn head(&self, n: usize) -> DataFrame {
        self.select_rows(&(0..n.min(self.nrows())).collect::<Vec<_>>())
    }
    /// Append the rows of another frame with identical columns.
    pub fn concat(&mut self, other: &DataFrame) -> Result<()> {
        if self.ncols() == 0 {
            *self = other.clone();
            return Ok(());
        }
        if self.names != other.names {
            return Err(DsmlError::invalid("concat: column names differ"));
        }
        for (a, b) in self.columns.iter_mut().zip(&other.columns) {
            match (a, b) {
                (Column::Numeric(x), Column::Numeric(y)) => x.extend_from_slice(y),
                (Column::Categorical(x), Column::Categorical(y)) => x.extend_from_slice(y),
                (Column::Categorical(x), Column::Numeric(y)) => x.extend(y.iter().map(|v| {
                    if v.is_nan() {
                        None
                    } else {
                        Some(v.to_string())
                    }
                })),
                (a @ Column::Numeric(_), Column::Categorical(y)) => {
                    let mut x: Vec<Option<String>> = a
                        .as_numeric()
                        .expect("numeric")
                        .iter()
                        .map(|v| {
                            if v.is_nan() {
                                None
                            } else {
                                Some(v.to_string())
                            }
                        })
                        .collect();
                    x.extend_from_slice(y);
                    *a = Column::Categorical(x);
                }
            }
        }
        Ok(())
    }
    /// Numeric feature matrix from the named numeric columns (all numeric if None).
    pub fn to_matrix(&self, columns: Option<&[&str]>) -> Result<Matrix> {
        let idx: Vec<usize> = match columns {
            Some(c) => c
                .iter()
                .map(|n| {
                    self.column_index(n)
                        .ok_or_else(|| DsmlError::invalid(format!("no column named '{n}'")))
                })
                .collect::<Result<_>>()?,
            None => (0..self.ncols())
                .filter(|&i| self.columns[i].is_numeric())
                .collect(),
        };
        let cols: Vec<&[f64]> = idx
            .iter()
            .map(|&i| {
                self.columns[i].as_numeric().ok_or_else(|| {
                    DsmlError::invalid(format!(
                        "column '{}' is categorical; encode it first",
                        self.names[i]
                    ))
                })
            })
            .collect::<Result<_>>()?;
        let (n, d) = (self.nrows(), cols.len());
        let mut data = vec![0.0; n * d];
        if d > 0 {
            // row blocks in parallel: each block reads every column once, sequentially
            const ROWS: usize = 4096;
            dsml_core::parallel::par_chunks_mut(&mut data, ROWS * d, |b, chunk| {
                let r0 = b * ROWS;
                for (j, col) in cols.iter().enumerate() {
                    for (k, row) in chunk.chunks_exact_mut(d).enumerate() {
                        row[j] = col[r0 + k];
                    }
                }
            });
        }
        Matrix::from_vec(n, d, data)
    }
    /// Split off a target column: (features frame, target as f64 codes, class names if categorical).
    pub fn split_target(&self, target: &str) -> Result<(DataFrame, Vec<f64>, Option<Vec<String>>)> {
        let mut x = self.clone();
        let col = x.drop_column(target)?;
        match col {
            Column::Numeric(v) => Ok((x, v, None)),
            Column::Categorical(v) => {
                let mut classes: Vec<String> = v.iter().flatten().cloned().collect();
                classes.sort();
                classes.dedup();
                let y = v
                    .iter()
                    .map(|s| {
                        s.as_ref()
                            .map(|s| classes.binary_search(s).expect("present") as f64)
                            .unwrap_or(f64::NAN)
                    })
                    .collect();
                Ok((x, y, Some(classes)))
            }
        }
    }
    /// Per-column summary (name, kind, missing, unique, mean, std, min, max).
    pub fn describe(&self) -> String {
        let mut s = format!(
            "{:<20} {:>11} {:>8} {:>8} {:>12} {:>12} {:>12} {:>12}\n",
            "column", "type", "missing", "unique", "mean", "std", "min", "max"
        );
        for (n, c) in self.names.iter().zip(&self.columns) {
            match c {
                Column::Numeric(v) => {
                    let f: Vec<f64> = v.iter().cloned().filter(|x| !x.is_nan()).collect();
                    let d = if f.is_empty() {
                        None
                    } else {
                        Some(dsml_numerical::stats::describe(&f))
                    };
                    let (m, sd, lo, hi) = d.map(|d| (d.mean, d.std, d.min, d.max)).unwrap_or((
                        f64::NAN,
                        f64::NAN,
                        f64::NAN,
                        f64::NAN,
                    ));
                    s.push_str(&format!(
                        "{:<20} {:>11} {:>8} {:>8} {:>12.4} {:>12.4} {:>12.4} {:>12.4}\n",
                        n,
                        "numeric",
                        c.missing_count(),
                        c.n_unique(),
                        m,
                        sd,
                        lo,
                        hi
                    ));
                }
                Column::Categorical(_) => s.push_str(&format!(
                    "{:<20} {:>11} {:>8} {:>8}\n",
                    n,
                    "categorical",
                    c.missing_count(),
                    c.n_unique()
                )),
            }
        }
        s
    }
    /// Value counts of a categorical column.
    pub fn value_counts(&self, name: &str) -> Result<BTreeMap<String, usize>> {
        let mut m = BTreeMap::new();
        match self.column(name)? {
            Column::Categorical(v) => v
                .iter()
                .flatten()
                .for_each(|s| *m.entry(s.clone()).or_insert(0) += 1),
            Column::Numeric(v) => v
                .iter()
                .filter(|x| !x.is_nan())
                .for_each(|x| *m.entry(x.to_string()).or_insert(0) += 1),
        }
        Ok(m)
    }
}
