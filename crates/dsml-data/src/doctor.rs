//! Dataset Doctor: one call that inspects a dataset and explains its problems with
//! concrete remedies — missing values, constant / ID-like columns, duplicates,
//! class imbalance, skew, outliers, high cardinality, correlated features,
//! mixed-type text columns and target leakage.

use crate::frame::{Column, DataFrame};
use crate::leakage;
use dsml_numerical::stats;
use std::collections::HashSet;

/// Issue severity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Info,
    Warning,
    Critical,
}

/// A detected issue.
#[derive(Clone, Debug)]
pub struct Issue {
    pub severity: Severity,
    pub column: Option<String>,
    pub code: &'static str,
    pub message: String,
    pub remedy: String,
}

/// The report.
#[derive(Clone, Debug)]
pub struct DoctorReport {
    pub n_rows: usize,
    pub n_cols: usize,
    pub issues: Vec<Issue>,
    /// 0–100 data-quality score.
    pub quality_score: f64,
}

impl DoctorReport {
    pub fn has_critical(&self) -> bool {
        self.issues.iter().any(|i| i.severity == Severity::Critical)
    }
    pub fn render(&self) -> String {
        let mut s = format!(
            "Dataset Doctor — {} rows × {} columns — quality score {:.0}/100\n",
            self.n_rows, self.n_cols, self.quality_score
        );
        if self.issues.is_empty() {
            s.push_str("  no issues found\n");
        }
        for i in &self.issues {
            s.push_str(&format!(
                "  [{:?}] {}{}: {}\n      → {}\n",
                i.severity,
                i.code,
                i.column
                    .as_ref()
                    .map(|c| format!(" ({c})"))
                    .unwrap_or_default(),
                i.message,
                i.remedy
            ));
        }
        s
    }
}

/// Run the doctor. `target` names the label column if any.
pub fn diagnose(df: &DataFrame, target: Option<&str>) -> DoctorReport {
    let n = df.nrows();
    let mut issues = Vec::new();
    let mut push = |sev, col: Option<&str>, code, msg: String, remedy: &str| {
        issues.push(Issue {
            severity: sev,
            column: col.map(String::from),
            code,
            message: msg,
            remedy: remedy.to_string(),
        })
    };

    if n == 0 {
        push(
            Severity::Critical,
            None,
            "EMPTY",
            "dataset has no rows".into(),
            "check the data source / filters",
        );
        return DoctorReport {
            n_rows: 0,
            n_cols: df.ncols(),
            issues,
            quality_score: 0.0,
        };
    }
    for (name, col) in df.names().iter().zip(df.columns()) {
        let miss = col.missing_count() as f64 / n as f64;
        if miss > 0.5 {
            push(
                Severity::Critical,
                Some(name),
                "MOSTLY_MISSING",
                format!("{:.1}% missing", miss * 100.0),
                "drop the column or add a missing-indicator feature",
            );
        } else if miss > 0.0 {
            push(
                Severity::Warning,
                Some(name),
                "MISSING_VALUES",
                format!("{:.1}% missing", miss * 100.0),
                "impute (SimpleImputer / KNNImputer / IterativeImputer) inside the pipeline",
            );
        }
        let uniq = col.n_unique();
        if uniq <= 1 {
            push(
                Severity::Warning,
                Some(name),
                "CONSTANT",
                "column has a single value".into(),
                "drop it (VarianceThreshold)",
            );
            continue;
        }
        match col {
            Column::Numeric(v) => {
                let f: Vec<f64> = v.iter().cloned().filter(|x| x.is_finite()).collect();
                if f.len() < v.iter().filter(|x| !x.is_nan()).count() {
                    push(
                        Severity::Critical,
                        Some(name),
                        "INFINITE",
                        "contains ±inf".into(),
                        "replace infinities before training",
                    );
                }
                let integral = f.iter().all(|x| x.fract() == 0.0);
                if integral && uniq == n && Some(name.as_str()) != target {
                    push(
                        Severity::Warning,
                        Some(name),
                        "ID_LIKE",
                        "unique integer per row (looks like an identifier)".into(),
                        "drop identifier columns; they cause overfitting/leakage",
                    );
                }
                if f.len() > 8 {
                    let sk = stats::skewness(&f);
                    if sk.abs() > 2.0 {
                        push(
                            Severity::Info,
                            Some(name),
                            "SKEWED",
                            format!("skewness {sk:.2}"),
                            "consider log1p / PowerTransformer (Yeo-Johnson)",
                        );
                    }
                    let med = stats::median(&f);
                    let dev: Vec<f64> = f.iter().map(|x| (x - med).abs()).collect();
                    let mad = stats::median(&dev) * 1.4826;
                    if mad > 0.0 {
                        let out = f.iter().filter(|x| ((*x - med) / mad).abs() > 6.0).count();
                        if out > 0 {
                            push(
                                Severity::Info,
                                Some(name),
                                "OUTLIERS",
                                format!("{out} extreme values (>6 robust σ)"),
                                "inspect; use RobustScaler or HuberRegressor",
                            );
                        }
                    }
                }
            }
            Column::Categorical(v) => {
                if uniq as f64 > 0.5 * n as f64 && n > 20 {
                    push(
                        Severity::Warning,
                        Some(name),
                        "HIGH_CARDINALITY",
                        format!("{uniq} distinct values"),
                        "use target/hash encoding or drop free-text/ID columns",
                    );
                }
                let numeric_like = v
                    .iter()
                    .flatten()
                    .filter(|s| s.trim().parse::<f64>().is_ok())
                    .count();
                let total = v.iter().flatten().count();
                if numeric_like > 0 && numeric_like as f64 > 0.8 * total as f64 {
                    push(
                        Severity::Warning,
                        Some(name),
                        "MIXED_TYPES",
                        format!("{} of {total} values are numeric", numeric_like),
                        "clean the non-numeric entries so the column parses as numeric",
                    );
                }
                let trimmed: HashSet<String> = v
                    .iter()
                    .flatten()
                    .map(|s| s.trim().to_lowercase())
                    .collect();
                if trimmed.len() < uniq {
                    push(
                        Severity::Info,
                        Some(name),
                        "INCONSISTENT_CATEGORIES",
                        format!(
                            "{} categories collapse to {} after trim/lower-case",
                            uniq,
                            trimmed.len()
                        ),
                        "normalise case and whitespace",
                    );
                }
            }
        }
    }
    // duplicate rows
    let mut seen = HashSet::new();
    let mut dups = 0;
    for r in 0..n {
        let key: Vec<String> = df
            .columns()
            .iter()
            .map(|c| match c {
                Column::Numeric(v) => v[r].to_bits().to_string(),
                Column::Categorical(v) => v[r].clone().unwrap_or_default(),
            })
            .collect();
        if !seen.insert(key) {
            dups += 1;
        }
    }
    if dups > 0 {
        push(
            Severity::Warning,
            None,
            "DUPLICATE_ROWS",
            format!("{dups} duplicated rows"),
            "de-duplicate, and split before augmentation to avoid train/test contamination",
        );
    }
    // target checks
    if let Some(t) = target {
        match df.column(t) {
            Err(_) => push(
                Severity::Critical,
                Some(t),
                "NO_TARGET",
                "target column not found".into(),
                "check the target name",
            ),
            Ok(col) => {
                if col.missing_count() > 0 {
                    push(
                        Severity::Critical,
                        Some(t),
                        "TARGET_MISSING",
                        format!("{} rows without a label", col.missing_count()),
                        "drop unlabeled rows or use semi-supervised learning",
                    );
                }
                let uniq = col.n_unique();
                if !col.is_numeric() || uniq <= 20 {
                    let counts = df.value_counts(t).unwrap_or_default();
                    let mx = counts.values().max().copied().unwrap_or(0) as f64;
                    let mn = counts.values().min().copied().unwrap_or(0) as f64;
                    if mn > 0.0 && mx / mn > 10.0 {
                        push(Severity::Warning, Some(t), "CLASS_IMBALANCE", format!("majority/minority ratio {:.1}", mx / mn), "use stratified CV, class_weight, SMOTE, and PR-AUC / balanced accuracy");
                    }
                    if counts.values().any(|c| *c < 2) {
                        push(Severity::Warning, Some(t), "RARE_CLASS", "a class has fewer than 2 samples".into(), "merge rare classes or collect more data; stratified splitting needs ≥2 per class");
                    }
                }
                for l in leakage::target_leakage(df, t, 0.98) {
                    push(
                        Severity::Critical,
                        Some(&l.0),
                        "TARGET_LEAKAGE",
                        format!(
                            "feature predicts the target almost perfectly (score {:.3})",
                            l.1
                        ),
                        "verify the feature is available at prediction time; drop it if not",
                    );
                }
            }
        }
    }
    // highly correlated numeric pairs
    let nums: Vec<(usize, Vec<f64>)> = df
        .columns()
        .iter()
        .enumerate()
        .filter(|(i, c)| {
            c.is_numeric() && Some(df.names()[*i].as_str()) != target && c.missing_count() == 0
        })
        .map(|(i, c)| (i, c.as_numeric().expect("numeric").to_vec()))
        .collect();
    for a in 0..nums.len() {
        for b in a + 1..nums.len() {
            let r = stats::pearson(&nums[a].1, &nums[b].1);
            if r.abs() > 0.98 {
                push(
                    Severity::Info,
                    Some(&df.names()[nums[b].0]),
                    "COLLINEAR",
                    format!("|r| = {:.3} with '{}'", r.abs(), df.names()[nums[a].0]),
                    "drop one of the pair or use regularisation / PCA",
                );
            }
        }
    }
    let penalty: f64 = issues
        .iter()
        .map(|i| match i.severity {
            Severity::Critical => 20.0,
            Severity::Warning => 7.0,
            Severity::Info => 2.0,
        })
        .sum();
    issues.sort_by_key(|i| std::cmp::Reverse(i.severity));
    DoctorReport {
        n_rows: n,
        n_cols: df.ncols(),
        issues,
        quality_score: (100.0 - penalty).max(0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::csv::{read_csv_str, CsvOptions};
    #[test]
    fn finds_problems() {
        let mut s = String::from("id,const,x,leak,city,y\n");
        for i in 0..60 {
            let y = if i % 12 == 0 { "1" } else { "0" };
            let x = if i % 7 == 0 {
                "".to_string()
            } else {
                (i as f64 * 0.37 % 5.0).to_string()
            };
            s.push_str(&format!(
                "{i},5,{x},{y},{},{y}\n",
                if i % 2 == 0 { "Paris" } else { "paris " }
            ));
        }
        let df = read_csv_str(&s, &CsvOptions::default()).unwrap();
        let rep = diagnose(&df, Some("y"));
        let codes: Vec<&str> = rep.issues.iter().map(|i| i.code).collect();
        for c in [
            "ID_LIKE",
            "CONSTANT",
            "MISSING_VALUES",
            "TARGET_LEAKAGE",
            "INCONSISTENT_CATEGORIES",
        ] {
            assert!(codes.contains(&c), "missing {c}: {}", rep.render());
        }
        assert!(rep.has_critical());
        assert!(rep.quality_score < 70.0);
    }
}
