//! Model governance: data cards, model cards, reproducibility manifests and per-prediction
//! explanations.
//!
//! These documents are what a model risk, audit or AI-regulation review asks for:
//!
//! * a [`DataCard`] describes a dataset: its shape, column types, missing values,
//!   distributions, data-quality issues, values that look like personal data, and a fingerprint;
//! * a [`ModelCard`] describes a trained model: what it is, its parameters, the data it was
//!   trained and evaluated on, held-out metrics, feature importance, optional per-group
//!   fairness metrics, and intended use and limitations (supplied by the owner);
//! * a [`ReproManifest`] pins everything needed to reproduce or verify a training run: the
//!   artifact hash, data fingerprints, parameters, seed, environment and `SOURCE_DATE_EPOCH`.
//!   [`ReproManifest::verify`] checks a model file and data against it;
//! * [`explain_prediction`] attributes one prediction to its features (Shapley values).
//!
//! Every document renders as JSON (machine-readable, for registries and audit stores) and as
//! Markdown (for people).

use dsml_core::json::Json;
use dsml_core::{DsmlError, Estimator, Matrix, Result, Rng};
use dsml_data::{Column, DataFrame};
use dsml_observability::lineage::{dataset_fingerprint, EnvironmentSnapshot};

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let pos = q * (sorted.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

fn fmt(v: f64) -> String {
    if v.is_nan() {
        "–".into()
    } else if v.abs() >= 1e5 || (v != 0.0 && v.abs() < 1e-3) {
        format!("{v:.3e}")
    } else {
        format!("{v:.4}")
    }
}

/// Values that look like personal data, by pattern (e-mail, card number, phone, national id).
fn pii_kind(s: &str) -> Option<&'static str> {
    let t = s.trim();
    if t.contains('@') && t.rsplit('@').next().is_some_and(|d| d.contains('.')) && !t.contains(' ')
    {
        return Some("email");
    }
    let digits: String = t.chars().filter(char::is_ascii_digit).collect();
    let only_sep = t
        .chars()
        .all(|c| c.is_ascii_digit() || " -+().".contains(c));
    if only_sep && (13..=19).contains(&digits.len()) && dsml_security::redact::luhn(&digits) {
        return Some("card_number");
    }
    if only_sep
        && (10..=15).contains(&digits.len())
        && (t.starts_with('+') || t.contains('-') || t.contains(' '))
    {
        return Some("phone_number");
    }
    let b = t.as_bytes();
    if b.len() == 11 && b[3] == b'-' && b[6] == b'-' && digits.len() == 9 {
        return Some("us_ssn");
    }
    None
}

// ------------------------------------------------------------------ data card

/// Summary of one column.
#[derive(Clone, Debug)]
pub struct ColumnSummary {
    pub name: String,
    pub kind: &'static str,
    pub missing: usize,
    pub unique: usize,
    /// mean, std, min, p25, median, p75, max (numeric columns)
    pub stats: Option<[f64; 7]>,
    /// most frequent values with counts (categorical columns)
    pub top: Vec<(String, usize)>,
    /// personal-data pattern found in this column, with the number of matching values
    pub pii: Option<(&'static str, usize)>,
}

/// A datasheet for a dataset.
#[derive(Clone, Debug)]
pub struct DataCard {
    pub name: String,
    pub source: String,
    pub rows: usize,
    pub columns: Vec<ColumnSummary>,
    pub target: Option<String>,
    pub fingerprint: String,
    pub quality_score: f64,
    pub issues: Vec<String>,
    /// Owner-supplied context: collection process, licence, consent, known gaps.
    pub notes: Vec<(String, String)>,
}

impl DataCard {
    /// Profile `df`. `source` is a free-text origin (path, table, URL).
    pub fn from_frame(
        name: &str,
        source: &str,
        df: &DataFrame,
        target: Option<&str>,
    ) -> Result<DataCard> {
        let mut columns = vec![];
        for (n, c) in df.names().iter().zip(df.columns()) {
            columns.push(match c {
                Column::Numeric(v) => {
                    let mut s: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
                    s.sort_by(f64::total_cmp);
                    let mut uniq = s.clone();
                    uniq.dedup();
                    let m = s.iter().sum::<f64>() / s.len().max(1) as f64;
                    let sd = (s.iter().map(|x| (x - m).powi(2)).sum::<f64>()
                        / s.len().max(1) as f64)
                        .sqrt();
                    ColumnSummary {
                        name: n.clone(),
                        kind: "numeric",
                        missing: v.len() - s.len(),
                        unique: uniq.len(),
                        stats: Some([
                            if s.is_empty() { f64::NAN } else { m },
                            if s.is_empty() { f64::NAN } else { sd },
                            quantile(&s, 0.0),
                            quantile(&s, 0.25),
                            quantile(&s, 0.5),
                            quantile(&s, 0.75),
                            quantile(&s, 1.0),
                        ]),
                        top: vec![],
                        pii: None,
                    }
                }
                Column::Categorical(v) => {
                    let mut counts = std::collections::BTreeMap::<&str, usize>::new();
                    let mut pii = std::collections::BTreeMap::<&'static str, usize>::new();
                    for s in v.iter().flatten() {
                        *counts.entry(s.as_str()).or_default() += 1;
                        if let Some(k) = pii_kind(s) {
                            *pii.entry(k).or_default() += 1;
                        }
                    }
                    let mut top: Vec<(String, usize)> =
                        counts.iter().map(|(k, c)| (k.to_string(), *c)).collect();
                    top.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                    top.truncate(5);
                    let pii = pii.into_iter().max_by_key(|p| p.1);
                    if pii.is_some() {
                        top.clear(); // never copy personal data into the card
                    }
                    ColumnSummary {
                        name: n.clone(),
                        kind: "categorical",
                        missing: v.iter().filter(|x| x.is_none()).count(),
                        unique: counts.len(),
                        stats: None,
                        top,
                        pii,
                    }
                }
            });
        }
        let report = dsml_data::doctor::diagnose(df, target);
        let x = df.to_matrix(None).unwrap_or_else(|_| Matrix::zeros(0, 0));
        Ok(DataCard {
            name: name.to_string(),
            source: source.to_string(),
            rows: df.nrows(),
            columns,
            target: target.map(str::to_string),
            fingerprint: dataset_fingerprint(&x, None),
            quality_score: report.quality_score,
            issues: report
                .issues
                .iter()
                .map(|i| {
                    format!(
                        "{:?}: {}{}",
                        i.severity,
                        i.column
                            .as_ref()
                            .map(|c| format!("[{c}] "))
                            .unwrap_or_default(),
                        i.message
                    )
                })
                .collect(),
            notes: vec![],
        })
    }

    pub fn with_note(mut self, key: &str, value: &str) -> Self {
        self.notes.push((key.to_string(), value.to_string()));
        self
    }

    /// Columns holding values that look like personal data.
    pub fn pii_columns(&self) -> Vec<&str> {
        self.columns
            .iter()
            .filter(|c| c.pii.is_some())
            .map(|c| c.name.as_str())
            .collect()
    }

    pub fn to_json(&self) -> Json {
        let cols: Vec<Json> = self
            .columns
            .iter()
            .map(|c| {
                let mut j = Json::object()
                    .with("name", c.name.as_str())
                    .with("type", c.kind)
                    .with("missing", c.missing)
                    .with("unique", c.unique);
                if let Some(s) = c.stats {
                    let keys = ["mean", "std", "min", "p25", "median", "p75", "max"];
                    let mut o = Json::object();
                    for (k, v) in keys.iter().zip(s) {
                        o.insert(
                            *k,
                            if v.is_nan() {
                                Json::Null
                            } else {
                                Json::from(v)
                            },
                        );
                    }
                    j.insert("stats", o);
                }
                if !c.top.is_empty() {
                    j.insert(
                        "top_values",
                        c.top
                            .iter()
                            .map(|(v, n)| {
                                Json::object().with("value", v.as_str()).with("count", *n)
                            })
                            .collect::<Vec<Json>>(),
                    );
                }
                if let Some((k, n)) = c.pii {
                    j.insert(
                        "personal_data",
                        Json::object().with("kind", k).with("values", n),
                    );
                }
                j
            })
            .collect();
        let mut notes = Json::object();
        for (k, v) in &self.notes {
            notes.insert(k.as_str(), v.as_str());
        }
        let mut j = Json::object()
            .with("card", "dsml-data-card/1")
            .with("name", self.name.as_str())
            .with("source", self.source.as_str())
            .with("rows", self.rows)
            .with("columns", cols)
            .with("fingerprint_sha256", self.fingerprint.as_str())
            .with("quality_score", self.quality_score)
            .with("issues", self.issues.clone())
            .with(
                "personal_data_columns",
                self.pii_columns()
                    .into_iter()
                    .map(String::from)
                    .collect::<Vec<String>>(),
            )
            .with("notes", notes);
        if let Some(t) = &self.target {
            j.insert("target", t.as_str());
        }
        j
    }

    pub fn to_markdown(&self) -> String {
        let mut o = format!("# Data card: {}\n\n", self.name);
        o += &format!(
            "| | |\n|---|---|\n| Source | {} |\n| Rows | {} |\n| Columns | {} |\n",
            self.source,
            self.rows,
            self.columns.len()
        );
        if let Some(t) = &self.target {
            o += &format!("| Target | `{t}` |\n");
        }
        o += &format!("| Data-quality score | {:.0} / 100 |\n| Fingerprint (SHA-256 of numeric data) | `{}` |\n\n", self.quality_score, self.fingerprint);
        let pii = self.pii_columns();
        if !pii.is_empty() {
            o += &format!("> **Personal data detected** in: {}. Check the lawful basis, minimise or pseudonymise before training, and record retention.\n\n", pii.join(", "));
        }
        o += "## Numeric columns\n\n| Column | Missing | Unique | Mean | Std | Min | Median | Max |\n|---|---|---|---|---|---|---|---|\n";
        for c in self.columns.iter().filter(|c| c.stats.is_some()) {
            let s = c.stats.unwrap_or([f64::NAN; 7]);
            o += &format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} |\n",
                c.name,
                c.missing,
                c.unique,
                fmt(s[0]),
                fmt(s[1]),
                fmt(s[2]),
                fmt(s[4]),
                fmt(s[6])
            );
        }
        let cats: Vec<&ColumnSummary> = self.columns.iter().filter(|c| c.stats.is_none()).collect();
        if !cats.is_empty() {
            o += "\n## Categorical columns\n\n| Column | Missing | Unique | Most frequent | Personal data |\n|---|---|---|---|---|\n";
            for c in cats {
                let top = c
                    .top
                    .iter()
                    .map(|(v, n)| format!("{v} ({n})"))
                    .collect::<Vec<_>>()
                    .join(", ");
                let pii = c
                    .pii
                    .map(|(k, n)| format!("{k} ({n} values)"))
                    .unwrap_or_default();
                o += &format!(
                    "| {} | {} | {} | {} | {} |\n",
                    c.name, c.missing, c.unique, top, pii
                );
            }
        }
        if !self.issues.is_empty() {
            o += "\n## Data-quality issues\n\n";
            for i in &self.issues {
                o += &format!("- {i}\n");
            }
        }
        if !self.notes.is_empty() {
            o += "\n## Notes\n\n";
            for (k, v) in &self.notes {
                o += &format!("- **{k}:** {v}\n");
            }
        }
        o
    }
}

// ------------------------------------------------------------------ model card

/// Owner-supplied context for a model card.
#[derive(Clone, Debug, Default)]
pub struct CardContext {
    pub owner: String,
    pub intended_use: String,
    pub out_of_scope_use: String,
    pub limitations: String,
    pub ethical_considerations: String,
    /// EU AI Act risk class or internal tier, e.g. "limited", "high".
    pub risk_level: String,
}

/// Per-group fairness results for one sensitive attribute.
#[derive(Clone, Debug)]
pub struct FairnessSection {
    pub attribute: String,
    pub groups: Vec<(String, usize, f64, f64)>, // group, count, selection rate, accuracy
    pub demographic_parity_difference: f64,
    pub disparate_impact_ratio: f64,
}

/// A model card.
#[derive(Clone, Debug)]
pub struct ModelCard {
    pub name: String,
    pub model_type: String,
    pub task: &'static str,
    pub params: Vec<(String, String)>,
    pub features: Vec<String>,
    pub train_rows: usize,
    pub train_fingerprint: String,
    pub eval_rows: usize,
    pub eval_fingerprint: String,
    pub metrics: Vec<(String, f64)>,
    /// (feature, mean importance, std) sorted by importance
    pub importance: Vec<(String, f64, f64)>,
    pub fairness: Vec<FairnessSection>,
    pub artifact_sha256: Option<String>,
    pub context: CardContext,
    pub environment: Json,
}

/// Inputs for [`ModelCard::build`].
pub struct ModelCardInput<'a> {
    pub name: &'a str,
    pub model: &'a dyn Estimator,
    pub features: &'a [String],
    pub x_train: &'a Matrix,
    pub y_train: &'a [f64],
    pub x_eval: &'a Matrix,
    pub y_eval: &'a [f64],
    /// Sensitive attributes for the evaluation rows: (attribute name, group label per row).
    pub sensitive: &'a [(String, Vec<String>)],
    pub artifact: Option<&'a [u8]>,
    pub context: CardContext,
    pub seed: u64,
}

impl ModelCard {
    /// Evaluate a fitted model and assemble its card.
    pub fn build(i: ModelCardInput<'_>) -> Result<ModelCard> {
        use dsml_evaluation::{classification as c, regression as r};
        if i.x_eval.nrows() != i.y_eval.len() || i.x_eval.nrows() == 0 {
            return Err(DsmlError::invalid(
                "the evaluation set needs matching, non-empty X and y",
            ));
        }
        let pred = i.model.predict(i.x_eval)?;
        let classifier = i.model.is_classifier();
        let mut metrics = vec![];
        if classifier {
            metrics.push(("accuracy".into(), c::accuracy_score(i.y_eval, &pred)?));
            metrics.push((
                "balanced_accuracy".into(),
                c::balanced_accuracy_score(i.y_eval, &pred)?,
            ));
            metrics.push((
                "f1_macro".into(),
                c::f1_score(i.y_eval, &pred, c::Average::Macro)?,
            ));
            metrics.push((
                "matthews_corrcoef".into(),
                c::matthews_corrcoef(i.y_eval, &pred)?,
            ));
            if let Ok(p) = i.model.predict_proba(i.x_eval) {
                let mut classes: Vec<f64> = i.y_train.to_vec();
                classes.sort_by(f64::total_cmp);
                classes.dedup();
                if p.ncols() == classes.len() {
                    if let Ok(v) = c::roc_auc_ovr(i.y_eval, &p, &classes) {
                        metrics.push(("roc_auc_ovr".into(), v));
                    }
                    if let Ok(v) = c::log_loss(i.y_eval, &p, &classes) {
                        metrics.push(("log_loss".into(), v));
                    }
                }
            }
        } else {
            metrics.push(("r2".into(), r::r2_score(i.y_eval, &pred)?));
            metrics.push(("rmse".into(), r::root_mean_squared_error(i.y_eval, &pred)?));
            metrics.push(("mae".into(), r::mean_absolute_error(i.y_eval, &pred)?));
            metrics.push(("max_error".into(), r::max_error(i.y_eval, &pred)?));
        }
        let mut rng = Rng::new(i.seed);
        let imp = dsml_evaluation::explain::permutation_importance(
            i.model, i.x_eval, i.y_eval, 3, &mut rng,
        )?;
        let mut importance: Vec<(String, f64, f64)> = imp
            .into_iter()
            .enumerate()
            .map(|(k, (m, s))| {
                (
                    i.features
                        .get(k)
                        .cloned()
                        .unwrap_or_else(|| format!("x{k}")),
                    m,
                    s,
                )
            })
            .collect();
        importance.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut fairness = vec![];
        if classifier {
            // favourable outcome: the largest class label (e.g. 1 for 0/1 targets)
            let pos = i.y_train.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for (attr, groups) in i.sensitive {
                if groups.len() != pred.len() {
                    return Err(DsmlError::invalid(format!(
                        "sensitive attribute '{attr}' has the wrong length"
                    )));
                }
                let rates = dsml_evaluation::fairness::group_rates(i.y_eval, &pred, groups, pos);
                fairness.push(FairnessSection {
                    attribute: attr.clone(),
                    groups: rates.iter().map(|(g, r)| (g.clone(), r.count, r.selection_rate, r.accuracy)).collect(),
                    demographic_parity_difference: dsml_evaluation::fairness::demographic_parity_difference(&pred, groups, pos),
                    disparate_impact_ratio: dsml_evaluation::fairness::disparate_impact_ratio(&pred, groups, pos),
                });
            }
        }
        Ok(ModelCard {
            name: i.name.to_string(),
            model_type: i.model.name().to_string(),
            task: if classifier {
                "classification"
            } else {
                "regression"
            },
            params: i
                .model
                .get_params()
                .iter()
                .map(|(k, v)| (k.clone(), v.to_string()))
                .collect(),
            features: i.features.to_vec(),
            train_rows: i.x_train.nrows(),
            train_fingerprint: dataset_fingerprint(i.x_train, Some(i.y_train)),
            eval_rows: i.x_eval.nrows(),
            eval_fingerprint: dataset_fingerprint(i.x_eval, Some(i.y_eval)),
            metrics,
            importance,
            fairness,
            artifact_sha256: i.artifact.map(dsml_security::sha256_hex),
            context: i.context,
            environment: EnvironmentSnapshot::capture().to_json(),
        })
    }

    pub fn to_json(&self) -> Json {
        let mut metrics = Json::object();
        for (k, v) in &self.metrics {
            metrics.insert(k.as_str(), *v);
        }
        let mut params = Json::object();
        for (k, v) in &self.params {
            params.insert(k.as_str(), v.as_str());
        }
        let ctx = &self.context;
        Json::object()
            .with("card", "dsml-model-card/1")
            .with("name", self.name.as_str())
            .with("model_type", self.model_type.as_str())
            .with("task", self.task)
            .with("parameters", params)
            .with("features", self.features.clone())
            .with(
                "training_data",
                Json::object()
                    .with("rows", self.train_rows)
                    .with("fingerprint_sha256", self.train_fingerprint.as_str()),
            )
            .with(
                "evaluation_data",
                Json::object()
                    .with("rows", self.eval_rows)
                    .with("fingerprint_sha256", self.eval_fingerprint.as_str()),
            )
            .with("metrics", metrics)
            .with(
                "feature_importance",
                self.importance
                    .iter()
                    .map(|(f, m, s)| {
                        Json::object()
                            .with("feature", f.as_str())
                            .with("importance", *m)
                            .with("std", *s)
                    })
                    .collect::<Vec<Json>>(),
            )
            .with(
                "fairness",
                self.fairness
                    .iter()
                    .map(|f| {
                        Json::object()
                            .with("attribute", f.attribute.as_str())
                            .with(
                                "demographic_parity_difference",
                                f.demographic_parity_difference,
                            )
                            .with("disparate_impact_ratio", f.disparate_impact_ratio)
                            .with(
                                "groups",
                                f.groups
                                    .iter()
                                    .map(|(g, n, s, a)| {
                                        Json::object()
                                            .with("group", g.as_str())
                                            .with("count", *n)
                                            .with("selection_rate", *s)
                                            .with("accuracy", *a)
                                    })
                                    .collect::<Vec<Json>>(),
                            )
                    })
                    .collect::<Vec<Json>>(),
            )
            .with(
                "artifact_sha256",
                self.artifact_sha256
                    .clone()
                    .map(Json::from)
                    .unwrap_or(Json::Null),
            )
            .with(
                "context",
                Json::object()
                    .with("owner", ctx.owner.as_str())
                    .with("intended_use", ctx.intended_use.as_str())
                    .with("out_of_scope_use", ctx.out_of_scope_use.as_str())
                    .with("limitations", ctx.limitations.as_str())
                    .with(
                        "ethical_considerations",
                        ctx.ethical_considerations.as_str(),
                    )
                    .with("risk_level", ctx.risk_level.as_str()),
            )
            .with("environment", self.environment.clone())
    }

    pub fn to_markdown(&self) -> String {
        let or_todo = |s: &str| {
            if s.trim().is_empty() {
                "_To be completed by the model owner._".to_string()
            } else {
                s.to_string()
            }
        };
        let c = &self.context;
        let mut o = format!("# Model card: {}\n\n", self.name);
        o += &format!(
            "| | |\n|---|---|\n| Model | {} ({}) |\n| Owner | {} |\n| Risk level | {} |\n| Features | {} |\n| Training rows | {} |\n| Evaluation rows | {} |\n",
            self.model_type,
            self.task,
            if c.owner.is_empty() { "–" } else { &c.owner },
            if c.risk_level.is_empty() { "–" } else { &c.risk_level },
            self.features.len(),
            self.train_rows,
            self.eval_rows
        );
        if let Some(h) = &self.artifact_sha256 {
            o += &format!("| Artifact SHA-256 | `{h}` |\n");
        }
        o += &format!(
            "| Training data fingerprint | `{}` |\n\n",
            self.train_fingerprint
        );
        o += &format!(
            "## Intended use\n\n{}\n\n## Out-of-scope use\n\n{}\n\n",
            or_todo(&c.intended_use),
            or_todo(&c.out_of_scope_use)
        );
        o += "## Evaluation (held-out data)\n\n| Metric | Value |\n|---|---|\n";
        for (k, v) in &self.metrics {
            o += &format!("| {k} | {} |\n", fmt(*v));
        }
        o += "\n## Feature importance (permutation, held-out data)\n\n| Feature | Importance | Std |\n|---|---|---|\n";
        for (f, m, s) in self.importance.iter().take(15) {
            o += &format!("| {f} | {} | {} |\n", fmt(*m), fmt(*s));
        }
        for f in &self.fairness {
            o += &format!(
                "\n## Fairness: `{}`\n\nDemographic parity difference **{}**, disparate impact ratio **{}** (the four-fifths rule flags values below 0.8).\n\n| Group | Count | Selection rate | Accuracy |\n|---|---|---|---|\n",
                f.attribute,
                fmt(f.demographic_parity_difference),
                fmt(f.disparate_impact_ratio)
            );
            for (g, n, s, a) in &f.groups {
                o += &format!("| {g} | {n} | {} | {} |\n", fmt(*s), fmt(*a));
            }
        }
        o += &format!(
            "\n## Limitations\n\n{}\n\n## Ethical considerations\n\n{}\n\n## Parameters\n\n",
            or_todo(&c.limitations),
            or_todo(&c.ethical_considerations)
        );
        for (k, v) in &self.params {
            o += &format!("- `{k}` = {v}\n");
        }
        o
    }
}

// ------------------------------------------------------------------ reproducibility

/// Everything needed to reproduce or verify a training run.
#[derive(Clone, Debug, PartialEq)]
pub struct ReproManifest {
    pub model_type: String,
    pub params: Vec<(String, String)>,
    pub seed: u64,
    pub artifact_sha256: String,
    pub data: Vec<(String, String)>, // (role, fingerprint)
    pub source_date_epoch: Option<String>,
    pub command: Vec<String>,
    pub environment: Json,
}

impl ReproManifest {
    /// Record a run. `data` pairs a role ("train", "eval") with its matrix and optional target.
    pub fn record(
        model: &dyn Estimator,
        seed: u64,
        artifact: &[u8],
        data: &[(&str, &Matrix, Option<&[f64]>)],
    ) -> ReproManifest {
        ReproManifest {
            model_type: model.name().to_string(),
            params: model
                .get_params()
                .iter()
                .map(|(k, v)| (k.clone(), v.to_string()))
                .collect(),
            seed,
            artifact_sha256: dsml_security::sha256_hex(artifact),
            data: data
                .iter()
                .map(|(r, x, y)| (r.to_string(), dataset_fingerprint(x, *y)))
                .collect(),
            source_date_epoch: std::env::var("SOURCE_DATE_EPOCH").ok(),
            command: std::env::args()
                .map(|a| dsml_security::redact::redact_secrets(&a))
                .collect(),
            environment: EnvironmentSnapshot::capture().to_json(),
        }
    }

    /// Check an artifact and datasets against the manifest; returns the list of mismatches.
    pub fn verify(&self, artifact: &[u8], data: &[(&str, &Matrix, Option<&[f64]>)]) -> Vec<String> {
        let mut bad = vec![];
        if dsml_security::sha256_hex(artifact) != self.artifact_sha256 {
            bad.push("artifact SHA-256 differs".to_string());
        }
        for (role, x, y) in data {
            match self.data.iter().find(|(r, _)| r == role) {
                Some((_, fp)) if *fp == dataset_fingerprint(x, *y) => {}
                Some(_) => bad.push(format!("{role} data fingerprint differs")),
                None => bad.push(format!("manifest has no {role} data")),
            }
        }
        bad
    }

    pub fn to_json(&self) -> Json {
        let mut params = Json::object();
        for (k, v) in &self.params {
            params.insert(k.as_str(), v.as_str());
        }
        let mut data = Json::object();
        for (k, v) in &self.data {
            data.insert(k.as_str(), v.as_str());
        }
        Json::object()
            .with("manifest", "dsml-repro-manifest/1")
            .with("model_type", self.model_type.as_str())
            .with("parameters", params)
            .with("seed", self.seed)
            .with("artifact_sha256", self.artifact_sha256.as_str())
            .with("data_fingerprints", data)
            .with(
                "source_date_epoch",
                self.source_date_epoch
                    .clone()
                    .map(Json::from)
                    .unwrap_or(Json::Null),
            )
            .with("command", self.command.clone())
            .with("environment", self.environment.clone())
    }

    pub fn from_json(j: &Json) -> Result<ReproManifest> {
        let pairs = |k: &str| -> Vec<(String, String)> {
            j.get(k)
                .and_then(Json::as_object)
                .map(|o| {
                    o.iter()
                        .map(|(a, b)| (a.clone(), b.as_str().unwrap_or("").to_string()))
                        .collect()
                })
                .unwrap_or_default()
        };
        Ok(ReproManifest {
            model_type: j.req_str("model_type")?.to_string(),
            params: pairs("parameters"),
            seed: j.req_f64("seed")? as u64,
            artifact_sha256: j.req_str("artifact_sha256")?.to_string(),
            data: pairs("data_fingerprints"),
            source_date_epoch: j
                .get("source_date_epoch")
                .and_then(Json::as_str)
                .map(str::to_string),
            command: j
                .get("command")
                .and_then(Json::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|s| s.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default(),
            environment: j.get("environment").cloned().unwrap_or_else(Json::object),
        })
    }
}

// ------------------------------------------------------------------ explanations

/// Feature attributions for one prediction.
#[derive(Clone, Debug)]
pub struct Explanation {
    pub prediction: f64,
    pub base_value: f64,
    /// (feature, value, contribution) sorted by |contribution|
    pub contributions: Vec<(String, f64, f64)>,
}

/// Shapley-value explanation of `row` against `background` data. For classifiers the
/// attributions are for the predicted class probability.
pub fn explain_prediction(
    model: &dyn Estimator,
    features: &[String],
    row: &[f64],
    background: &Matrix,
    seed: u64,
) -> Result<Explanation> {
    let x = Matrix::from_vec(1, row.len(), row.to_vec())?;
    let prediction = model.predict(&x)?[0];
    let class_index = if model.is_classifier() {
        model.predict_proba(&x).ok().map(|p| {
            let r = p.row(0);
            (0..r.len())
                .max_by(|&a, &b| r[a].total_cmp(&r[b]))
                .unwrap_or(0)
        })
    } else {
        None
    };
    let mut rng = Rng::new(seed);
    let phi = dsml_evaluation::explain::shapley_values(
        model,
        row,
        background,
        64,
        class_index,
        &mut rng,
    )?;
    let base_value = match class_index {
        Some(ci) => {
            let p = model.predict_proba(background)?;
            (0..p.nrows()).map(|r| p.get(r, ci)).sum::<f64>() / p.nrows().max(1) as f64
        }
        None => {
            let p = model.predict(background)?;
            p.iter().sum::<f64>() / p.len().max(1) as f64
        }
    };
    let mut contributions: Vec<(String, f64, f64)> = phi
        .iter()
        .enumerate()
        .map(|(k, c)| {
            (
                features.get(k).cloned().unwrap_or_else(|| format!("x{k}")),
                row[k],
                *c,
            )
        })
        .collect();
    contributions.sort_by(|a, b| b.2.abs().total_cmp(&a.2.abs()));
    Ok(Explanation {
        prediction,
        base_value,
        contributions,
    })
}

impl Explanation {
    pub fn to_json(&self) -> Json {
        Json::object()
            .with("prediction", self.prediction)
            .with("base_value", self.base_value)
            .with(
                "contributions",
                self.contributions
                    .iter()
                    .map(|(f, v, c)| {
                        Json::object()
                            .with("feature", f.as_str())
                            .with("value", *v)
                            .with("contribution", *c)
                    })
                    .collect::<Vec<Json>>(),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Params;

    fn frame() -> DataFrame {
        DataFrame::from_columns(vec![
            (
                "age".into(),
                Column::Numeric((0..80).map(|i| 20.0 + (i % 40) as f64).collect()),
            ),
            (
                "income".into(),
                Column::Numeric(
                    (0..80)
                        .map(|i| {
                            if i % 9 == 0 {
                                f64::NAN
                            } else {
                                1000.0 * (i % 13) as f64
                            }
                        })
                        .collect(),
                ),
            ),
            (
                "email".into(),
                Column::Categorical(
                    (0..80)
                        .map(|i| Some(format!("user{i}@example.com")))
                        .collect(),
                ),
            ),
            (
                "region".into(),
                Column::Categorical(
                    (0..80)
                        .map(|i| Some(["north", "south"][i % 2].to_string()))
                        .collect(),
                ),
            ),
        ])
        .unwrap()
    }

    #[test]
    fn data_card_profiles_columns_and_flags_personal_data_without_copying_it() {
        let card = DataCard::from_frame("customers", "crm.csv", &frame(), None)
            .unwrap()
            .with_note("licence", "internal");
        assert_eq!(card.rows, 80);
        assert_eq!(card.pii_columns(), vec!["email"]);
        let md = card.to_markdown();
        assert!(md.contains("Personal data detected") && md.contains("email (80 values)"));
        assert!(
            !md.contains("user1@example.com"),
            "personal data leaked into the card"
        );
        let inc = card.columns.iter().find(|c| c.name == "income").unwrap();
        assert_eq!(inc.missing, 9);
        let j = card.to_json().to_string_compact();
        assert!(j.contains("\"region\"") && j.contains("north") && !j.contains("example.com"));
        assert_eq!(pii_kind("4111 1111 1111 1111"), Some("card_number"));
        assert_eq!(pii_kind("123-45-6789"), Some("us_ssn"));
        assert_eq!(pii_kind("hello"), None);
    }

    #[test]
    fn model_card_manifest_and_explanation_round_trip() {
        let x = Matrix::from_fn(120, 3, |i, j| ((i * (j + 3)) % 17) as f64);
        let y: Vec<f64> = (0..120)
            .map(|i| {
                if x.get(i, 0) + 0.2 * x.get(i, 2) > 9.0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let mut m = crate::make_estimator("LogisticRegression", &Params::new()).unwrap();
        m.fit(&x, &y).unwrap();
        let names: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let groups: Vec<String> = (0..120).map(|i| ["g1", "g2"][i % 2].to_string()).collect();
        let card = ModelCard::build(ModelCardInput {
            name: "churn",
            model: m.as_ref(),
            features: &names,
            x_train: &x,
            y_train: &y,
            x_eval: &x,
            y_eval: &y,
            sensitive: &[("segment".into(), groups)],
            artifact: Some(b"bytes"),
            context: CardContext {
                owner: "risk team".into(),
                ..Default::default()
            },
            seed: 1,
        })
        .unwrap();
        assert_eq!(card.task, "classification");
        assert!(
            card.metrics
                .iter()
                .any(|(k, v)| k == "accuracy" && *v > 0.8),
            "{:?}",
            card.metrics
        );
        assert_eq!(card.importance[0].0, "a", "feature a drives the target");
        assert_eq!(card.fairness[0].groups.len(), 2);
        let md = card.to_markdown();
        assert!(
            md.contains("To be completed by the model owner") && md.contains("Fairness: `segment`")
        );

        let man = ReproManifest::record(m.as_ref(), 7, b"bytes", &[("train", &x, Some(&y))]);
        let back =
            ReproManifest::from_json(&Json::parse(&man.to_json().to_string_compact()).unwrap())
                .unwrap();
        assert_eq!(back.artifact_sha256, man.artifact_sha256);
        assert!(back.verify(b"bytes", &[("train", &x, Some(&y))]).is_empty());
        let mut y2 = y.clone();
        y2[0] = 1.0 - y2[0];
        assert_eq!(back.verify(b"other", &[("train", &x, Some(&y2))]).len(), 2);

        let e = explain_prediction(m.as_ref(), &names, x.row(5), &x, 3).unwrap();
        assert_eq!(e.contributions.len(), 3);
        assert_eq!(e.contributions[0].0, "a");
    }
}
