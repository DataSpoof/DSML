//! Classification metrics.

use dsml_core::validation::unique_labels;
use dsml_core::{DsmlError, Matrix, Result};

/// Averaging strategy for multi-class precision / recall / F1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Average {
    /// Report the score of `pos_label` only.
    Binary {
        pos_label: f64,
    },
    Macro,
    Micro,
    Weighted,
}

fn check(y_true: &[f64], y_pred: &[f64]) -> Result<()> {
    if y_true.len() != y_pred.len() {
        return Err(DsmlError::shape(
            "metric (y_true vs y_pred)",
            y_true.len(),
            y_pred.len(),
        ));
    }
    if y_true.is_empty() {
        return Err(DsmlError::invalid("metrics need at least one sample"));
    }
    Ok(())
}

pub fn accuracy_score(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    check(y_true, y_pred)?;
    Ok(y_true.iter().zip(y_pred).filter(|(a, b)| a == b).count() as f64 / y_true.len() as f64)
}

/// Confusion matrix: rows = true labels, cols = predicted labels (both ordered as `labels`).
pub fn confusion_matrix(y_true: &[f64], y_pred: &[f64]) -> Result<(Vec<f64>, Matrix)> {
    check(y_true, y_pred)?;
    let mut all: Vec<f64> = y_true.to_vec();
    all.extend_from_slice(y_pred);
    let labels = unique_labels(&all);
    let idx = |v: f64| {
        labels
            .binary_search_by(|l| l.partial_cmp(&v).expect("finite"))
            .expect("present")
    };
    let mut m = Matrix::zeros(labels.len(), labels.len());
    for (t, p) in y_true.iter().zip(y_pred) {
        let (i, j) = (idx(*t), idx(*p));
        m.set(i, j, m.get(i, j) + 1.0);
    }
    Ok((labels, m))
}

/// Per-class (precision, recall, f1, support).
pub fn precision_recall_fscore_support(
    y_true: &[f64],
    y_pred: &[f64],
) -> Result<(Vec<f64>, Vec<[f64; 4]>)> {
    let (labels, cm) = confusion_matrix(y_true, y_pred)?;
    let k = labels.len();
    let mut out = Vec::with_capacity(k);
    for c in 0..k {
        let tp = cm.get(c, c);
        let pred_pos: f64 = (0..k).map(|r| cm.get(r, c)).sum();
        let support: f64 = (0..k).map(|j| cm.get(c, j)).sum();
        let p = if pred_pos > 0.0 { tp / pred_pos } else { 0.0 };
        let r = if support > 0.0 { tp / support } else { 0.0 };
        let f = if p + r > 0.0 {
            2.0 * p * r / (p + r)
        } else {
            0.0
        };
        out.push([p, r, f, support]);
    }
    Ok((labels, out))
}

fn averaged(y_true: &[f64], y_pred: &[f64], avg: Average, which: usize) -> Result<f64> {
    let (labels, s) = precision_recall_fscore_support(y_true, y_pred)?;
    match avg {
        Average::Binary { pos_label } => {
            let i = labels
                .iter()
                .position(|l| *l == pos_label)
                .ok_or_else(|| DsmlError::invalid(format!("pos_label {pos_label} not present")))?;
            Ok(s[i][which])
        }
        Average::Macro => {
            let present: Vec<&[f64; 4]> = s.iter().filter(|v| v[3] > 0.0 || which == 0).collect();
            Ok(present.iter().map(|v| v[which]).sum::<f64>() / present.len().max(1) as f64)
        }
        Average::Weighted => {
            let tot: f64 = s.iter().map(|v| v[3]).sum();
            Ok(s.iter().map(|v| v[which] * v[3]).sum::<f64>() / tot.max(1e-300))
        }
        Average::Micro => accuracy_score(y_true, y_pred), // micro P = R = F1 = accuracy for single-label
    }
}

pub fn precision_score(y_true: &[f64], y_pred: &[f64], avg: Average) -> Result<f64> {
    averaged(y_true, y_pred, avg, 0)
}
pub fn recall_score(y_true: &[f64], y_pred: &[f64], avg: Average) -> Result<f64> {
    averaged(y_true, y_pred, avg, 1)
}
pub fn f1_score(y_true: &[f64], y_pred: &[f64], avg: Average) -> Result<f64> {
    averaged(y_true, y_pred, avg, 2)
}

/// F-beta score.
pub fn fbeta_score(y_true: &[f64], y_pred: &[f64], beta: f64, avg: Average) -> Result<f64> {
    let p = precision_score(y_true, y_pred, avg)?;
    let r = recall_score(y_true, y_pred, avg)?;
    let b2 = beta * beta;
    Ok(if p + r == 0.0 {
        0.0
    } else {
        (1.0 + b2) * p * r / (b2 * p + r)
    })
}

/// Balanced accuracy (mean per-class recall).
pub fn balanced_accuracy_score(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    let (_, s) = precision_recall_fscore_support(y_true, y_pred)?;
    let present: Vec<f64> = s.iter().filter(|v| v[3] > 0.0).map(|v| v[1]).collect();
    Ok(present.iter().sum::<f64>() / present.len().max(1) as f64)
}

/// Matthews correlation coefficient (multi-class generalisation).
pub fn matthews_corrcoef(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    let (_, cm) = confusion_matrix(y_true, y_pred)?;
    let k = cm.nrows();
    let s: f64 = cm.sum();
    let c: f64 = (0..k).map(|i| cm.get(i, i)).sum();
    let t: Vec<f64> = (0..k).map(|i| (0..k).map(|j| cm.get(i, j)).sum()).collect();
    let p: Vec<f64> = (0..k).map(|j| (0..k).map(|i| cm.get(i, j)).sum()).collect();
    let tp: f64 = t.iter().zip(&p).map(|(a, b)| a * b).sum();
    let num = c * s - tp;
    let den = ((s * s - p.iter().map(|v| v * v).sum::<f64>())
        * (s * s - t.iter().map(|v| v * v).sum::<f64>()))
    .sqrt();
    Ok(if den == 0.0 { 0.0 } else { num / den })
}

/// Cohen's kappa.
pub fn cohen_kappa_score(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    let (_, cm) = confusion_matrix(y_true, y_pred)?;
    let k = cm.nrows();
    let n = cm.sum();
    let po: f64 = (0..k).map(|i| cm.get(i, i)).sum::<f64>() / n;
    let pe: f64 = (0..k)
        .map(|i| {
            (0..k).map(|j| cm.get(i, j)).sum::<f64>() * (0..k).map(|j| cm.get(j, i)).sum::<f64>()
        })
        .sum::<f64>()
        / (n * n);
    Ok(if pe == 1.0 {
        0.0
    } else {
        (po - pe) / (1.0 - pe)
    })
}

/// Hamming loss (fraction of wrong labels).
pub fn hamming_loss(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    Ok(1.0 - accuracy_score(y_true, y_pred)?)
}

/// Binary ROC curve: (fpr, tpr, thresholds) for scores of the positive class.
pub fn roc_curve(
    y_true: &[f64],
    scores: &[f64],
    pos_label: f64,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    check(y_true, scores)?;
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let pos = y_true.iter().filter(|v| **v == pos_label).count() as f64;
    let neg = y_true.len() as f64 - pos;
    if pos == 0.0 || neg == 0.0 {
        return Err(DsmlError::invalid(
            "ROC needs both positive and negative samples",
        ));
    }
    let (mut tp, mut fp) = (0.0, 0.0);
    let mut fpr = vec![0.0];
    let mut tpr = vec![0.0];
    let mut thr = vec![f64::INFINITY];
    let mut i = 0;
    while i < idx.len() {
        let s = scores[idx[i]];
        while i < idx.len() && scores[idx[i]] == s {
            if y_true[idx[i]] == pos_label {
                tp += 1.0;
            } else {
                fp += 1.0;
            }
            i += 1;
        }
        fpr.push(fp / neg);
        tpr.push(tp / pos);
        thr.push(s);
    }
    Ok((fpr, tpr, thr))
}

/// Area under a curve by the trapezoid rule.
pub fn auc(x: &[f64], y: &[f64]) -> f64 {
    x.windows(2)
        .zip(y.windows(2))
        .map(|(a, b)| (a[1] - a[0]) * (b[0] + b[1]) / 2.0)
        .sum::<f64>()
        .abs()
}

/// Binary ROC-AUC from positive-class scores.
pub fn roc_auc_score(y_true: &[f64], scores: &[f64], pos_label: f64) -> Result<f64> {
    let (f, t, _) = roc_curve(y_true, scores, pos_label)?;
    Ok(auc(&f, &t))
}

/// Multi-class one-vs-rest macro ROC-AUC from a probability matrix (columns = `classes`).
pub fn roc_auc_ovr(y_true: &[f64], proba: &Matrix, classes: &[f64]) -> Result<f64> {
    if proba.ncols() != classes.len() {
        return Err(DsmlError::shape(
            "roc_auc_ovr",
            classes.len(),
            proba.ncols(),
        ));
    }
    let mut s = 0.0;
    let mut n = 0.0f64;
    for (j, c) in classes.iter().enumerate() {
        let yb: Vec<f64> = y_true
            .iter()
            .map(|v| if v == c { 1.0 } else { 0.0 })
            .collect();
        if yb.contains(&1.0) && yb.contains(&0.0) {
            s += roc_auc_score(&yb, &proba.col(j), 1.0)?;
            n += 1.0;
        }
    }
    Ok(s / n.max(1.0))
}

/// Precision–recall curve: (precision, recall, thresholds).
pub fn precision_recall_curve(
    y_true: &[f64],
    scores: &[f64],
    pos_label: f64,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    check(y_true, scores)?;
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    idx.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let pos = y_true.iter().filter(|v| **v == pos_label).count() as f64;
    if pos == 0.0 {
        return Err(DsmlError::invalid(
            "precision-recall curve needs positive samples",
        ));
    }
    let (mut tp, mut fp) = (0.0, 0.0);
    let (mut p, mut r, mut t) = (vec![], vec![], vec![]);
    let mut i = 0;
    while i < idx.len() {
        let s = scores[idx[i]];
        while i < idx.len() && scores[idx[i]] == s {
            if y_true[idx[i]] == pos_label {
                tp += 1.0
            } else {
                fp += 1.0
            }
            i += 1;
        }
        p.push(tp / (tp + fp));
        r.push(tp / pos);
        t.push(s);
    }
    Ok((p, r, t))
}

/// Average precision (area under the step-wise PR curve) = PR-AUC.
pub fn average_precision_score(y_true: &[f64], scores: &[f64], pos_label: f64) -> Result<f64> {
    let (p, r, _) = precision_recall_curve(y_true, scores, pos_label)?;
    let mut prev_r = 0.0;
    let mut ap = 0.0;
    for (pi, ri) in p.iter().zip(&r) {
        ap += (ri - prev_r) * pi;
        prev_r = *ri;
    }
    Ok(ap)
}

/// Cross-entropy log loss. `proba` columns follow `classes`.
pub fn log_loss(y_true: &[f64], proba: &Matrix, classes: &[f64]) -> Result<f64> {
    if proba.nrows() != y_true.len() {
        return Err(DsmlError::shape("log_loss", y_true.len(), proba.nrows()));
    }
    let eps = 1e-15;
    let mut s = 0.0;
    for (i, y) in y_true.iter().enumerate() {
        let j = classes
            .iter()
            .position(|c| c == y)
            .ok_or_else(|| DsmlError::invalid(format!("label {y} not in classes")))?;
        let row_sum: f64 = proba.row(i).iter().sum();
        s -= (proba.get(i, j) / row_sum).clamp(eps, 1.0 - eps).ln();
    }
    Ok(s / y_true.len() as f64)
}

/// Top-k accuracy: true class among the k highest-probability classes.
pub fn top_k_accuracy_score(
    y_true: &[f64],
    proba: &Matrix,
    classes: &[f64],
    k: usize,
) -> Result<f64> {
    let mut hits = 0;
    for (i, y) in y_true.iter().enumerate() {
        let mut order: Vec<usize> = (0..classes.len()).collect();
        order.sort_by(|&a, &b| {
            proba
                .get(i, b)
                .partial_cmp(&proba.get(i, a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        if order.iter().take(k).any(|&j| classes[j] == *y) {
            hits += 1;
        }
    }
    Ok(hits as f64 / y_true.len().max(1) as f64)
}

/// Human-readable classification report.
pub fn classification_report(y_true: &[f64], y_pred: &[f64]) -> Result<String> {
    let (labels, s) = precision_recall_fscore_support(y_true, y_pred)?;
    let mut out = format!(
        "{:>12} {:>10} {:>10} {:>10} {:>10}\n",
        "class", "precision", "recall", "f1-score", "support"
    );
    for (l, v) in labels.iter().zip(&s) {
        out.push_str(&format!(
            "{:>12} {:>10.4} {:>10.4} {:>10.4} {:>10}\n",
            l, v[0], v[1], v[2], v[3]
        ));
    }
    out.push_str(&format!(
        "{:>12} {:>10} {:>10} {:>10.4} {:>10}\n",
        "accuracy",
        "",
        "",
        accuracy_score(y_true, y_pred)?,
        y_true.len()
    ));
    out.push_str(&format!(
        "{:>12} {:>10.4} {:>10.4} {:>10.4} {:>10}\n",
        "macro avg",
        precision_score(y_true, y_pred, Average::Macro)?,
        recall_score(y_true, y_pred, Average::Macro)?,
        f1_score(y_true, y_pred, Average::Macro)?,
        y_true.len()
    ));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_values() {
        let t = [0.0, 1.0, 2.0, 0.0, 1.0, 2.0];
        let p = [0.0, 2.0, 1.0, 0.0, 0.0, 1.0];
        assert!((accuracy_score(&t, &p).unwrap() - 1.0 / 3.0).abs() < 1e-12);
        // sklearn: f1_score(t, p, average='macro') = 0.26666...
        assert!((f1_score(&t, &p, Average::Macro).unwrap() - 0.266_666_666_666_666_6).abs() < 1e-9);
        assert!(
            (precision_score(&t, &p, Average::Weighted).unwrap() - 0.222_222_222_222_222_2).abs()
                < 1e-9
        );
        let yb = [0.0, 0.0, 1.0, 1.0];
        let sc = [0.1, 0.4, 0.35, 0.8];
        assert!((roc_auc_score(&yb, &sc, 1.0).unwrap() - 0.75).abs() < 1e-12);
        assert!(
            (average_precision_score(&yb, &sc, 1.0).unwrap() - 0.833_333_333_333_333_4).abs()
                < 1e-9
        );
        let mcc = matthews_corrcoef(&[1.0, 1.0, 1.0, 0.0], &[1.0, 0.0, 1.0, 1.0]).unwrap();
        assert!((mcc + 0.333_333_333_333_333_3).abs() < 1e-9);
        let k = cohen_kappa_score(&[0.0, 1.0, 0.0, 1.0], &[0.0, 1.0, 1.0, 1.0]).unwrap();
        assert!((k - 0.5).abs() < 1e-12);
        let pr = Matrix::from_rows(vec![vec![0.9, 0.1], vec![0.2, 0.8]]).unwrap();
        let ll = log_loss(&[0.0, 1.0], &pr, &[0.0, 1.0]).unwrap();
        assert!((ll - (-(0.9f64.ln() + 0.8f64.ln()) / 2.0)).abs() < 1e-12);
        assert!(classification_report(&t, &p).unwrap().contains("macro avg"));
    }
}
