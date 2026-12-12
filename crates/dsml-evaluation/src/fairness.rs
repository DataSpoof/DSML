//! Fairness metrics across a sensitive attribute (group labels).

use std::collections::BTreeMap;

/// Per-group rates.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupRates {
    pub count: usize,
    pub selection_rate: f64,
    pub true_positive_rate: f64,
    pub false_positive_rate: f64,
    pub accuracy: f64,
}

/// Compute per-group rates for binary predictions (`pos_label` = favourable outcome).
pub fn group_rates(
    y_true: &[f64],
    y_pred: &[f64],
    groups: &[String],
    pos_label: f64,
) -> BTreeMap<String, GroupRates> {
    let mut acc: BTreeMap<String, [f64; 6]> = BTreeMap::new(); // n, sel, tp, pos, fp, neg  (+correct via n - errors)
    let mut correct: BTreeMap<String, f64> = BTreeMap::new();
    for ((t, p), g) in y_true.iter().zip(y_pred).zip(groups) {
        let e = acc.entry(g.clone()).or_insert([0.0; 6]);
        e[0] += 1.0;
        let pp = *p == pos_label;
        let tp = *t == pos_label;
        if pp {
            e[1] += 1.0;
        }
        if tp {
            e[3] += 1.0;
            if pp {
                e[2] += 1.0;
            }
        } else {
            e[5] += 1.0;
            if pp {
                e[4] += 1.0;
            }
        }
        if t == p {
            *correct.entry(g.clone()).or_insert(0.0) += 1.0;
        }
    }
    acc.into_iter()
        .map(|(g, e)| {
            let c = correct.get(&g).copied().unwrap_or(0.0);
            (
                g,
                GroupRates {
                    count: e[0] as usize,
                    selection_rate: e[1] / e[0],
                    true_positive_rate: if e[3] > 0.0 { e[2] / e[3] } else { 0.0 },
                    false_positive_rate: if e[5] > 0.0 { e[4] / e[5] } else { 0.0 },
                    accuracy: c / e[0],
                },
            )
        })
        .collect()
}

fn spread(rates: &BTreeMap<String, GroupRates>, f: impl Fn(&GroupRates) -> f64) -> f64 {
    let v: Vec<f64> = rates.values().map(f).collect();
    v.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - v.iter().cloned().fold(f64::INFINITY, f64::min)
}

/// Demographic parity difference (max − min selection rate).
pub fn demographic_parity_difference(y_pred: &[f64], groups: &[String], pos_label: f64) -> f64 {
    let r = group_rates(y_pred, y_pred, groups, pos_label);
    spread(&r, |g| g.selection_rate)
}

/// Disparate impact ratio (min / max selection rate); < 0.8 fails the "four-fifths rule".
pub fn disparate_impact_ratio(y_pred: &[f64], groups: &[String], pos_label: f64) -> f64 {
    let r = group_rates(y_pred, y_pred, groups, pos_label);
    let v: Vec<f64> = r.values().map(|g| g.selection_rate).collect();
    let mx = v.iter().cloned().fold(0.0, f64::max);
    if mx == 0.0 {
        1.0
    } else {
        v.iter().cloned().fold(f64::INFINITY, f64::min) / mx
    }
}

/// Equal opportunity difference (spread of true-positive rates).
pub fn equal_opportunity_difference(
    y_true: &[f64],
    y_pred: &[f64],
    groups: &[String],
    pos_label: f64,
) -> f64 {
    spread(&group_rates(y_true, y_pred, groups, pos_label), |g| {
        g.true_positive_rate
    })
}

/// Equalized odds difference (max of TPR and FPR spreads).
pub fn equalized_odds_difference(
    y_true: &[f64],
    y_pred: &[f64],
    groups: &[String],
    pos_label: f64,
) -> f64 {
    let r = group_rates(y_true, y_pred, groups, pos_label);
    spread(&r, |g| g.true_positive_rate).max(spread(&r, |g| g.false_positive_rate))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn values() {
        let g: Vec<String> = ["a", "a", "b", "b"].iter().map(|s| s.to_string()).collect();
        let p = [1.0, 1.0, 1.0, 0.0];
        assert!((demographic_parity_difference(&p, &g, 1.0) - 0.5).abs() < 1e-12);
        assert!((disparate_impact_ratio(&p, &g, 1.0) - 0.5).abs() < 1e-12);
        let t = [1.0, 0.0, 1.0, 1.0];
        assert!((equal_opportunity_difference(&t, &p, &g, 1.0) - 0.5).abs() < 1e-12);
        assert!(equalized_odds_difference(&t, &p, &g, 1.0) >= 0.5);
    }
}
