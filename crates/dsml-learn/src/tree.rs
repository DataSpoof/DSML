//! CART decision trees for classification (gini / entropy / log_loss) and regression
//! (squared_error / absolute_error / friedman_mse), with best or random ("extra")
//! splitters, sample weights, max_features, depth / leaf constraints, minimal
//! cost-complexity pruning (`ccp_alpha`) and impurity-based feature importances.

use crate::common::*;
use dsml_core::{DsmlError, Estimator, Matrix, Result, Rng};

/// One node of a fitted tree (leaf when `feature == usize::MAX`).
#[derive(Clone, Debug, PartialEq, dsml_derive::State)]
pub struct Node {
    pub feature: usize,
    pub threshold: f64,
    pub left: usize,
    pub right: usize,
    /// Class probabilities (classification) or `[mean]` (regression).
    pub value: Vec<f64>,
    pub impurity: f64,
    pub weighted_n: f64,
}
impl Node {
    pub fn is_leaf(&self) -> bool {
        self.feature == usize::MAX
    }
}

/// Growth parameters shared by trees and forests.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct TreeParams {
    pub criterion: String,
    pub splitter: String,
    pub max_depth: Option<usize>,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    pub max_features: String,
    pub min_impurity_decrease: f64,
    pub max_leaf_nodes: Option<usize>,
    pub ccp_alpha: f64,
}
impl TreeParams {
    fn classification() -> Self {
        TreeParams {
            criterion: "gini".into(),
            splitter: "best".into(),
            max_depth: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: "all".into(),
            min_impurity_decrease: 0.0,
            max_leaf_nodes: None,
            ccp_alpha: 0.0,
        }
    }
    fn regression() -> Self {
        TreeParams {
            criterion: "squared_error".into(),
            ..TreeParams::classification()
        }
    }
    /// Resolve `max_features` ("all", "sqrt", "log2", integer, or fraction in (0,1]).
    pub fn n_features_to_try(&self, d: usize) -> usize {
        let k = match self.max_features.as_str() {
            "all" | "None" | "none" | "" => d,
            "sqrt" => (d as f64).sqrt().floor() as usize,
            "log2" => (d as f64).log2().floor() as usize,
            s => match s.parse::<f64>() {
                Ok(v) if v > 0.0 && v <= 1.0 && s.contains('.') => (v * d as f64).floor() as usize,
                Ok(v) if v >= 1.0 => v as usize,
                _ => d,
            },
        };
        k.clamp(1, d.max(1))
    }
}

pub(crate) enum Target<'a> {
    Class { y: &'a [usize], k: usize },
    Reg { y: &'a [f64] },
}

/// The fitted tree structure (usable directly by ensembles).
#[derive(Clone, Debug, Default, PartialEq, dsml_derive::State)]
pub struct Tree {
    pub nodes: Vec<Node>,
    pub n_features: usize,
    pub importances: Vec<f64>,
}

impl Tree {
    /// Leaf index reached by a sample.
    pub fn apply_row(&self, x: &[f64]) -> usize {
        let mut i = 0;
        loop {
            let n = &self.nodes[i];
            if n.is_leaf() {
                return i;
            }
            // NaN goes left (treated like the smallest value)
            i = if x[n.feature].is_nan() || x[n.feature] <= n.threshold {
                n.left
            } else {
                n.right
            };
        }
    }
    pub fn predict_row(&self, x: &[f64]) -> &[f64] {
        &self.nodes[self.apply_row(x)].value
    }
    pub fn depth(&self) -> usize {
        fn d(t: &Tree, i: usize) -> usize {
            let n = &t.nodes[i];
            if n.is_leaf() {
                0
            } else {
                1 + d(t, n.left).max(d(t, n.right))
            }
        }
        if self.nodes.is_empty() {
            0
        } else {
            d(self, 0)
        }
    }
    pub fn n_leaves(&self) -> usize {
        self.nodes.iter().filter(|n| n.is_leaf()).count()
    }

    pub(crate) fn build(
        x: &Matrix,
        target: &Target,
        w: &[f64],
        idx: Vec<usize>,
        p: &TreeParams,
        rng: &mut Rng,
    ) -> Result<Tree> {
        let d = x.ncols();
        let mut t = Tree {
            nodes: Vec::new(),
            n_features: d,
            importances: vec![0.0; d],
        };
        let mtry = p.n_features_to_try(d);
        let total_w: f64 = idx.iter().map(|&i| w[i]).sum();
        // stack of (node id, sample indices, depth)
        let root_val = node_value(target, w, &idx);
        t.nodes.push(Node {
            feature: usize::MAX,
            threshold: 0.0,
            left: 0,
            right: 0,
            impurity: impurity(target, w, &idx, &p.criterion),
            value: root_val,
            weighted_n: total_w,
        });
        let mut stack = vec![(0usize, idx, 0usize)];
        let mut leaves = 1usize;
        while let Some((nid, samples, depth)) = stack.pop() {
            let node_imp = t.nodes[nid].impurity;
            let can_split = samples.len() >= p.min_samples_split
                && samples.len() >= 2 * p.min_samples_leaf
                && p.max_depth.map(|m| depth < m).unwrap_or(true)
                && node_imp > 1e-12
                && p.max_leaf_nodes.map(|m| leaves < m).unwrap_or(true);
            if !can_split {
                continue;
            }
            let feats: Vec<usize> = if mtry < d {
                rng.sample_without_replacement(d, mtry)
            } else {
                (0..d).collect()
            };
            let best = find_split(x, target, w, &samples, &feats, p, rng);
            let Some((f, thr, gain)) = best else { continue };
            let wn = t.nodes[nid].weighted_n;
            let weighted_decrease = wn / total_w * gain;
            if weighted_decrease < p.min_impurity_decrease || gain < -1e-12 {
                continue;
            }
            let (l, r): (Vec<usize>, Vec<usize>) = samples
                .iter()
                .partition(|&&i| x.get(i, f).is_nan() || x.get(i, f) <= thr);
            if l.len() < p.min_samples_leaf || r.len() < p.min_samples_leaf {
                continue;
            }
            t.importances[f] += weighted_decrease;
            let mk = |s: &Vec<usize>| Node {
                feature: usize::MAX,
                threshold: 0.0,
                left: 0,
                right: 0,
                impurity: impurity(target, w, s, &p.criterion),
                value: node_value(target, w, s),
                weighted_n: s.iter().map(|&i| w[i]).sum(),
            };
            let (ln, rn) = (mk(&l), mk(&r));
            let li = t.nodes.len();
            t.nodes.push(ln);
            t.nodes.push(rn);
            let node = &mut t.nodes[nid];
            node.feature = f;
            node.threshold = thr;
            node.left = li;
            node.right = li + 1;
            leaves += 1;
            stack.push((li + 1, r, depth + 1));
            stack.push((li, l, depth + 1));
        }
        if p.ccp_alpha > 0.0 {
            t.prune(p.ccp_alpha, total_w);
        }
        let s: f64 = t.importances.iter().sum();
        if s > 0.0 {
            t.importances.iter_mut().for_each(|v| *v /= s);
        }
        Ok(t)
    }

    /// Minimal cost-complexity pruning: repeatedly collapse the weakest link while its
    /// effective alpha ≤ `alpha`.
    fn prune(&mut self, alpha: f64, total_w: f64) {
        loop {
            // (subtree risk, leaves) for every node
            let n = self.nodes.len();
            let mut risk = vec![0.0; n];
            let mut leaves = vec![0usize; n];
            fn walk(t: &Tree, i: usize, total: f64, risk: &mut [f64], leaves: &mut [usize]) {
                let nd = &t.nodes[i];
                if nd.is_leaf() {
                    risk[i] = nd.impurity * nd.weighted_n / total;
                    leaves[i] = 1;
                } else {
                    walk(t, nd.left, total, risk, leaves);
                    walk(t, nd.right, total, risk, leaves);
                    risk[i] = risk[nd.left] + risk[nd.right];
                    leaves[i] = leaves[nd.left] + leaves[nd.right];
                }
            }
            walk(self, 0, total_w, &mut risk, &mut leaves);
            let mut weakest: Option<(f64, usize)> = None;
            let mut reachable = vec![false; n];
            let mut st = vec![0];
            while let Some(i) = st.pop() {
                reachable[i] = true;
                if !self.nodes[i].is_leaf() {
                    st.push(self.nodes[i].left);
                    st.push(self.nodes[i].right);
                }
            }
            for i in 0..n {
                let nd = &self.nodes[i];
                if !reachable[i] || nd.is_leaf() {
                    continue;
                }
                let r_node = nd.impurity * nd.weighted_n / total_w;
                let a = (r_node - risk[i]) / (leaves[i] as f64 - 1.0);
                if weakest.map(|w| a < w.0).unwrap_or(true) {
                    weakest = Some((a, i));
                }
            }
            match weakest {
                Some((a, i)) if a <= alpha => self.nodes[i].feature = usize::MAX,
                _ => break,
            }
        }
    }
}

fn node_value(t: &Target, w: &[f64], idx: &[usize]) -> Vec<f64> {
    match t {
        Target::Class { y, k } => {
            let mut c = vec![0.0; *k];
            for &i in idx {
                c[y[i]] += w[i];
            }
            let s: f64 = c.iter().sum();
            if s > 0.0 {
                c.iter_mut().for_each(|v| *v /= s);
            }
            c
        }
        Target::Reg { y } => {
            let sw: f64 = idx.iter().map(|&i| w[i]).sum();
            vec![idx.iter().map(|&i| w[i] * y[i]).sum::<f64>() / sw.max(1e-300)]
        }
    }
}

fn impurity(t: &Target, w: &[f64], idx: &[usize], criterion: &str) -> f64 {
    match t {
        Target::Class { y, k } => {
            let mut c = vec![0.0; *k];
            let mut s = 0.0;
            for &i in idx {
                c[y[i]] += w[i];
                s += w[i];
            }
            class_impurity(&c, s, criterion)
        }
        Target::Reg { y } => {
            if criterion == "absolute_error" {
                let v: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
                let m = dsml_numerical::stats::median(&v);
                v.iter().map(|a| (a - m).abs()).sum::<f64>() / v.len().max(1) as f64
            } else {
                let sw: f64 = idx.iter().map(|&i| w[i]).sum();
                let m = idx.iter().map(|&i| w[i] * y[i]).sum::<f64>() / sw.max(1e-300);
                idx.iter().map(|&i| w[i] * (y[i] - m).powi(2)).sum::<f64>() / sw.max(1e-300)
            }
        }
    }
}

#[inline]
fn class_impurity(c: &[f64], s: f64, criterion: &str) -> f64 {
    if s <= 0.0 {
        return 0.0;
    }
    if criterion == "entropy" || criterion == "log_loss" {
        -c.iter()
            .filter(|v| **v > 0.0)
            .map(|v| {
                let p = v / s;
                p * p.log2()
            })
            .sum::<f64>()
    } else {
        1.0 - c.iter().map(|v| (v / s).powi(2)).sum::<f64>()
    }
}

/// Returns (feature, threshold, impurity decrease) of the best split.
fn find_split(
    x: &Matrix,
    t: &Target,
    w: &[f64],
    idx: &[usize],
    feats: &[usize],
    p: &TreeParams,
    rng: &mut Rng,
) -> Option<(usize, f64, f64)> {
    let parent = impurity(t, w, idx, &p.criterion);
    let total_w: f64 = idx.iter().map(|&i| w[i]).sum();
    let mut best: Option<(usize, f64, f64)> = None;
    let min_leaf = p.min_samples_leaf.max(1);
    let random = p.splitter == "random";
    let mut order: Vec<usize> = idx.to_vec();
    for &f in feats {
        if random {
            let (lo, hi) = idx
                .iter()
                .map(|&i| x.get(i, f))
                .filter(|v| !v.is_nan())
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
                    (a.min(v), b.max(v))
                });
            if !(hi > lo) {
                continue;
            }
            let thr = rng.uniform(lo, hi);
            let (l, r): (Vec<usize>, Vec<usize>) = idx
                .iter()
                .partition(|&&i| x.get(i, f).is_nan() || x.get(i, f) <= thr);
            if l.len() < min_leaf || r.len() < min_leaf {
                continue;
            }
            let (wl, wr): (f64, f64) =
                (l.iter().map(|&i| w[i]).sum(), r.iter().map(|&i| w[i]).sum());
            let gain = parent
                - (wl * impurity(t, w, &l, &p.criterion) + wr * impurity(t, w, &r, &p.criterion))
                    / total_w;
            if best.map(|b| gain > b.2).unwrap_or(true) {
                best = Some((f, thr, gain));
            }
            continue;
        }
        order.sort_by(|&a, &b| {
            let (va, vb) = (x.get(a, f), x.get(b, f));
            // NaN first (goes left)
            match (va.is_nan(), vb.is_nan()) {
                (true, true) => std::cmp::Ordering::Equal,
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                _ => va.partial_cmp(&vb).expect("finite"),
            }
        });
        let n = order.len();
        match t {
            Target::Class { y, k } => {
                let mut left = vec![0.0; *k];
                let mut right = vec![0.0; *k];
                for &i in &order {
                    right[y[i]] += w[i];
                }
                let (mut wl, mut wr) = (0.0, total_w);
                for pos in 0..n - 1 {
                    let i = order[pos];
                    left[y[i]] += w[i];
                    right[y[i]] -= w[i];
                    wl += w[i];
                    wr -= w[i];
                    let (v, vn) = (x.get(i, f), x.get(order[pos + 1], f));
                    if pos + 1 < min_leaf
                        || n - pos - 1 < min_leaf
                        || v == vn
                        || (v.is_nan() && vn.is_nan())
                    {
                        continue;
                    }
                    let gain = parent
                        - (wl * class_impurity(&left, wl, &p.criterion)
                            + wr * class_impurity(&right, wr, &p.criterion))
                            / total_w;
                    if best.map(|b| gain > b.2 + 1e-12).unwrap_or(true) {
                        let thr = if v.is_nan() {
                            f64::MIN
                        } else {
                            v + (vn - v) / 2.0
                        };
                        let thr = if thr >= vn { v } else { thr };
                        best = Some((f, thr, gain));
                    }
                }
            }
            Target::Reg { y } => {
                if p.criterion == "absolute_error" {
                    // exact MAE search is O(n²); evaluate quantile candidate thresholds
                    let vals: Vec<f64> = order
                        .iter()
                        .map(|&i| x.get(i, f))
                        .filter(|v| !v.is_nan())
                        .collect();
                    for q in 1..16 {
                        let thr = vals[(vals.len() * q / 16).min(vals.len() - 1)];
                        let (l, r): (Vec<usize>, Vec<usize>) = idx
                            .iter()
                            .partition(|&&i| x.get(i, f).is_nan() || x.get(i, f) <= thr);
                        if l.len() < min_leaf || r.len() < min_leaf {
                            continue;
                        }
                        let gain = parent
                            - (l.len() as f64 * impurity(t, w, &l, "absolute_error")
                                + r.len() as f64 * impurity(t, w, &r, "absolute_error"))
                                / idx.len() as f64;
                        if best.map(|b| gain > b.2).unwrap_or(true) {
                            best = Some((f, thr, gain));
                        }
                    }
                    continue;
                }
                let (mut sl, mut sl2, mut wl) = (0.0, 0.0, 0.0);
                let (mut sr, mut sr2) = (0.0, 0.0);
                for &i in &order {
                    sr += w[i] * y[i];
                    sr2 += w[i] * y[i] * y[i];
                }
                let mut wr = total_w;
                for pos in 0..n - 1 {
                    let i = order[pos];
                    let (wy, wy2) = (w[i] * y[i], w[i] * y[i] * y[i]);
                    sl += wy;
                    sl2 += wy2;
                    sr -= wy;
                    sr2 -= wy2;
                    wl += w[i];
                    wr -= w[i];
                    let (v, vn) = (x.get(i, f), x.get(order[pos + 1], f));
                    if pos + 1 < min_leaf
                        || n - pos - 1 < min_leaf
                        || v == vn
                        || (v.is_nan() && vn.is_nan())
                        || wl <= 0.0
                        || wr <= 0.0
                    {
                        continue;
                    }
                    let gain = if p.criterion == "friedman_mse" {
                        let diff = sl / wl - sr / wr;
                        wl * wr * diff * diff / (total_w * total_w)
                    } else {
                        let imp_l = sl2 / wl - (sl / wl).powi(2);
                        let imp_r = sr2 / wr - (sr / wr).powi(2);
                        parent - (wl * imp_l + wr * imp_r) / total_w
                    };
                    if best.map(|b| gain > b.2 + 1e-12).unwrap_or(true) {
                        let thr = if v.is_nan() {
                            f64::MIN
                        } else {
                            v + (vn - v) / 2.0
                        };
                        let thr = if thr >= vn { v } else { thr };
                        best = Some((f, thr, gain));
                    }
                }
            }
        }
    }
    best
}

macro_rules! tree_estimator {
    ($ty:ident, $name:expr, $classifier:expr) => {
        /// CART decision tree.
        #[derive(Clone, Debug, dsml_derive::State)]
        pub struct $ty {
            pub criterion: String,
            pub splitter: String,
            pub max_depth: Option<usize>,
            pub min_samples_split: usize,
            pub min_samples_leaf: usize,
            pub max_features: String,
            pub min_impurity_decrease: f64,
            pub max_leaf_nodes: Option<usize>,
            pub ccp_alpha: f64,
            pub random_state: Option<u64>,
            pub tree_: Tree,
            classes: Vec<f64>,
            fitted: bool,
        }
        impl Default for $ty {
            fn default() -> Self {
                let p = if $classifier { TreeParams::classification() } else { TreeParams::regression() };
                $ty {
                    criterion: p.criterion,
                    splitter: p.splitter,
                    max_depth: p.max_depth,
                    min_samples_split: p.min_samples_split,
                    min_samples_leaf: p.min_samples_leaf,
                    max_features: p.max_features,
                    min_impurity_decrease: p.min_impurity_decrease,
                    max_leaf_nodes: p.max_leaf_nodes,
                    ccp_alpha: p.ccp_alpha,
                    random_state: Some(0),
                    tree_: Tree::default(),
                    classes: vec![],
                    fitted: false,
                }
            }
        }
        impl $ty {
            pub fn new() -> Self {
                Self::default()
            }
            pub fn with_max_depth(mut self, d: usize) -> Self {
                self.max_depth = Some(d);
                self
            }
            pub fn params(&self) -> TreeParams {
                TreeParams {
                    criterion: self.criterion.clone(),
                    splitter: self.splitter.clone(),
                    max_depth: self.max_depth,
                    min_samples_split: self.min_samples_split,
                    min_samples_leaf: self.min_samples_leaf,
                    max_features: self.max_features.clone(),
                    min_impurity_decrease: self.min_impurity_decrease,
                    max_leaf_nodes: self.max_leaf_nodes,
                    ccp_alpha: self.ccp_alpha,
                }
            }
            pub(crate) fn from_tree(tree: Tree, classes: Vec<f64>) -> Self {
                let mut s = Self::default();
                s.tree_ = tree;
                s.classes = classes;
                s.fitted = true;
                s
            }
            /// Fit with per-sample weights.
            pub fn fit_weighted(&mut self, x: &Matrix, y: &[f64], w: &[f64]) -> Result<()> {
                if w.len() != y.len() {
                    return Err(DsmlError::shape("sample_weight", y.len(), w.len()));
                }
                let mut rng = Rng::from_option(self.random_state);
                let idx: Vec<usize> = (0..y.len()).filter(|&i| w[i] > 0.0).collect();
                if $classifier {
                    let (classes, enc) = prepare_classification_allow_nan(x, y)?;
                    self.tree_ = Tree::build(x, &Target::Class { y: &enc, k: classes.len() }, w, idx, &self.params(), &mut rng)?;
                    self.classes = classes;
                } else {
                    check_xy_allow_nan(x, y)?;
                    self.tree_ = Tree::build(x, &Target::Reg { y }, w, idx, &self.params(), &mut rng)?;
                }
                self.fitted = true;
                Ok(())
            }
            /// Leaf index for every sample.
            pub fn apply(&self, x: &Matrix) -> Result<Vec<usize>> {
                check_fitted_predict_allow_nan(x, self.fitted.then_some(self.tree_.n_features), $name)?;
                Ok(x.rows_iter().map(|r| self.tree_.apply_row(r)).collect())
            }
            /// Text rendering of the tree (`export_text`).
            pub fn export_text(&self, feature_names: Option<&[String]>) -> String {
                let mut s = String::new();
                fn rec(t: &Tree, i: usize, depth: usize, names: Option<&[String]>, classes: &[f64], s: &mut String) {
                    let n = &t.nodes[i];
                    let pad = "|   ".repeat(depth);
                    if n.is_leaf() {
                        let v = if classes.is_empty() { format!("value: {:.4}", n.value[0]) } else { format!("class: {}", classes[crate::common::argmax(&n.value)]) };
                        s.push_str(&format!("{pad}|--- {v}\n"));
                        return;
                    }
                    let fname = names.and_then(|nm| nm.get(n.feature).cloned()).unwrap_or_else(|| format!("feature_{}", n.feature));
                    s.push_str(&format!("{pad}|--- {fname} <= {:.4}\n", n.threshold));
                    rec(t, n.left, depth + 1, names, classes, s);
                    s.push_str(&format!("{pad}|--- {fname} >  {:.4}\n", n.threshold));
                    rec(t, n.right, depth + 1, names, classes, s);
                }
                if self.fitted {
                    rec(&self.tree_, 0, 0, feature_names, &self.classes, &mut s);
                }
                s
            }
        }
        hyper_params!($ty, $name; criterion: string, splitter: string, max_depth: opt_usize, min_samples_split: usize, min_samples_leaf: usize, max_features: string, min_impurity_decrease: f64, max_leaf_nodes: opt_usize, ccp_alpha: f64, random_state: opt_u64);
        impl Estimator for $ty {
            fn name(&self) -> &'static str {
                $name
            }
            fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
                self.fit_weighted(x, y, &vec![1.0; y.len()])
            }
            fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
                check_fitted_predict_allow_nan(x, self.fitted.then_some(self.tree_.n_features), $name)?;
                Ok(x.rows_iter().map(|r| { let v = self.tree_.predict_row(r); if $classifier { self.classes[argmax(v)] } else { v[0] } }).collect())
            }
            fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
                if !$classifier {
                    return Err(DsmlError::unsupported("regressors have no predict_proba"));
                }
                check_fitted_predict_allow_nan(x, self.fitted.then_some(self.tree_.n_features), $name)?;
                let k = self.classes.len();
                let mut m = Matrix::zeros(x.nrows(), k);
                for (r, row) in x.rows_iter().enumerate() {
                    m.row_mut(r).copy_from_slice(self.tree_.predict_row(row));
                }
                Ok(m)
            }
            fn classes(&self) -> &[f64] {
                &self.classes
            }
            fn is_classifier(&self) -> bool {
                $classifier
            }
            fn feature_importances(&self) -> Option<Vec<f64>> {
                self.fitted.then(|| self.tree_.importances.clone())
            }
            fn n_features_in(&self) -> Option<usize> {
                self.fitted.then_some(self.tree_.n_features)
            }
            estimator_common!(Estimator);
        }
    };
}

tree_estimator!(DecisionTreeClassifier, "DecisionTreeClassifier", true);
tree_estimator!(DecisionTreeRegressor, "DecisionTreeRegressor", false);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn xor_and_regression() {
        let x = Matrix::from_rows(vec![
            vec![0.0, 0.0],
            vec![0.0, 1.0],
            vec![1.0, 0.0],
            vec![1.0, 1.0],
        ])
        .unwrap();
        let y = vec![0.0, 1.0, 1.0, 0.0];
        let mut t = DecisionTreeClassifier::new();
        t.fit(&x, &y).unwrap();
        assert_eq!(t.predict(&x).unwrap(), y);
        assert_eq!(t.tree_.depth(), 2);
        assert!(t.export_text(None).contains("feature_"));
        let mut rng = Rng::new(0);
        let xr = Matrix::from_fn(300, 2, |_, _| rng.uniform(-3.0, 3.0));
        let yr: Vec<f64> = xr.rows_iter().map(|r| r[0].sin() * 3.0).collect();
        let mut r = DecisionTreeRegressor::new().with_max_depth(6);
        r.fit(&xr, &yr).unwrap();
        assert!(r.score(&xr, &yr).unwrap() > 0.95);
        let imp = r.feature_importances().unwrap();
        assert!(imp[0] > 0.9, "{imp:?}");
        let mut pruned = DecisionTreeRegressor::new();
        pruned.ccp_alpha = 0.05;
        pruned.fit(&xr, &yr).unwrap();
        let mut full = DecisionTreeRegressor::new();
        full.fit(&xr, &yr).unwrap();
        // pruning keeps reachable leaves strictly fewer
        let reach = |t: &Tree| {
            let mut c = 0;
            let mut st = vec![0];
            while let Some(i) = st.pop() {
                if t.nodes[i].is_leaf() {
                    c += 1
                } else {
                    st.push(t.nodes[i].left);
                    st.push(t.nodes[i].right)
                }
            }
            c
        };
        assert!(reach(&pruned.tree_) < reach(&full.tree_));
        let mut extra = DecisionTreeClassifier::new();
        extra.splitter = "random".into();
        extra
            .fit(
                &xr,
                &xr.rows_iter()
                    .map(|r| if r[0] > 0.0 { 1.0 } else { 0.0 })
                    .collect::<Vec<_>>(),
            )
            .unwrap();
    }
    #[test]
    fn handles_nan_features() {
        let x = Matrix::from_rows(vec![
            vec![f64::NAN],
            vec![1.0],
            vec![2.0],
            vec![10.0],
            vec![11.0],
        ])
        .unwrap();
        let y = vec![0.0, 0.0, 0.0, 1.0, 1.0];
        let mut t = DecisionTreeClassifier::new();
        t.fit(&x, &y).unwrap();
        assert_eq!(t.predict(&x).unwrap(), y);
    }
}
