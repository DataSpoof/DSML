//! Histogram-based gradient boosting (LightGBM / sklearn `HistGradientBoosting*`
//! style): quantile binning (≤ 255 bins), leaf-wise best-first growth with
//! `max_leaf_nodes`, second-order (gradient + hessian) gains with L2
//! regularisation, histogram subtraction, native missing-value handling (learned
//! direction per split), parallel histogram construction and early stopping.

use crate::common::*;
use dsml_core::parallel::{default_threads, par_range};
use dsml_core::{DsmlError, Estimator, Matrix, Result, Rng};

/// Per-feature bin edges; value v goes to bin = #edges < v; NaN → missing bin.
#[derive(Clone, Debug, PartialEq, dsml_derive::State)]
pub struct Binner {
    pub edges: Vec<Vec<f64>>,
}
impl Binner {
    pub fn fit(x: &Matrix, max_bins: usize) -> Self {
        let edges = (0..x.ncols())
            .map(|j| {
                let mut v: Vec<f64> = x.col(j).into_iter().filter(|a| !a.is_nan()).collect();
                v.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
                v.dedup();
                if v.len() <= max_bins {
                    v.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect()
                } else {
                    let mut e: Vec<f64> = (1..max_bins)
                        .map(|i| {
                            dsml_numerical::stats::quantile_sorted(&v, i as f64 / max_bins as f64)
                        })
                        .collect();
                    e.dedup();
                    e
                }
            })
            .collect();
        Binner { edges }
    }
    pub fn n_bins(&self, f: usize) -> usize {
        self.edges[f].len() + 1
    }
    #[inline]
    pub fn bin(&self, f: usize, v: f64) -> u16 {
        if v.is_nan() {
            return u16::MAX;
        }
        self.edges[f].partition_point(|e| *e < v) as u16
    }
    pub fn transform(&self, x: &Matrix) -> Vec<Vec<u16>> {
        // column-major binned data
        (0..x.ncols())
            .map(|f| (0..x.nrows()).map(|i| self.bin(f, x.get(i, f))).collect())
            .collect()
    }
}

/// Node of a histogram tree.
#[derive(Clone, Debug, PartialEq, dsml_derive::State)]
pub struct HNode {
    pub feature: usize,
    pub bin_threshold: u16,
    pub missing_left: bool,
    pub left: usize,
    pub right: usize,
    pub value: f64,
    pub leaf: bool,
}

/// A fitted histogram tree.
#[derive(Clone, Debug, PartialEq, Default, dsml_derive::State)]
pub struct HTree {
    pub nodes: Vec<HNode>,
}
impl HTree {
    #[inline]
    fn predict_binned(&self, bins: &[u16]) -> f64 {
        let mut i = 0;
        loop {
            let n = &self.nodes[i];
            if n.leaf {
                return n.value;
            }
            let b = bins[n.feature];
            let go_left = if b == u16::MAX {
                n.missing_left
            } else {
                b <= n.bin_threshold
            };
            i = if go_left { n.left } else { n.right };
        }
    }
}

#[derive(Clone, dsml_derive::State)]
struct Hist {
    // per feature: per bin (g, h, count); last slot = missing
    data: Vec<Vec<(f64, f64, u32)>>,
}

struct GrowParams {
    max_leaf_nodes: usize,
    max_depth: Option<usize>,
    min_samples_leaf: usize,
    l2: f64,
    lr: f64,
}

fn build_hist(binned: &[Vec<u16>], nbins: &[usize], idx: &[usize], g: &[f64], h: &[f64]) -> Hist {
    let d = binned.len();
    let threads = if idx.len() * d > 50_000 {
        default_threads()
    } else {
        1
    };
    let data = par_range(d, threads, |f| {
        let mut hf = vec![(0.0, 0.0, 0u32); nbins[f] + 1];
        let col = &binned[f];
        for &i in idx {
            let b = col[i];
            let slot = if b == u16::MAX { nbins[f] } else { b as usize };
            let e = &mut hf[slot];
            e.0 += g[i];
            e.1 += h[i];
            e.2 += 1;
        }
        hf
    });
    Hist { data }
}

fn sub_hist(parent: &Hist, child: &Hist) -> Hist {
    Hist {
        data: parent
            .data
            .iter()
            .zip(&child.data)
            .map(|(p, c)| {
                p.iter()
                    .zip(c)
                    .map(|(a, b)| (a.0 - b.0, a.1 - b.1, a.2 - b.2))
                    .collect()
            })
            .collect(),
    }
}

struct SplitInfo {
    gain: f64,
    feature: usize,
    bin: u16,
    missing_left: bool,
}

fn best_split(hist: &Hist, gt: f64, ht: f64, n: u32, p: &GrowParams) -> Option<SplitInfo> {
    let score = |g: f64, h: f64| g * g / (h + p.l2);
    let parent = score(gt, ht);
    let mut best: Option<SplitInfo> = None;
    for (f, hf) in hist.data.iter().enumerate() {
        let nb = hf.len() - 1;
        let miss = hf[nb];
        for missing_left in [false, true] {
            let (mut gl, mut hl, mut nl) = if missing_left {
                (miss.0, miss.1, miss.2)
            } else {
                (0.0, 0.0, 0)
            };
            for b in 0..nb.saturating_sub(1) {
                gl += hf[b].0;
                hl += hf[b].1;
                nl += hf[b].2;
                let nr = n - nl;
                if (nl as usize) < p.min_samples_leaf || (nr as usize) < p.min_samples_leaf {
                    continue;
                }
                let (gr, hr) = (gt - gl, ht - hl);
                let gain = score(gl, hl) + score(gr, hr) - parent;
                if gain > best.as_ref().map(|s| s.gain).unwrap_or(1e-12) {
                    best = Some(SplitInfo {
                        gain,
                        feature: f,
                        bin: b as u16,
                        missing_left,
                    });
                }
            }
            if miss.2 == 0 {
                break; // no missing values: direction irrelevant
            }
        }
    }
    best
}

fn grow_tree(
    binned: &[Vec<u16>],
    nbins: &[usize],
    idx: Vec<usize>,
    g: &[f64],
    h: &[f64],
    p: &GrowParams,
) -> HTree {
    struct Leaf {
        node: usize,
        idx: Vec<usize>,
        hist: Hist,
        g: f64,
        h: f64,
        depth: usize,
        split: Option<SplitInfo>,
    }
    let leaf_value = |gs: f64, hs: f64| -p.lr * gs / (hs + p.l2);
    let (gt, ht): (f64, f64) = idx
        .iter()
        .fold((0.0, 0.0), |(a, b), &i| (a + g[i], b + h[i]));
    let hist = build_hist(binned, nbins, &idx, g, h);
    let mut tree = HTree {
        nodes: vec![HNode {
            feature: 0,
            bin_threshold: 0,
            missing_left: false,
            left: 0,
            right: 0,
            value: leaf_value(gt, ht),
            leaf: true,
        }],
    };
    let mut root = Leaf {
        node: 0,
        split: None,
        g: gt,
        h: ht,
        depth: 0,
        idx,
        hist,
    };
    let can_split = |l: &Leaf| {
        p.max_depth.map(|m| l.depth < m).unwrap_or(true) && l.idx.len() >= 2 * p.min_samples_leaf
    };
    if can_split(&root) {
        root.split = best_split(&root.hist, root.g, root.h, root.idx.len() as u32, p);
    }
    let mut leaves = vec![root];
    let mut n_leaves = 1;
    while n_leaves < p.max_leaf_nodes {
        // best-first: pick the leaf with the largest gain
        let Some(pos) = leaves
            .iter()
            .enumerate()
            .filter(|(_, l)| l.split.is_some())
            .max_by(|a, b| {
                a.1.split
                    .as_ref()
                    .expect("some")
                    .gain
                    .partial_cmp(&b.1.split.as_ref().expect("some").gain)
                    .expect("finite")
            })
            .map(|(i, _)| i)
        else {
            break;
        };
        let leaf = leaves.swap_remove(pos);
        let s = leaf.split.expect("has split");
        let col = &binned[s.feature];
        let (li, ri): (Vec<usize>, Vec<usize>) = leaf.idx.iter().partition(|&&i| {
            let b = col[i];
            if b == u16::MAX {
                s.missing_left
            } else {
                b <= s.bin
            }
        });
        let (small, large_is_left) = if li.len() <= ri.len() {
            (&li, false)
        } else {
            (&ri, true)
        };
        let small_hist = build_hist(binned, nbins, small, g, h);
        let large_hist = sub_hist(&leaf.hist, &small_hist);
        let (lh, rh) = if large_is_left {
            (large_hist, small_hist)
        } else {
            (small_hist, large_hist)
        };
        let sum = |v: &[usize]| v.iter().fold((0.0, 0.0), |(a, b), &i| (a + g[i], b + h[i]));
        let ((lg, lhs), (rg, rhs)) = (sum(&li), sum(&ri));
        let ln = tree.nodes.len();
        tree.nodes.push(HNode {
            feature: 0,
            bin_threshold: 0,
            missing_left: false,
            left: 0,
            right: 0,
            value: leaf_value(lg, lhs),
            leaf: true,
        });
        tree.nodes.push(HNode {
            feature: 0,
            bin_threshold: 0,
            missing_left: false,
            left: 0,
            right: 0,
            value: leaf_value(rg, rhs),
            leaf: true,
        });
        let nd = &mut tree.nodes[leaf.node];
        nd.leaf = false;
        nd.feature = s.feature;
        nd.bin_threshold = s.bin;
        nd.missing_left = s.missing_left;
        nd.left = ln;
        nd.right = ln + 1;
        n_leaves += 1;
        for (node, idx, hist, gg, hh) in [(ln, li, lh, lg, lhs), (ln + 1, ri, rh, rg, rhs)] {
            let mut l = Leaf {
                node,
                idx,
                hist,
                g: gg,
                h: hh,
                depth: leaf.depth + 1,
                split: None,
            };
            if can_split(&l) {
                l.split = best_split(&l.hist, l.g, l.h, l.idx.len() as u32, p);
            }
            leaves.push(l);
        }
    }
    tree
}

macro_rules! hgb {
    ($ty:ident, $name:expr, $classifier:expr) => {
        /// Histogram-based gradient boosting.
        #[derive(Clone, Debug, dsml_derive::State)]
        pub struct $ty {
            pub learning_rate: f64,
            pub max_iter: usize,
            pub max_leaf_nodes: usize,
            pub max_depth: Option<usize>,
            pub min_samples_leaf: usize,
            pub l2_regularization: f64,
            pub max_bins: usize,
            pub early_stopping: bool,
            pub n_iter_no_change: usize,
            pub validation_fraction: f64,
            pub random_state: Option<u64>,
            pub binner: Option<Binner>,
            /// iterations × trees-per-iteration
            pub trees: Vec<Vec<HTree>>,
            pub baseline: Vec<f64>,
            classes: Vec<f64>,
            n_features: Option<usize>,
        }
        impl Default for $ty {
            fn default() -> Self {
                $ty { learning_rate: 0.1, max_iter: 100, max_leaf_nodes: 31, max_depth: None, min_samples_leaf: 20, l2_regularization: 0.0, max_bins: 255, early_stopping: false, n_iter_no_change: 10, validation_fraction: 0.1, random_state: Some(0), binner: None, trees: vec![], baseline: vec![], classes: vec![], n_features: None }
            }
        }
        hyper_params!($ty, $name; learning_rate: f64, max_iter: usize, max_leaf_nodes: usize, max_depth: opt_usize, min_samples_leaf: usize, l2_regularization: f64, max_bins: usize, early_stopping: bool, n_iter_no_change: usize, validation_fraction: f64, random_state: opt_u64);
        impl $ty {
            pub fn new(max_iter: usize, learning_rate: f64) -> Self {
                $ty { max_iter, learning_rate, ..Default::default() }
            }
            pub fn n_iter(&self) -> usize {
                self.trees.len()
            }
            fn raw(&self, x: &Matrix) -> Matrix {
                let b = self.binner.as_ref().expect("fitted");
                let k = self.baseline.len();
                // Rows are independent: score blocks of rows in parallel. Each row still adds
                // the trees in the same order, so results are identical to a sequential loop.
                const BLOCK: usize = 128;
                let n_blocks = x.nrows().div_ceil(BLOCK);
                let work = x.nrows() * self.trees.len().max(1);
                let threads = if work > 20_000 { default_threads() } else { 1 };
                let blocks = par_range(n_blocks, threads, |bi| {
                    let r0 = bi * BLOCK;
                    let r1 = (r0 + BLOCK).min(x.nrows());
                    let mut out = Vec::with_capacity((r1 - r0) * k);
                    let mut bins = vec![0u16; x.ncols()];
                    for r in r0..r1 {
                        for (j, v) in x.row(r).iter().enumerate() {
                            bins[j] = b.bin(j, *v);
                        }
                        let mut acc = self.baseline.clone();
                        for it in &self.trees {
                            for (a, t) in acc.iter_mut().zip(it) {
                                *a += t.predict_binned(&bins);
                            }
                        }
                        out.extend_from_slice(&acc);
                    }
                    out
                });
                Matrix::from_vec(x.nrows(), k, blocks.concat()).expect("shape")
            }
        }
        impl Estimator for $ty {
            fn name(&self) -> &'static str {
                $name
            }
            fn fit(&mut self, x_all: &Matrix, y_all: &[f64]) -> Result<()> {
                let (classes, enc_all) = if $classifier { prepare_classification_allow_nan(x_all, y_all)? } else { check_xy_allow_nan(x_all, y_all)?; (vec![], vec![]) };
                if self.max_bins < 2 || self.max_bins > 255 {
                    return Err(DsmlError::param("max_bins", "must be in [2, 255]"));
                }
                let mut rng = Rng::from_option(self.random_state);
                let n_all = x_all.nrows();
                let (tr, va): (Vec<usize>, Vec<usize>) = if self.early_stopping && n_all > 20 {
                    let p = rng.permutation(n_all);
                    let nv = ((self.validation_fraction * n_all as f64) as usize).clamp(1, n_all - 1);
                    (p[nv..].to_vec(), p[..nv].to_vec())
                } else {
                    ((0..n_all).collect(), vec![])
                };
                let x = x_all.select_rows(&tr);
                let y: Vec<f64> = tr.iter().map(|&i| y_all[i]).collect();
                let enc: Vec<usize> = if $classifier { tr.iter().map(|&i| enc_all[i]).collect() } else { vec![] };
                let n = x.nrows();
                let binner = Binner::fit(&x, self.max_bins);
                let binned = binner.transform(&x);
                let nbins: Vec<usize> = (0..x.ncols()).map(|f| binner.n_bins(f)).collect();
                let k = if $classifier { if classes.len() == 2 { 1 } else { classes.len() } } else { 1 };
                self.baseline = if $classifier {
                    if k == 1 { let p = (enc.iter().filter(|v| **v == 1).count() as f64 / n as f64).clamp(1e-6, 1.0 - 1e-6); vec![(p / (1.0 - p)).ln()] } else { (0..k).map(|c| (enc.iter().filter(|v| **v == c).count() as f64 / n as f64).max(1e-6).ln()).collect() }
                } else {
                    vec![y.iter().sum::<f64>() / n as f64]
                };
                self.classes = classes;
                self.binner = Some(binner);
                self.trees.clear();
                self.n_features = Some(x_all.ncols());
                let gp = GrowParams { max_leaf_nodes: self.max_leaf_nodes.max(2), max_depth: self.max_depth, min_samples_leaf: self.min_samples_leaf.max(1), l2: self.l2_regularization.max(0.0) + 1e-12, lr: self.learning_rate };
                let mut f = Matrix::from_fn(n, k, |_, c| self.baseline[c]);
                let all: Vec<usize> = (0..n).collect();
                let xv = x_all.select_rows(&va);
                let yv: Vec<f64> = va.iter().map(|&i| y_all[i]).collect();
                let (mut best, mut since) = (f64::INFINITY, 0usize);
                for _ in 0..self.max_iter {
                    let mut prob = f.clone();
                    if $classifier {
                        if k == 1 { prob.map_inplace(dsml_numerical::special::sigmoid) } else { softmax_rows(&mut prob) }
                    }
                    let mut iter_trees = Vec::with_capacity(k);
                    for c in 0..k {
                        let (g, h): (Vec<f64>, Vec<f64>) = (0..n)
                            .map(|i| {
                                if $classifier {
                                    let yi = if k == 1 { enc[i] as f64 } else { f64::from(enc[i] == c) };
                                    let p = prob.get(i, c);
                                    (p - yi, (p * (1.0 - p)).max(1e-16))
                                } else {
                                    (f.get(i, 0) - y[i], 1.0)
                                }
                            })
                            .unzip();
                        let t = grow_tree(&binned, &nbins, all.clone(), &g, &h, &gp);
                        let mut row_bins = vec![0u16; binned.len()];
                        for i in 0..n {
                            for (rb, col) in row_bins.iter_mut().zip(&binned) {
                                *rb = col[i];
                            }
                            f.set(i, c, f.get(i, c) + t.predict_binned(&row_bins));
                        }
                        iter_trees.push(t);
                    }
                    self.trees.push(iter_trees);
                    if !va.is_empty() {
                        let fv = self.raw(&xv);
                        let loss = if $classifier {
                            (0..yv.len()).map(|i| { let ci = self.classes.iter().position(|c| *c == yv[i]).unwrap_or(0); if k == 1 { let p = dsml_numerical::special::sigmoid(fv.get(i, 0)).clamp(1e-15, 1.0 - 1e-15); if ci == 1 { -p.ln() } else { -(1.0 - p).ln() } } else { dsml_numerical::special::logsumexp(fv.row(i)) - fv.get(i, ci) } }).sum::<f64>() / yv.len() as f64
                        } else {
                            (0..yv.len()).map(|i| (fv.get(i, 0) - yv[i]).powi(2)).sum::<f64>() / yv.len() as f64
                        };
                        if loss < best - 1e-7 {
                            best = loss;
                            since = 0;
                        } else {
                            since += 1;
                            if since >= self.n_iter_no_change {
                                let keep = self.trees.len() - since;
                                self.trees.truncate(keep.max(1));
                                break;
                            }
                        }
                    }
                }
                Ok(())
            }
            fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
                check_fitted_predict_allow_nan(x, self.n_features, $name)?;
                if $classifier {
                    return Ok(proba_to_labels(&self.predict_proba(x)?, &self.classes));
                }
                Ok(self.raw(x).col(0))
            }
            fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
                if !$classifier {
                    return Err(DsmlError::unsupported("regressors have no predict_proba"));
                }
                check_fitted_predict_allow_nan(x, self.n_features, $name)?;
                let mut f = self.raw(x);
                if f.ncols() == 1 {
                    return Ok(Matrix::from_fn(x.nrows(), 2, |r, c| { let p = dsml_numerical::special::sigmoid(f.get(r, 0)); if c == 1 { p } else { 1.0 - p } }));
                }
                softmax_rows(&mut f);
                Ok(f)
            }
            fn classes(&self) -> &[f64] {
                &self.classes
            }
            fn is_classifier(&self) -> bool {
                $classifier
            }
            fn n_features_in(&self) -> Option<usize> {
                self.n_features
            }
            estimator_common!(Estimator);
        }
    };
}

hgb!(
    HistGradientBoostingClassifier,
    "HistGradientBoostingClassifier",
    true
);
hgb!(
    HistGradientBoostingRegressor,
    "HistGradientBoostingRegressor",
    false
);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hist_gb_with_missing_values() {
        let mut rng = Rng::new(0);
        let mut x = Matrix::from_fn(2000, 5, |_, _| rng.normal());
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| {
                if r[0] + r[1] * r[1] - 1.0 > 0.0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        for i in (0..2000).step_by(10) {
            x.set(i, 2, f64::NAN);
        }
        let tr: Vec<usize> = (0..1500).collect();
        let te: Vec<usize> = (1500..2000).collect();
        let mut m = HistGradientBoostingClassifier::new(200, 0.1);
        m.fit(&x.select_rows(&tr), &y[..1500]).unwrap();
        let acc = m.score(&x.select_rows(&te), &y[1500..]).unwrap();
        assert!(acc > 0.9, "{acc}");
        let yr: Vec<f64> = x.rows_iter().map(|r| r[0] * 2.0 + r[1].sin()).collect();
        let mut r = HistGradientBoostingRegressor::new(500, 0.1);
        r.early_stopping = true;
        r.fit(&x.select_rows(&tr), &yr[..1500]).unwrap();
        assert!(r.score(&x.select_rows(&te), &yr[1500..]).unwrap() > 0.9);
        assert!(r.n_iter() < 500);
        let y3: Vec<f64> = x
            .rows_iter()
            .map(|r| {
                if r[0] < -0.5 {
                    0.0
                } else if r[0] < 0.5 {
                    1.0
                } else {
                    2.0
                }
            })
            .collect();
        let mut c3 = HistGradientBoostingClassifier::new(50, 0.2);
        c3.fit(&x, &y3).unwrap();
        assert!(c3.score(&x, &y3).unwrap() > 0.97);
        // missing-only feature still predicts
        let xm = Matrix::from_fn(3, 5, |_, _| f64::NAN);
        assert_eq!(c3.predict(&xm).unwrap().len(), 3);
    }
}
