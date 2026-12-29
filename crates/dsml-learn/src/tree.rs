//! CART decision trees for classification (gini / entropy / log_loss) and regression
//! (squared_error / absolute_error / friedman_mse), with best or random ("extra")
//! splitters, sample weights, max_features, depth / leaf constraints, minimal
//! cost-complexity pruning (`ccp_alpha`) and impurity-based feature importances.

use crate::binning::{BinnedMatrix, MISSING};
use crate::common::*;
use dsml_core::parallel::par_map;
use dsml_core::simd;
use dsml_core::{DsmlError, Estimator, Matrix, Result, Rng};

/// In histogram mode, nodes with fewer rows than this use the exact sorted search: scanning
/// up to 255 bins per feature costs more than sorting a few hundred values, and the exact
/// search is also more precise where it is cheap.
const HIST_MIN_NODE: usize = 256;

/// Per-feature histograms of one node: `(nbins + 1) * stats` values per feature (the last
/// slot holds missing values); features that were not evaluated are empty.
type NodeHist = Vec<Vec<f64>>;

/// What histogram split finding needs besides the binned data.
struct HistCtx<'a> {
    b: &'a BinnedMatrix,
    /// statistics per bin: class weights + count, or (w, w·y, w·y², count)
    stats: usize,
    k: usize,
    wy: Vec<f64>,
    wy2: Vec<f64>,
    threads: usize,
}

impl<'a> HistCtx<'a> {
    fn new(b: &'a BinnedMatrix, target: &Target, w: &[f64], threads: usize) -> Self {
        match target {
            Target::Class { k, .. } => HistCtx {
                b,
                stats: k + 1,
                k: *k,
                wy: vec![],
                wy2: vec![],
                threads,
            },
            Target::Reg { y } => HistCtx {
                b,
                stats: 4,
                k: 0,
                wy: w.iter().zip(*y).map(|(w, y)| w * y).collect(),
                wy2: w.iter().zip(*y).map(|(w, y)| w * y * y).collect(),
                threads,
            },
        }
    }

    fn feature_hist(&self, target: &Target, w: &[f64], idx: &[usize], f: usize) -> Vec<f64> {
        let col = &self.b.cols[f];
        let nb = self.b.nbins[f];
        let s = self.stats;
        let mut h = vec![0.0; (nb + 1) * s];
        let slot = |c: u8| if c == MISSING { nb * s } else { c as usize * s };
        match target {
            Target::Class { y, .. } => {
                let k = self.k;
                for &i in idx {
                    let o = slot(col[i]);
                    h[o + y[i]] += w[i];
                    h[o + k] += 1.0;
                }
            }
            Target::Reg { .. } => {
                for &i in idx {
                    let o = slot(col[i]);
                    h[o] += w[i];
                    h[o + 1] += self.wy[i];
                    h[o + 2] += self.wy2[i];
                    h[o + 3] += 1.0;
                }
            }
        }
        h
    }

    fn node_hist(&self, target: &Target, w: &[f64], idx: &[usize], feats: &[usize]) -> NodeHist {
        let threads = if idx.len() * feats.len() >= 1 << 17 {
            self.threads
        } else {
            1
        };
        let per = par_map(feats, threads, |&f| self.feature_hist(target, w, idx, f));
        let mut h: NodeHist = vec![Vec::new(); self.b.ncols()];
        for (&f, v) in feats.iter().zip(per) {
            h[f] = v;
        }
        h
    }

    /// Best `(feature, bin, impurity decrease)`; rows with bin `<= bin` (and missing) go left.
    fn best_split(
        &self,
        h: &NodeHist,
        feats: &[usize],
        node_imp: f64,
        p: &TreeParams,
    ) -> Option<(usize, usize, f64)> {
        let s = self.stats;
        let f0 = *feats.first()?;
        let mut tot = vec![0.0; s];
        for bin in h[f0].chunks(s) {
            tot.iter_mut().zip(bin).for_each(|(t, v)| *t += v);
        }
        let n_node = tot[s - 1];
        let total_w = if self.k > 0 {
            tot[..self.k].iter().sum::<f64>()
        } else {
            tot[0]
        };
        let min_leaf = p.min_samples_leaf.max(1) as f64;
        let friedman = p.criterion == "friedman_mse";
        let mut best: Option<(usize, usize, f64)> = None;
        let mut left = vec![0.0; s];
        let mut right = vec![0.0; self.k];
        for &f in feats {
            let hf = &h[f];
            let nb = self.b.nbins[f];
            left.copy_from_slice(&hf[nb * s..(nb + 1) * s]); // missing values go left
            for bin in 0..nb.saturating_sub(1) {
                let o = bin * s;
                if hf[o + s - 1] == 0.0 {
                    continue; // empty bin: same partition as the previous threshold
                }
                left.iter_mut()
                    .zip(&hf[o..o + s])
                    .for_each(|(l, v)| *l += v);
                let nl = left[s - 1];
                if nl < min_leaf {
                    continue;
                }
                if n_node - nl < min_leaf {
                    break;
                }
                let gain = if self.k > 0 {
                    let wl: f64 = left[..self.k].iter().sum();
                    let wr = total_w - wl;
                    right
                        .iter_mut()
                        .zip(&tot)
                        .zip(&left)
                        .for_each(|((r, t), l)| *r = t - l);
                    node_imp
                        - (wl * class_impurity(&left[..self.k], wl, &p.criterion)
                            + wr * class_impurity(&right, wr, &p.criterion))
                            / total_w
                } else {
                    let (wl, sl, sl2) = (left[0], left[1], left[2]);
                    let (wr, sr, sr2) = (total_w - wl, tot[1] - sl, tot[2] - sl2);
                    if wl <= 0.0 || wr <= 0.0 {
                        continue;
                    }
                    if friedman {
                        let diff = sl / wl - sr / wr;
                        wl * wr * diff * diff / (total_w * total_w)
                    } else {
                        let imp_l = sl2 / wl - (sl / wl).powi(2);
                        let imp_r = sr2 / wr - (sr / wr).powi(2);
                        node_imp - (wl * imp_l + wr * imp_r) / total_w
                    }
                };
                if best.map(|b| gain > b.2 + 1e-12).unwrap_or(true) {
                    best = Some((f, bin, gain));
                }
            }
        }
        best
    }
}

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

    /// Grow a tree. With `binned` (the same rows as `x`, binned once), nodes of at least
    /// [`HIST_MIN_NODE`] rows find splits from histograms instead of sorting; `threads`
    /// parallelises histogram construction inside large nodes (use 1 when trees are already
    /// built in parallel).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_with(
        x: &Matrix,
        binned: Option<&BinnedMatrix>,
        threads: usize,
        target: &Target,
        w: &[f64],
        idx: Vec<usize>,
        p: &TreeParams,
        rng: &mut Rng,
    ) -> Result<Tree> {
        if p.splitter == "random" && p.criterion != "absolute_error" {
            return Ok(Self::grow_random(x, &x.transpose(), target, w, idx, p, rng));
        }
        let d = x.ncols();
        let ctx = binned.map(|b| HistCtx::new(b, target, w, threads.max(1)));
        let all_feats: Vec<usize> = (0..d).collect();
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
        let mut stack: Vec<(usize, Vec<usize>, usize, Option<NodeHist>)> =
            vec![(0usize, idx, 0usize, None)];
        let mut leaves = 1usize;
        while let Some((nid, samples, depth, cached)) = stack.pop() {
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
            // histogram mode keeps per-node histograms only when every feature is tried
            // (then a child's histogram is the parent's minus its sibling's)
            let full = feats.len() == d;
            let (best, node_hist) = match &ctx {
                Some(c) if samples.len() >= HIST_MIN_NODE && p.splitter != "random" => {
                    let h = match cached {
                        Some(h) if full => h,
                        _ => c.node_hist(target, w, &samples, &feats),
                    };
                    let b = c
                        .best_split(&h, &feats, node_imp, p)
                        .map(|(f, bin, g)| (f, c.b.threshold(f, bin), g, Some(bin)));
                    (b, full.then_some(h))
                }
                _ => (
                    find_split(x, target, w, &samples, &feats, p, rng)
                        .map(|(f, t, g)| (f, t, g, None)),
                    None,
                ),
            };
            let Some((f, thr, gain, bin)) = best else {
                continue;
            };
            let wn = t.nodes[nid].weighted_n;
            let weighted_decrease = wn / total_w * gain;
            if weighted_decrease < p.min_impurity_decrease || gain < -1e-12 {
                continue;
            }
            let (l, r): (Vec<usize>, Vec<usize>) = match (bin, &ctx) {
                (Some(bin), Some(c)) => {
                    let col = &c.b.cols[f];
                    samples
                        .iter()
                        .partition(|&&i| col[i] == MISSING || col[i] as usize <= bin)
                }
                _ => samples
                    .iter()
                    .partition(|&&i| x.get(i, f).is_nan() || x.get(i, f) <= thr),
            };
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
            // children's histograms by subtraction: build the smaller one, derive the larger
            let (mut lh, mut rh) = (None, None);
            if let (Some(c), Some(parent)) = (&ctx, node_hist) {
                let need = |s: &Vec<usize>| {
                    s.len() >= HIST_MIN_NODE && p.max_depth.map(|m| depth + 1 < m).unwrap_or(true)
                };
                if need(&l) || need(&r) {
                    let small_left = l.len() <= r.len();
                    let small =
                        c.node_hist(target, w, if small_left { &l } else { &r }, &all_feats);
                    let large: NodeHist = parent
                        .iter()
                        .zip(&small)
                        .map(|(pv, sv)| pv.iter().zip(sv).map(|(a, b)| a - b).collect())
                        .collect();
                    let (hl, hr) = if small_left {
                        (small, large)
                    } else {
                        (large, small)
                    };
                    lh = need(&l).then_some(hl);
                    rh = need(&r).then_some(hr);
                }
            }
            stack.push((li + 1, r, depth + 1, rh));
            stack.push((li, l, depth + 1, lh));
        }
        Ok(t.finish(p, total_w))
    }

    /// Prune and normalise the importances.
    fn finish(mut self, p: &TreeParams, total_w: f64) -> Tree {
        if p.ccp_alpha > 0.0 {
            self.prune(p.ccp_alpha, total_w);
        }
        let s: f64 = self.importances.iter().sum();
        if s > 0.0 {
            self.importances.iter_mut().for_each(|v| *v /= s);
        }
        self
    }

    /// Grow a tree with random thresholds. The rows of a node, with their weights and targets,
    /// stay next to each other in memory, and the values of a feature are collected once per
    /// node, so both passes over a candidate split run without indirection or branches. The random
    /// numbers are drawn in the same order as in [`find_split`]. `columns` is `x` transposed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn grow_random(
        x: &Matrix,
        columns: &Matrix,
        target: &Target,
        w: &[f64],
        idx: Vec<usize>,
        p: &TreeParams,
        rng: &mut Rng,
    ) -> Tree {
        /// Nodes with fewer than one in this many of all rows read their values row by row:
        /// their rows are far apart, and a row has all its features in one place.
        const SPARSE: usize = 16;
        let d = x.ncols();
        let mtry = p.n_features_to_try(d);
        let min_leaf = p.min_samples_leaf.max(1);
        let n_classes = match target {
            Target::Class { k, .. } => *k,
            Target::Reg { .. } => 0,
        };
        let mut w: Vec<f64> = idx.iter().map(|&i| w[i]).collect();
        let mut y: Vec<f64> = match target {
            Target::Class { y, .. } => idx.iter().map(|&i| y[i] as f64).collect(),
            Target::Reg { y } => idx.iter().map(|&i| y[i]).collect(),
        };
        let mut idx: Vec<u32> = idx.into_iter().map(|i| i as u32).collect();
        let n = idx.len();
        let leaf = |w: &[f64], y: &[f64]| {
            let sw: f64 = w.iter().sum();
            let (value, impurity) = if n_classes > 0 {
                let mut c = vec![0.0; n_classes];
                for (w, y) in w.iter().zip(y) {
                    c[*y as usize] += w;
                }
                let impurity = class_impurity(&c, sw, &p.criterion);
                if sw > 0.0 {
                    c.iter_mut().for_each(|v| *v /= sw);
                }
                (c, impurity)
            } else {
                let rows = || w.iter().zip(y);
                let m = rows().map(|(w, y)| w * y).sum::<f64>() / sw.max(1e-300);
                let ss = rows().map(|(w, y)| w * (y - m).powi(2)).sum::<f64>();
                (vec![m], ss / sw.max(1e-300))
            };
            Node {
                feature: usize::MAX,
                threshold: 0.0,
                left: 0,
                right: 0,
                impurity,
                value,
                weighted_n: sw,
            }
        };
        let root = leaf(&w, &y);
        let total_w = root.weighted_n;
        let mut t = Tree {
            nodes: vec![root],
            n_features: d,
            importances: vec![0.0; d],
        };
        // per row of the node: w·y and w·y² (of the shifted target), or w·y for two classes
        let (mut wy, mut wy2) = (vec![0.0; n], vec![0.0; n]);
        let mut values: Vec<f64> = Vec::new();
        let (mut w_buf, mut y_buf) = (Vec::new(), Vec::new());
        let mut idx_buf: Vec<u32> = Vec::new();
        let mut side_buf: Vec<bool> = Vec::new();
        let mut stack = vec![(0usize, 0usize, n, 0usize)];
        let mut leaves = 1usize;
        while let Some((nid, start, end, depth)) = stack.pop() {
            let m = end - start;
            let parent = t.nodes[nid].impurity;
            let can_split = m >= p.min_samples_split
                && m >= 2 * p.min_samples_leaf
                && p.max_depth.map_or(true, |max| depth < max)
                && parent > 1e-12
                && p.max_leaf_nodes.map_or(true, |max| leaves < max);
            if !can_split {
                continue;
            }
            let feats: Vec<usize> = if mtry < d {
                rng.sample_without_replacement(d, mtry)
            } else {
                (0..d).collect()
            };
            let (rows, nw, ny) = (&idx[start..end], &w[start..end], &y[start..end]);
            let (wy, wy2) = (&mut wy[..m], &mut wy2[..m]);
            let node_w = t.nodes[nid].weighted_n;
            let shift = if n_classes > 0 {
                0.0
            } else {
                t.nodes[nid].value[0]
            };
            simd::vectorize(|| {
                for ((o, w), y) in wy.iter_mut().zip(nw).zip(ny) {
                    *o = w * (y - shift);
                }
                for ((o, a), y) in wy2.iter_mut().zip(&*wy).zip(ny) {
                    *o = a * (y - shift);
                }
            });
            let stats = |w: f64, classes: Vec<f64>, sy: f64, sy2: f64, n: usize| SideStats {
                n,
                w,
                classes,
                sy,
                sy2,
            };
            let everything = |_: f64| 1.0;
            let side = |v: &[f64], keep: &dyn Fn(f64) -> f64, thr: Option<f64>| {
                if n_classes > 2 {
                    let mut c = vec![0.0; n_classes];
                    let mut count = 0;
                    for (i, (w, y)) in nw.iter().zip(ny).enumerate() {
                        let k = v.get(i).map_or(1.0, |v| keep(*v));
                        c[*y as usize] += w * k;
                        count += (k > 0.0) as usize;
                    }
                    return stats(c.iter().sum(), c, 0.0, 0.0, count);
                }
                let thr = thr.unwrap_or(f64::INFINITY);
                let sums = simd::vectorize(|| {
                    // four independent sums for each of: rows, w, w·y, w·y²
                    let mut s = [[0.0f64; 4]; 4];
                    let mut add = |l: usize, v: f64, w: f64, a: f64, b: f64| {
                        // NaN goes left
                        let k = if v > thr { 0.0 } else { 1.0 };
                        s[0][l] += k;
                        s[1][l] += k * w;
                        s[2][l] += k * a;
                        s[3][l] += k * b;
                    };
                    let whole = m / 4 * 4;
                    let four = |s: &[f64], i: usize| [s[i], s[i + 1], s[i + 2], s[i + 3]];
                    let v = if v.is_empty() { &*wy } else { v };
                    let (v, w, a, b) = (&v[..m], &nw[..m], &wy[..m], &wy2[..m]);
                    for i in (0..whole).step_by(4) {
                        let (v, w, a, b) = (four(v, i), four(w, i), four(a, i), four(b, i));
                        for l in 0..4 {
                            add(l, v[l], w[l], a[l], b[l]);
                        }
                    }
                    for i in whole..m {
                        add(i - whole, v[i], w[i], a[i], b[i]);
                    }
                    s.map(|l| l.iter().sum::<f64>())
                });
                let [count, w, sy, sy2] = sums;
                let classes = match n_classes {
                    0 => vec![],
                    1 => vec![w],
                    _ => vec![w - sy, sy],
                };
                stats(w, classes, sy, sy2, count as usize)
            };
            let total = side(&[], &everything, None);
            let together = m * SPARSE < x.nrows();
            if together {
                values.resize(m * feats.len(), 0.0);
                for (r, &i) in rows.iter().enumerate() {
                    let row = x.row(i as usize);
                    for (c, &f) in feats.iter().enumerate() {
                        values[c * m + r] = row[f];
                    }
                }
            } else {
                values.resize(m, 0.0);
            }
            let mut best: Option<(usize, f64, f64)> = None;
            for (c, &f) in feats.iter().enumerate() {
                if !together {
                    // the rows of a node are in increasing order
                    let column = columns.row(f);
                    for (o, &i) in values.iter_mut().zip(rows) {
                        *o = column[i as usize];
                    }
                }
                let v = if together {
                    &values[c * m..(c + 1) * m]
                } else {
                    &values[..m]
                };
                let (lo, hi) = simd::vectorize(|| {
                    let (mut lo, mut hi) = ([f64::INFINITY; 8], [f64::NEG_INFINITY; 8]);
                    for c in v.chunks(8) {
                        for ((lo, hi), v) in lo.iter_mut().zip(&mut hi).zip(c) {
                            *lo = if *v < *lo { *v } else { *lo };
                            *hi = if *v > *hi { *v } else { *hi };
                        }
                    }
                    (
                        lo.iter().fold(f64::INFINITY, |a, b| a.min(*b)),
                        hi.iter().fold(f64::NEG_INFINITY, |a, b| a.max(*b)),
                    )
                });
                if !(hi > lo) {
                    continue;
                }
                let thr = rng.uniform(lo, hi);
                let left = side(v, &|v| if v > thr { 0.0 } else { 1.0 }, Some(thr));
                if left.n < min_leaf || m - left.n < min_leaf {
                    continue;
                }
                let right = total.minus(&left);
                let gain = parent
                    - (left.weighted_impurity(&p.criterion)
                        + right.weighted_impurity(&p.criterion))
                        / node_w;
                if best.map_or(true, |b| gain > b.2) {
                    best = Some((f, thr, gain));
                }
            }
            let Some((f, thr, gain)) = best else {
                continue;
            };
            let decrease = node_w / total_w * gain;
            if decrease < p.min_impurity_decrease || gain < -1e-12 {
                continue;
            }
            // stable partition of the rows, their weights and targets
            let column = columns.row(f);
            let known = feats.iter().position(|&g| g == f).filter(|_| together);
            let known = known.map(|c| &values[c * m..(c + 1) * m]);
            let goes_left = |r: usize| {
                let v = known.map_or_else(|| column[idx[r] as usize], |v| v[r - start]);
                v.is_nan() || v <= thr
            };
            idx_buf.clear();
            w_buf.clear();
            y_buf.clear();
            let mut at = start;
            side_buf.clear();
            side_buf.extend((start..end).map(goes_left));
            for r in start..end {
                if side_buf[r - start] {
                    (idx[at], w[at], y[at]) = (idx[r], w[r], y[r]);
                    at += 1;
                } else {
                    idx_buf.push(idx[r]);
                    w_buf.push(w[r]);
                    y_buf.push(y[r]);
                }
            }
            idx[at..end].copy_from_slice(&idx_buf);
            w[at..end].copy_from_slice(&w_buf);
            y[at..end].copy_from_slice(&y_buf);
            t.importances[f] += decrease;
            let li = t.nodes.len();
            t.nodes.push(leaf(&w[start..at], &y[start..at]));
            t.nodes.push(leaf(&w[at..end], &y[at..end]));
            let node = &mut t.nodes[nid];
            (node.feature, node.threshold) = (f, thr);
            (node.left, node.right) = (li, li + 1);
            leaves += 1;
            stack.push((li + 1, at, end, depth + 1));
            stack.push((li, start, at, depth + 1));
        }
        t.finish(p, total_w)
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

/// Sufficient statistics of one side of a split: row count, total weight, and either
/// weighted class counts or the weighted sums of `y` and `y²`.
struct SideStats {
    n: usize,
    w: f64,
    classes: Vec<f64>,
    sy: f64,
    sy2: f64,
}

impl SideStats {
    fn minus(&self, o: &SideStats) -> SideStats {
        SideStats {
            n: self.n - o.n,
            w: self.w - o.w,
            classes: self
                .classes
                .iter()
                .zip(&o.classes)
                .map(|(a, b)| (a - b).max(0.0))
                .collect(),
            sy: self.sy - o.sy,
            sy2: self.sy2 - o.sy2,
        }
    }
    /// Side weight × impurity (class impurity, or weighted variance for regression).
    fn weighted_impurity(&self, criterion: &str) -> f64 {
        if self.w <= 0.0 {
            return 0.0;
        }
        if self.classes.is_empty() {
            (self.sy2 - self.sy * self.sy / self.w).max(0.0)
        } else {
            self.w * class_impurity(&self.classes, self.w, criterion)
        }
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
    let mut order: Vec<usize> = if random { Vec::new() } else { idx.to_vec() };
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
            /// `"auto"` (histograms from 10,000 rows), `"hist"` or `"exact"`.
            #[state(default)]
            pub tree_method: String,
            /// Bins per feature in histogram mode (2–255; 0 means 255).
            #[state(default)]
            pub max_bins: usize,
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
                    tree_method: "auto".into(),
                    max_bins: crate::binning::MAX_BINS,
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
                let params = self.params();
                let max_bins = crate::binning::resolve_max_bins(self.max_bins)?;
                let hist = crate::binning::resolve_tree_method(&self.tree_method, idx.len(), params.splitter != "random" && params.criterion != "absolute_error")?;
                let threads = dsml_core::parallel::default_threads();
                if $classifier {
                    let (classes, enc) = prepare_classification_allow_nan(x, y)?;
                    let binned = hist.then(|| BinnedMatrix::new(x, max_bins));
                    self.tree_ = Tree::build_with(x, binned.as_ref(), threads, &Target::Class { y: &enc, k: classes.len() }, w, idx, &params, &mut rng)?;
                    self.classes = classes;
                } else {
                    check_xy_allow_nan(x, y)?;
                    let binned = hist.then(|| BinnedMatrix::new(x, max_bins));
                    self.tree_ = Tree::build_with(x, binned.as_ref(), threads, &Target::Reg { y }, w, idx, &params, &mut rng)?;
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
        hyper_params!($ty, $name; criterion: string, splitter: string, max_depth: opt_usize, min_samples_split: usize, min_samples_leaf: usize, max_features: string, min_impurity_decrease: f64, max_leaf_nodes: opt_usize, ccp_alpha: f64, random_state: opt_u64, tree_method: string, max_bins: usize);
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

    /// `shift` is subtracted from `y` first (pass the node mean) so the variance
    /// `Σw(y−c)² − (Σw(y−c))²/Σw` does not lose precision to cancellation.
    fn side_stats(
        t: &Target,
        w: &[f64],
        rows: impl Iterator<Item = usize>,
        shift: f64,
    ) -> SideStats {
        let mut s = SideStats {
            n: 0,
            w: 0.0,
            classes: match t {
                Target::Class { k, .. } => vec![0.0; *k],
                Target::Reg { .. } => vec![],
            },
            sy: 0.0,
            sy2: 0.0,
        };
        for i in rows {
            s.n += 1;
            s.w += w[i];
            match t {
                Target::Class { y, .. } => s.classes[y[i]] += w[i],
                Target::Reg { y } => {
                    let v = y[i] - shift;
                    s.sy += w[i] * v;
                    s.sy2 += w[i] * v * v;
                }
            }
        }
        s
    }

    /// [`Tree::grow_random`] written plainly: (feature, threshold, rows) of every node, in
    /// depth-first order; leaves have feature `usize::MAX`.
    fn plain_random_tree(
        x: &Matrix,
        t: &Target,
        w: &[f64],
        p: &TreeParams,
        rng: &mut Rng,
    ) -> Vec<(usize, f64, Vec<usize>)> {
        let d = x.ncols();
        let mtry = p.n_features_to_try(d);
        let mut out = Vec::new();
        let mut stack = vec![((0..x.nrows()).collect::<Vec<usize>>(), 0)];
        while let Some((rows, depth)) = stack.pop() {
            out.push((usize::MAX, 0.0, rows.clone()));
            let parent = impurity(t, w, &rows, &p.criterion);
            if rows.len() < p.min_samples_split
                || rows.len() < 2 * p.min_samples_leaf
                || p.max_depth.is_some_and(|m| depth >= m)
                || parent <= 1e-12
            {
                continue;
            }
            let feats: Vec<usize> = if mtry < d {
                rng.sample_without_replacement(d, mtry)
            } else {
                (0..d).collect()
            };
            let node_w: f64 = rows.iter().map(|&i| w[i]).sum();
            let shift = match t {
                Target::Reg { y } => rows.iter().map(|&i| w[i] * y[i]).sum::<f64>() / node_w,
                _ => 0.0,
            };
            let tot = side_stats(t, w, rows.iter().copied(), shift);
            let mut best: Option<(usize, f64, f64)> = None;
            for f in feats {
                let vals = rows.iter().map(|&i| x.get(i, f)).filter(|v| !v.is_nan());
                let lo = vals.clone().fold(f64::INFINITY, f64::min);
                let hi = vals.fold(f64::NEG_INFINITY, f64::max);
                if !(hi > lo) {
                    continue;
                }
                let thr = rng.uniform(lo, hi);
                let goes_left = |i: &usize| x.get(*i, f).is_nan() || x.get(*i, f) <= thr;
                let left = side_stats(t, w, rows.iter().copied().filter(goes_left), shift);
                let right = tot.minus(&left);
                if left.n.min(right.n) < p.min_samples_leaf {
                    continue;
                }
                let c = &p.criterion;
                let gain =
                    parent - (left.weighted_impurity(c) + right.weighted_impurity(c)) / node_w;
                if best.map_or(true, |b| gain > b.2) {
                    best = Some((f, thr, gain));
                }
            }
            if let Some((f, thr, gain)) = best {
                if gain < -1e-12 {
                    continue;
                }
                let last = out.last_mut().unwrap();
                (last.0, last.1) = (f, thr);
                let (l, r): (Vec<usize>, Vec<usize>) = rows
                    .into_iter()
                    .partition(|&i| x.get(i, f).is_nan() || x.get(i, f) <= thr);
                stack.push((r, depth + 1));
                stack.push((l, depth + 1));
            }
        }
        out
    }

    #[test]
    fn fast_random_trees_match_plain_growth() {
        let mut rng = Rng::new(11);
        let (n, d) = (6000, 6);
        let mut x = Matrix::from_fn(n, d, |_, _| rng.normal());
        for i in 0..n / 20 {
            x.set(i * 19, i % d, f64::NAN);
        }
        let signal = |i: usize| {
            let v = |j: usize| {
                if x.get(i, j).is_nan() {
                    0.0
                } else {
                    x.get(i, j)
                }
            };
            v(0) + 0.5 * v(1) * v(2)
        };
        let yr: Vec<f64> = (0..n).map(|i| 50.0 + signal(i)).collect();
        let y2: Vec<usize> = (0..n).map(|i| (signal(i) > 0.1) as usize).collect();
        let y3: Vec<usize> = (0..n)
            .map(|i| (signal(i) > -0.4) as usize + (signal(i) > 0.5) as usize)
            .collect();
        let w: Vec<f64> = (0..n).map(|_| rng.uniform(0.5, 2.0)).collect();
        for (target, criterion) in [
            (Target::Reg { y: &yr }, "squared_error"),
            (Target::Class { y: &y2, k: 2 }, "gini"),
            (Target::Class { y: &y2, k: 2 }, "entropy"),
            (Target::Class { y: &y3, k: 3 }, "gini"),
        ] {
            for (max_features, min_samples_leaf) in [("all", 1), ("sqrt", 3)] {
                let p = TreeParams {
                    criterion: criterion.into(),
                    splitter: "random".into(),
                    max_features: max_features.into(),
                    min_samples_leaf,
                    max_depth: Some(9),
                    // in tiny nodes several features can split perfectly, and rounding
                    // decides between them
                    min_samples_split: 40,
                    ..TreeParams::classification()
                };
                let want = plain_random_tree(&x, &target, &w, &p, &mut Rng::new(5));
                let idx = (0..n).collect();
                let t = Tree::build_with(&x, None, 1, &target, &w, idx, &p, &mut Rng::new(5));
                let t = t.unwrap();
                assert_eq!(t.nodes.len(), want.len(), "{criterion}");
                let mut stack = vec![0];
                for (f, thr, rows) in &want {
                    let node = &t.nodes[stack.pop().unwrap()];
                    assert_eq!(node.feature, *f, "{criterion}");
                    assert!((node.threshold - thr).abs() < 1e-12);
                    let imp = impurity(&target, &w, rows, criterion);
                    assert!((node.impurity - imp).abs() < 1e-9);
                    for (a, b) in node.value.iter().zip(node_value(&target, &w, rows)) {
                        assert!((a - b).abs() < 1e-9);
                    }
                    if !node.is_leaf() {
                        stack.extend([node.right, node.left]);
                    }
                }
            }
        }
    }

    #[test]
    fn side_stats_gain_matches_impurity() {
        let mut rng = Rng::new(4);
        let n = 500;
        let yr: Vec<f64> = (0..n).map(|_| 1000.0 + rng.normal()).collect();
        let yc: Vec<usize> = (0..n).map(|i| (i * 7 + i / 3) % 3).collect();
        let w: Vec<f64> = (0..n).map(|_| rng.uniform(0.5, 2.0)).collect();
        let idx: Vec<usize> = (0..n).collect();
        let (l, r): (Vec<usize>, Vec<usize>) = idx.iter().partition(|&&i| (i * 31) % 5 < 2);
        let total_w: f64 = w.iter().sum();
        for (t, crit) in [
            (Target::Reg { y: &yr }, "squared_error"),
            (Target::Class { y: &yc, k: 3 }, "gini"),
            (Target::Class { y: &yc, k: 3 }, "entropy"),
        ] {
            let wsum = |v: &[usize]| v.iter().map(|&i| w[i]).sum::<f64>();
            let want =
                wsum(&l) * impurity(&t, &w, &l, crit) + wsum(&r) * impurity(&t, &w, &r, crit);
            let shift = match t {
                Target::Reg { y } => idx.iter().map(|&i| w[i] * y[i]).sum::<f64>() / total_w,
                _ => 0.0,
            };
            let tot = side_stats(&t, &w, idx.iter().copied(), shift);
            let left = side_stats(&t, &w, l.iter().copied(), shift);
            let got = left.weighted_impurity(crit) + tot.minus(&left).weighted_impurity(crit);
            assert!(
                (got - want).abs() < 1e-9 * want.abs().max(1.0),
                "{crit}: {got} vs {want}"
            );
            assert_eq!((left.n, tot.minus(&left).n), (l.len(), r.len()));
        }
    }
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
    fn hist_matches_exact_quality() {
        let mut rng = Rng::new(7);
        let mut x = Matrix::from_fn(4000, 5, |_, _| rng.normal());
        for i in (0..4000).step_by(37) {
            x.set(i, 1, f64::NAN);
        }
        let yc: Vec<f64> = x
            .rows_iter()
            .map(|r| if r[0] + 0.5 * r[2] > 0.0 { 1.0 } else { 0.0 })
            .collect();
        let yr: Vec<f64> = x.rows_iter().map(|r| r[0].sin() * 3.0 + r[2]).collect();
        for crit in ["gini", "entropy"] {
            let mut h = DecisionTreeClassifier::new().with_max_depth(8);
            h.criterion = crit.into();
            h.tree_method = "hist".into();
            h.fit(&x, &yc).unwrap();
            let mut e = DecisionTreeClassifier::new().with_max_depth(8);
            e.criterion = crit.into();
            e.tree_method = "exact".into();
            e.fit(&x, &yc).unwrap();
            let (sh, se) = (h.score(&x, &yc).unwrap(), e.score(&x, &yc).unwrap());
            assert!(sh > se - 0.02, "{crit}: hist {sh} exact {se}");
        }
        let mut h = DecisionTreeRegressor::new().with_max_depth(10);
        h.tree_method = "hist".into();
        h.max_bins = 63;
        h.fit(&x, &yr).unwrap();
        assert!(h.score(&x, &yr).unwrap() > 0.9);
        // round-trip and NaN rows predict without panicking
        let p = h.predict(&x).unwrap();
        assert!(p.iter().all(|v| v.is_finite()));
        let mut bad = DecisionTreeRegressor::new();
        bad.tree_method = "gpu".into();
        assert!(bad.fit(&x, &yr).is_err());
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
