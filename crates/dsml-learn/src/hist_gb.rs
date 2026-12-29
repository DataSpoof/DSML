//! Histogram-based gradient boosting (LightGBM / sklearn `HistGradientBoosting*`
//! style): quantile binning (≤ 255 bins), leaf-wise best-first growth with
//! `max_leaf_nodes`, second-order (gradient + hessian) gains with L2
//! regularisation, histogram subtraction, native missing-value handling (learned
//! direction per split), parallel histogram construction and early stopping.
//!
//! Performance notes: histograms are accumulated row-wise from a row-major copy of
//! the bins, with software prefetch for sparse leaves. With a hessian, each task's
//! partial histogram (at most 16,384 rows) is summed in `f32` with one vector add
//! per update and merged in `f64`. This is the same precision trade-off as
//! scikit-learn's and LightGBM's `f32` gradients. Squared error keeps exact `f64`
//! sums. Rows are partitioned between two index buffers (count, then scatter), and
//! the persistent worker pool spins briefly between rounds instead of sleeping.
//! Results are deterministic and do not depend on the thread count.

use crate::common::*;
use dsml_core::parallel::{default_threads, par_range, scoped_pool, Pool};
use dsml_core::simd;
use dsml_core::{CsrMatrix, DsmlError, Estimator, Matrix, Result, Rng};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

pub use crate::binning::Binner;
use crate::binning::{EDGE_SAMPLE, MISSING};
use dsml_core::validation::{check_classification_targets, encode_labels};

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
    /// Categorical split: bitset (4 words) of the category bins sent left. Empty for
    /// numeric splits (`bin <= bin_threshold` goes left) and leaves.
    #[state(default)]
    pub cat_left: Vec<u64>,
}

impl HNode {
    /// Whether a bin (possibly [`MISSING`]) goes left at this split node.
    #[inline]
    fn bin_left(&self, b: u8) -> bool {
        if b == MISSING {
            self.missing_left
        } else if self.cat_left.is_empty() {
            b as u16 <= self.bin_threshold
        } else {
            bit(&self.cat_left, b)
        }
    }
}

#[inline]
fn bit(words: &[u64], b: u8) -> bool {
    (words[b as usize >> 6] >> (b & 63)) & 1 == 1
}

/// A fitted histogram tree.
#[derive(Clone, Debug, PartialEq, Default, dsml_derive::State)]
pub struct HTree {
    pub nodes: Vec<HNode>,
}
impl HTree {
    /// Prediction for one row of raw values, without a [`FlatForest`] (and with its decisions).
    fn predict_raw(&self, binner: &Binner, row: &[f64]) -> f64 {
        let mut n = &self.nodes[0];
        while !n.leaf {
            let (v, edges) = (row[n.feature], &binner.edges[n.feature]);
            let left = if !n.cat_left.is_empty() {
                if v >= 0.0 && v.fract() == 0.0 && v < (edges.len() + 1) as f64 {
                    bit(&n.cat_left, v as u8)
                } else {
                    n.missing_left
                }
            } else if v.is_nan() {
                n.missing_left
            } else {
                edges
                    .get(n.bin_threshold as usize)
                    .map_or(true, |edge| v <= *edge)
            };
            n = &self.nodes[if left { n.left } else { n.right }];
        }
        n.value
    }
    #[cfg(test)]
    fn predict_binned(&self, bins: &[u8]) -> f64 {
        let mut i = 0;
        loop {
            let n = &self.nodes[i];
            if n.leaf {
                return n.value;
            }
            i = if n.bin_left(bins[n.feature]) {
                n.left
            } else {
                n.right
            };
        }
    }
    /// Predict row `i` of column-major binned data.
    #[inline]
    fn predict_cols(&self, cols: &[Vec<u8>], i: usize) -> f64 {
        let mut j = 0;
        loop {
            let n = &self.nodes[j];
            if n.leaf {
                return n.value;
            }
            j = if n.bin_left(cols[n.feature][i]) {
                n.left
            } else {
                n.right
            };
        }
    }
}

/// Below this many rows, flattening the trees costs more than it saves.
const FLATTEN_MIN_ROWS: usize = 16;

/// All trees of a model flattened into one node array with raw-value thresholds, for
/// prediction without binning. A node with bin threshold `t` sends a value left iff
/// its bin is `<= t`, i.e. iff `v <= edges[t]` (always, for the last bin); NaN
/// follows the learned missing direction — exactly the binned decision.
struct FlatForest {
    nodes: Vec<FlatNode>,
    /// Categorical splits: (left bitset, number of categories), indexed by `FlatNode::cat`.
    cats: Vec<([u64; 4], usize)>,
    /// Root index of each tree, in boosting order (iteration-major, then output).
    roots: Vec<u32>,
}

#[derive(Clone, Copy)]
struct FlatNode {
    /// Raw-value threshold, or the leaf value for leaves.
    thr: f64,
    feature: u32,
    left: u32,
    right: u32,
    leaf: bool,
    missing_left: bool,
    /// Index into `FlatForest::cats`, or `u32::MAX` for a numeric split.
    cat: u32,
}

impl FlatForest {
    fn new(trees: &[Vec<HTree>], binner: &Binner) -> Self {
        let mut nodes = Vec::new();
        let mut roots = Vec::new();
        let mut cats = Vec::new();
        for t in trees.iter().flatten() {
            let base = nodes.len() as u32;
            roots.push(base);
            for n in &t.nodes {
                let thr = if n.leaf {
                    n.value
                } else {
                    let e = &binner.edges[n.feature];
                    e.get(n.bin_threshold as usize)
                        .copied()
                        .unwrap_or(f64::INFINITY)
                };
                let cat = if n.leaf || n.cat_left.is_empty() {
                    u32::MAX
                } else {
                    let mut w = [0u64; 4];
                    w.copy_from_slice(&n.cat_left);
                    cats.push((w, binner.edges[n.feature].len() + 1));
                    (cats.len() - 1) as u32
                };
                nodes.push(FlatNode {
                    cat,
                    thr,
                    feature: n.feature as u32,
                    left: base + n.left as u32,
                    right: base + n.right as u32,
                    leaf: n.leaf,
                    missing_left: n.missing_left,
                });
            }
        }
        FlatForest { nodes, roots, cats }
    }

    #[inline]
    fn eval(&self, root: u32, row: &[f64]) -> f64 {
        let mut i = root as usize;
        loop {
            let n = &self.nodes[i];
            if n.leaf {
                return n.thr;
            }
            let v = row[n.feature as usize];
            let left = if n.cat != u32::MAX {
                // same rule as `Binner::bin` for categorical features
                let (words, m) = &self.cats[n.cat as usize];
                if v >= 0.0 && v.fract() == 0.0 && v < *m as f64 {
                    bit(words, v as u8)
                } else {
                    n.missing_left
                }
            } else if v.is_nan() {
                n.missing_left
            } else {
                v <= n.thr
            };
            i = if left { n.left } else { n.right } as usize;
        }
    }
}

/// Slots per feature in a histogram: bins `0..=254` plus the missing slot
/// ([`MISSING`] = 255). Indexing by a raw `u8` bin therefore never needs a branch
/// or a bounds check.
const SLOTS: usize = 256;
/// Fewest features in one part of a histogram ([`Ctx::part`]).
const MIN_PART: usize = 4;
/// Rows per histogram partial. Partials are summed in a fixed order, so results do
/// not depend on the thread count.
const HCHUNK: usize = 16_384;
/// GOSS keeps the top 20 % of rows by |gradient| and samples 10 % of the rest
/// (LightGBM's defaults).
const GOSS_TOP: f64 = 0.2;
const GOSS_OTHER: f64 = 0.1;

/// Slots of consecutive features: `[feature][slot] -> [sum g, sum h, count]`.
type HistPart = Vec<[f64; 3]>;

/// Per-leaf histogram, cut into parts of [`Ctx::part`] features each so that the workers can take
/// them, update them in place and hand them back without copying.
struct Hist {
    parts: Vec<HistPart>,
}

impl Hist {
    /// The histogram of a leaf that will not be split.
    fn none() -> Self {
        Hist { parts: vec![] }
    }
    /// The slots of feature 0.
    fn first_feature(&self) -> &[[f64; 3]] {
        &self.parts[0][..SLOTS]
    }
}

thread_local! {
    /// Buffers of [`hist_block`], kept between calls: a fit makes thousands of short ones.
    static GH: std::cell::Cell<Vec<[[f32; 4]; SLOTS]>> = const { std::cell::Cell::new(Vec::new()) };
    static GC: std::cell::Cell<Vec<[[f64; 2]; SLOTS]>> = const { std::cell::Cell::new(Vec::new()) };
}

/// Rows ahead to prefetch in [`hist_block`].
const PREFETCH_AHEAD: usize = 16;

/// Add rows (at most [`HCHUNK`]) into the histograms of features `f0..f1` (`out`
/// holds only those features' slots). Bins are read from the row-major copy, so each row costs one
/// cache line however scattered the rows are, and the per-feature updates are
/// independent of each other. For sparse leaves (rows far apart) the bins and
/// gradients of the row `PREFETCH_AHEAD` positions ahead are prefetched, hiding the
/// memory latency of the gather; dense ranges are already handled by the hardware
/// prefetcher. With a constant hessian only gradients and integer counts are
/// accumulated, as `(g, count)` pairs that update with one vector add.
fn hist_block(
    rowbins: &[u8],
    d: usize,
    (f0, f1): (usize, usize),
    rows: &[AtomicU32],
    g: &[AtomicU64],
    h: Option<&[AtomicU64]>,
    out: &mut [[f64; 3]],
) {
    use dsml_core::simd::prefetch;
    let m = rows.len();
    if m == 0 {
        return;
    }
    let sparse = is_sparse(rows);
    let ahead = |j: usize| -> Option<usize> {
        if sparse {
            rows.get(j + PREFETCH_AHEAD)
                .map(|a| a.load(Relaxed) as usize)
        } else {
            None
        }
    };
    match h {
        Some(h) => {
            // [g, h, count, 0] in f32: one 128-bit add per update. A task covers at
            // most HCHUNK rows (about 64 per bin), so the f32 partial sums carry a
            // relative error near 1e-7 before they are merged in f64; counts are exact.
            let mut buf = GH.with(std::cell::Cell::take);
            buf.clear();
            buf.resize(f1 - f0, [[0.0f32; 4]; SLOTS]);
            let gh = &mut buf[..];
            for (j, r) in rows.iter().enumerate() {
                if let Some(k) = ahead(j) {
                    prefetch(&rowbins[k * d + f0]);
                    prefetch(&g[k]);
                    prefetch(&h[k]);
                }
                let i = r.load(Relaxed) as usize;
                let bins = &rowbins[i * d + f0..i * d + f1];
                let v = [ld(&g[i]) as f32, ld(&h[i]) as f32, 1.0, 0.0];
                for (t, &b) in gh.iter_mut().zip(bins) {
                    let e = &mut t[b as usize];
                    for (e, v) in e.iter_mut().zip(v) {
                        *e += v;
                    }
                }
            }
            for (o, t) in out.chunks_exact_mut(SLOTS).zip(&*gh) {
                for (o, e) in o.iter_mut().zip(t) {
                    o[0] += f64::from(e[0]);
                    o[1] += f64::from(e[1]);
                    o[2] += f64::from(e[2]);
                }
            }
            GH.with(|b| b.set(buf));
        }
        None => {
            // (g, count) pairs: one 128-bit add per update
            let mut buf = GC.with(std::cell::Cell::take);
            buf.clear();
            buf.resize(f1 - f0, [[0.0f64; 2]; SLOTS]);
            let gc = &mut buf[..];
            for (j, r) in rows.iter().enumerate() {
                if let Some(k) = ahead(j) {
                    prefetch(&rowbins[k * d + f0]);
                    prefetch(&g[k]);
                }
                let i = r.load(Relaxed) as usize;
                let bins = &rowbins[i * d + f0..i * d + f1];
                let gv = ld(&g[i]);
                for (t, &b) in gc.iter_mut().zip(bins) {
                    let e = &mut t[b as usize];
                    e[0] += gv;
                    e[1] += 1.0;
                }
            }
            for (o, t) in out.chunks_exact_mut(SLOTS).zip(&*gc) {
                for (o, e) in o.iter_mut().zip(t) {
                    o[0] += e[0];
                    o[2] += e[1];
                }
            }
            GC.with(|b| b.set(buf));
        }
    }
}

/// Quantized-gradient packing: one `u64` per row holding a stochastically rounded
/// 8-bit gradient (signed, bits 42..64), 8-bit hessian (bits 20..42) and a count of 1
/// (bits 0..20). Summing packed values with one integer add sums all three fields:
/// a histogram task covers at most [`HCHUNK`] = 2^14 rows, so the count stays below
/// 2^20, the hessian sum below 255 · 2^14 < 2^22 and the gradient sum within ±2^21 —
/// no field carries into the next.
const QG_SHIFT: u32 = 42;
const QH_SHIFT: u32 = 20;
const QC_MASK: u64 = (1 << QH_SHIFT) - 1;
const QH_MASK: u64 = (1 << (QG_SHIFT - QH_SHIFT)) - 1;

/// [`hist_block`] for packed quantized gradients; `scale` = (gradient, hessian) units.
fn hist_block_quantized(
    rowbins: &[u8],
    d: usize,
    (f0, f1): (usize, usize),
    rows: &[AtomicU32],
    q: &[AtomicU64],
    scale: (f64, f64),
    out: &mut [[f64; 3]],
) {
    use dsml_core::simd::prefetch;
    debug_assert!(rows.len() <= HCHUNK);
    let sparse = is_sparse(rows);
    let mut acc = vec![[0u64; SLOTS]; f1 - f0];
    for (j, r) in rows.iter().enumerate() {
        if sparse {
            if let Some(k) = rows.get(j + PREFETCH_AHEAD) {
                let k = k.load(Relaxed) as usize;
                prefetch(&rowbins[k * d + f0]);
                prefetch(&q[k]);
            }
        }
        let i = r.load(Relaxed) as usize;
        let v = q[i].load(Relaxed);
        for (t, &b) in acc.iter_mut().zip(&rowbins[i * d + f0..i * d + f1]) {
            let e = &mut t[b as usize];
            *e = e.wrapping_add(v);
        }
    }
    for (o, t) in out.chunks_exact_mut(SLOTS).zip(&acc) {
        for (o, &e) in o.iter_mut().zip(t) {
            let g = (e as i64) >> QG_SHIFT;
            let h = (e >> QH_SHIFT) & QH_MASK;
            o[0] += g as f64 * scale.0;
            o[1] += h as f64 * scale.1;
            o[2] += (e & QC_MASK) as f64;
        }
    }
}

#[derive(Clone, Copy)]
struct SplitInfo {
    gain: f64,
    feature: usize,
    bin: u8,
    missing_left: bool,
    // left-child sums, so children need no pass over their rows
    gl: f64,
    hl: f64,
    nl: f64,
    /// Categorical split: bitset of the bins sent left.
    cat: Option<[u64; 4]>,
}

/// Per-leaf constraints on split search.
struct NodeCons<'a> {
    /// Bounds on the (unscaled) leaf value from monotonic constraints.
    lo: f64,
    hi: f64,
    /// Features allowed by interaction constraints (`None` = all).
    allowed: Option<&'a [bool]>,
}

/// Smoothing added to the hessian sum when ordering categories (LightGBM `cat_smooth`).
const CAT_SMOOTH: f64 = 10.0;

/// Best split of features `feats`, whose slots are `part`.
#[allow(clippy::too_many_arguments)]
fn best_split(
    part: &[[f64; 3]],
    nbins: &[usize],
    gt: f64,
    ht: f64,
    n: f64,
    p: &GrowParams,
    cons: &NodeCons<'_>,
    feats: std::ops::Range<usize>,
) -> Option<SplitInfo> {
    let mut best: Option<SplitInfo> = None;
    let mut scratch = Scan::default();
    let f0 = feats.start;
    for f in feats {
        let hist = &part[(f - f0) * SLOTS..(f - f0 + 1) * SLOTS];
        if cons.allowed.is_some_and(|a| !a[f]) {
            continue;
        }
        let Some(bd) = &p.bundling else {
            let mono = p.monotonic.get(f).copied().unwrap_or(0);
            let is_cat = p.categorical.get(f).copied().unwrap_or(false);
            scan_feature(
                hist,
                nbins[f],
                f,
                mono,
                is_cat,
                (gt, ht, n),
                p,
                cons,
                &mut scratch,
                &mut best,
            );
            continue;
        };
        // bundle: rebuild each member's histogram (its default bin holds the rest)
        let hb = hist;
        for m in &bd.members[f] {
            let fh = &mut scratch.member;
            fh.clear();
            fh.resize(SLOTS, [0.0; 3]);
            let mut rest = [gt, ht, n];
            for c in m.offset..m.offset + m.n_bins - 1 {
                let e = hb[c];
                fh[m.decode(c).expect("member bin") as usize] = e;
                for (r, v) in rest.iter_mut().zip(e) {
                    *r -= v;
                }
            }
            fh[m.zero_bin as usize] = rest;
            let before = best.map(|s| s.gain);
            let fh = std::mem::take(&mut scratch.member);
            scan_feature(
                &fh,
                m.n_bins,
                m.feature,
                0,
                false,
                (gt, ht, n),
                p,
                cons,
                &mut scratch,
                &mut best,
            );
            scratch.member = fh;
            // a new best on this member: express it as a bitset over the bundle's bins
            if let Some(s) = best
                .as_mut()
                .filter(|s| Some(s.gain) != before && s.feature == m.feature && s.cat.is_none())
            {
                let t = s.bin;
                let left0 = m.zero_bin <= t;
                let mut w = [0u64; 4];
                for c in 0..bd.n_bins[f] {
                    let left = m.decode(c).map_or(left0, |b| b <= t);
                    if left {
                        w[c >> 6] |= 1 << (c & 63);
                    }
                }
                s.feature = f;
                s.cat = Some(w);
                s.missing_left = false;
            }
        }
    }
    best
}

/// Reusable buffers of [`best_split`].
struct Scan {
    order: Vec<(f64, usize)>,
    /// Histogram of one bundle member (bundled data only).
    member: HistPart,
    thresholds: Thresholds,
}

impl Default for Scan {
    fn default() -> Self {
        Scan {
            order: vec![],
            member: vec![],
            thresholds: Thresholds {
                g: [0.0; SLOTS],
                h: [0.0; SLOTS],
                c: [0.0; SLOTS],
                gain: [0.0; SLOTS],
                bin: [0; SLOTS],
            },
        }
    }
}

/// Scan one feature's histogram `hf` (`nb` bins plus the missing slot) and update
/// `best` with any better split.
#[allow(clippy::too_many_arguments)]
fn scan_feature(
    hf: &[[f64; 3]],
    nb: usize,
    f: usize,
    mono: i8,
    is_cat: bool,
    (gt, ht, n): (f64, f64, f64),
    p: &GrowParams,
    cons: &NodeCons<'_>,
    scratch: &mut Scan,
    best: &mut Option<SplitInfo>,
) {
    let value = |g: f64, h: f64| (-g / (h + p.l2)).clamp(cons.lo, cons.hi);
    let bounded = cons.lo > f64::NEG_INFINITY || cons.hi < f64::INFINITY;
    // loss reduction of a leaf with sums (g, h) at its (constrained) optimal value;
    // equals g² / (h + λ) when unconstrained
    let score = |g: f64, h: f64| {
        if bounded {
            let w = value(g, h);
            -(2.0 * g * w + (h + p.l2) * w * w)
        } else {
            g * g / (h + p.l2)
        }
    };
    let parent = score(gt, ht);
    let msl = p.min_samples_leaf as f64;
    let miss = hf[MISSING as usize];
    // bins in scan order: ascending for numeric features; for categorical ones the
    // non-empty categories sorted by gradient / hessian, so a prefix is a subset
    let order = &mut scratch.order;
    order.clear();
    if is_cat {
        order.extend(
            hf.iter()
                .enumerate()
                .take(nb)
                .filter(|(_, e)| e[2] > 0.0)
                .map(|(b, e)| (e[0] / (e[1] + CAT_SMOOTH), b)),
        );
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    }
    let steps = if is_cat {
        order.len().saturating_sub(1)
    } else {
        nb.saturating_sub(1)
    };
    if !is_cat && !bounded && mono == 0 {
        for missing_left in [false, true] {
            let found = simd::vectorize(|| {
                scan_plain(
                    &hf[..steps],
                    missing_left.then_some(miss),
                    [gt, ht, n],
                    (p.l2, msl, parent),
                    best.as_ref().map_or(1e-12, |s| s.gain),
                    &mut scratch.thresholds,
                )
            });
            if let Some((bin, gain, [gl, hl, nl])) = found {
                *best = Some(SplitInfo {
                    gain,
                    feature: f,
                    bin,
                    missing_left,
                    gl,
                    hl,
                    nl,
                    cat: None,
                });
            }
            if miss[2] == 0.0 {
                break; // no missing values: direction irrelevant
            }
        }
        return;
    }
    for missing_left in [false, true] {
        let (mut gl, mut hl, mut nl) = if missing_left {
            (miss[0], miss[1], miss[2])
        } else {
            (0.0, 0.0, 0.0)
        };
        for j in 0..steps {
            let b = if is_cat { order[j].1 } else { j };
            let e = hf[b];
            gl += e[0];
            hl += e[1];
            nl += e[2];
            if !is_cat && e[2] == 0.0 && !(missing_left && j == 0) {
                continue; // same partition as the previous bin
            }
            let nr = n - nl;
            if nl < msl || nr < msl {
                continue;
            }
            if mono != 0 && !is_cat {
                let (wl, wr) = (value(gl, hl), value(gt - gl, ht - hl));
                if (mono > 0 && wl > wr) || (mono < 0 && wl < wr) {
                    continue;
                }
            }
            let gain = score(gl, hl) + score(gt - gl, ht - hl) - parent;
            if gain > best.as_ref().map(|s| s.gain).unwrap_or(1e-12) {
                let cat = is_cat.then(|| {
                    let mut w = [0u64; 4];
                    for &(_, c) in &order[..=j] {
                        w[c >> 6] |= 1 << (c & 63);
                    }
                    w
                });
                *best = Some(SplitInfo {
                    gain,
                    feature: f,
                    bin: b as u8,
                    missing_left,
                    gl,
                    hl,
                    nl,
                    cat,
                });
            }
        }
        if miss[2] == 0.0 {
            break; // no missing values: direction irrelevant
        }
    }
}

/// Sums of the bins up to each threshold of [`scan_plain`], and the gains.
struct Thresholds {
    g: [f64; SLOTS],
    h: [f64; SLOTS],
    c: [f64; SLOTS],
    gain: [f64; SLOTS],
    bin: [u8; SLOTS],
}

/// The scan of [`scan_feature`] for a numeric feature without constraints, in two loops without
/// unpredictable branches: sums of the bins up to each threshold, then the gains, which the
/// compiler vectorizes. Returns the first threshold with the largest gain above `floor`:
/// (bin, gain, left sums).
///
/// Empty bins are left out: they give the partition of the bin before them, and after the
/// subtraction from the parent their sums may hold a rounding error instead of zero.
#[inline(always)]
fn scan_plain(
    hf: &[[f64; 3]],
    missing: Option<[f64; 3]>,
    [gt, ht, n]: [f64; 3],
    (l2, min_leaf, parent): (f64, f64, f64),
    floor: f64,
    t: &mut Thresholds,
) -> Option<(u8, f64, [f64; 3])> {
    let mut acc = missing.unwrap_or([0.0; 3]);
    let mut m = 0;
    for (j, e) in hf.iter().enumerate() {
        for (a, v) in acc.iter_mut().zip(e) {
            *a += v;
        }
        if n - acc[2] < min_leaf {
            break; // too few rows on the right from here on
        }
        // always written, kept only if the threshold counts (`m` never exceeds `j`)
        let at = m % SLOTS;
        (t.g[at], t.h[at], t.c[at], t.bin[at]) = (acc[0], acc[1], acc[2], j as u8);
        // the first bin counts when missing values go left: it separates them from the rest
        let counts = (e[2] != 0.0) | (missing.is_some() & (j == 0));
        m += usize::from(counts & (acc[2] >= min_leaf));
    }
    let gain = &mut t.gain[..m];
    for ((o, g), h) in gain.iter_mut().zip(&t.g[..m]).zip(&t.h[..m]) {
        let (gr, hr) = (gt - g, ht - h);
        *o = g * g / (h + l2) + gr * gr / (hr + l2) - parent;
    }
    // the largest gain first (vectorized), then where it is
    let mut top = [floor; 4];
    let fours = gain.chunks_exact(4);
    let rest = fours.remainder();
    for four in fours {
        for (t, v) in top.iter_mut().zip(four) {
            *t = if *v > *t { *v } else { *t };
        }
    }
    let top = top
        .iter()
        .chain(rest)
        .fold(floor, |a, &v| if v > a { v } else { a });
    if top <= floor {
        return None;
    }
    let j = gain.iter().position(|v| *v == top)?;
    Some((t.bin[j], top, [t.g[j], t.h[j], t.c[j]]))
}

/// One feature inside an exclusive-feature bundle.
#[derive(Clone, Copy, Debug)]
struct BundleMember {
    feature: usize,
    /// First bundle bin of this feature's non-default bins.
    offset: usize,
    /// The feature's bin of the value 0 (its "default" bin, stored as bundle bin 0).
    zero_bin: u8,
    /// Bins of the feature (including the default one).
    n_bins: usize,
}

impl BundleMember {
    /// Bundle bin of feature bin `b` (`b != zero_bin`).
    #[inline]
    fn encode(&self, b: u8) -> u8 {
        let i = if b < self.zero_bin { b } else { b - 1 } as usize;
        (self.offset + i) as u8
    }
    /// Feature bin of bundle bin `c`, if `c` belongs to this feature.
    #[inline]
    fn decode(&self, c: usize) -> Option<u8> {
        if c < self.offset || c >= self.offset + self.n_bins - 1 {
            return None;
        }
        let i = (c - self.offset) as u8;
        Some(if i < self.zero_bin { i } else { i + 1 })
    }
}

/// Exclusive feature bundling (LightGBM's EFB) for sparse input: features that are
/// never non-default in the same row share one byte column. Bundle bin 0 means "every
/// member at its default bin"; each member's other bins follow at its offset. The
/// bundling is exact (no conflicting rows), so trees grown on bundles are the trees
/// grown on the original features.
#[derive(Clone, Debug)]
struct Bundling {
    members: Vec<Vec<BundleMember>>,
    n_bins: Vec<usize>,
}

/// Rows-occupied bitmaps are kept for at most this many open bundles.
const MAX_OPEN_BUNDLES: usize = 128;

impl Bundling {
    /// `min_count`: features active in fewer rows than this are left out. With
    /// `min_count = min_samples_leaf` this is exact: every split of such a feature has a
    /// side without the default bin, holding fewer than `min_samples_leaf` rows.
    fn build(x: &dsml_core::sparse::CscMatrix, binner: &Binner, min_count: usize) -> Self {
        let n = x.rows;
        let zero_bin: Vec<u8> = (0..x.cols).map(|f| binner.bin(f, 0.0)).collect();
        // rows where each feature is off its default bin
        let zb = &zero_bin;
        let active_rows = |f: usize| {
            (x.indptr[f]..x.indptr[f + 1])
                .filter(move |&k| binner.bin(f, x.data[k]) != zb[f])
                .map(move |k| x.indices[k])
        };
        let nnz: Vec<usize> = (0..x.cols).map(|f| active_rows(f).count()).collect();
        let mut order: Vec<usize> = (0..x.cols)
            .filter(|&f| binner.n_bins(f) > 1 && nnz[f] > 0 && nnz[f] >= min_count)
            .collect();
        order.sort_by(|&a, &b| nnz[b].cmp(&nnz[a]).then(a.cmp(&b)));
        struct Open {
            bundle: usize,
            used: Vec<u64>,
            filled: usize,
        }
        let mut members: Vec<Vec<BundleMember>> = vec![];
        let mut n_bins: Vec<usize> = vec![];
        let mut open: Vec<Open> = vec![];
        for f in order {
            let need = binner.n_bins(f) - 1;
            let mut placed = None;
            // dense features would conflict with everything: give them their own bundle
            if nnz[f] * 2 <= n {
                for (oi, o) in open.iter().enumerate() {
                    if n_bins[o.bundle] + need > MISSING as usize {
                        continue;
                    }
                    if active_rows(f).all(|r| (o.used[r >> 6] >> (r & 63)) & 1 == 0) {
                        placed = Some(oi);
                        break;
                    }
                }
            }
            let oi = match placed {
                Some(oi) => oi,
                None => {
                    members.push(vec![]);
                    n_bins.push(1);
                    if open.len() == MAX_OPEN_BUNDLES && nnz[f] * 2 <= n {
                        // retire the open bundle with the least room left (most rows taken,
                        // then most bins) and reuse its bitmap slot, so sparse features keep
                        // packing instead of each getting a column of its own
                        let (oi, _) = open
                            .iter()
                            .enumerate()
                            .max_by_key(|(i, o)| {
                                (o.filled, n_bins[o.bundle], std::cmp::Reverse(*i))
                            })
                            .expect("open bundles");
                        let o = &mut open[oi];
                        o.bundle = members.len() - 1;
                        o.used.iter_mut().for_each(|w| *w = 0);
                        o.filled = 0;
                        oi
                    } else if nnz[f] * 2 > n {
                        // no bitmap: this bundle stays single-feature
                        let b = members.len() - 1;
                        members[b].push(BundleMember {
                            feature: f,
                            offset: 1,
                            zero_bin: zero_bin[f],
                            n_bins: need + 1,
                        });
                        n_bins[b] += need;
                        continue;
                    } else {
                        open.push(Open {
                            bundle: members.len() - 1,
                            used: vec![0; n.div_ceil(64)],
                            filled: 0,
                        });
                        open.len() - 1
                    }
                }
            };
            let o = &mut open[oi];
            for r in active_rows(f) {
                o.used[r >> 6] |= 1 << (r & 63);
            }
            o.filled += nnz[f];
            let b = o.bundle;
            members[b].push(BundleMember {
                feature: f,
                offset: n_bins[b],
                zero_bin: zero_bin[f],
                n_bins: need + 1,
            });
            n_bins[b] += need;
        }
        if members.is_empty() {
            // every feature constant: one empty bundle keeps the trainer's shapes valid
            members.push(vec![]);
            n_bins.push(1);
        }
        Bundling { members, n_bins }
    }

    /// Column-major bundle bins of the rows of `x`.
    /// Fails with a resource-limit error, instead of aborting the process, when the
    /// `bundles x rows` bytes cannot be allocated.
    fn encode(&self, x: &dsml_core::sparse::CscMatrix, binner: &Binner) -> Result<Vec<Vec<u8>>> {
        let threads = if x.data.len() > 100_000 {
            default_threads()
        } else {
            1
        };
        let cols = par_range(self.members.len(), threads, |b| {
            let mut col: Vec<u8> = Vec::new();
            if col.try_reserve_exact(x.rows).is_err() {
                return None;
            }
            col.resize(x.rows, 0);
            for m in &self.members[b] {
                let f = m.feature;
                for k in x.indptr[f]..x.indptr[f + 1] {
                    let fb = binner.bin(f, x.data[k]);
                    if fb != m.zero_bin {
                        col[x.indices[k]] = m.encode(fb);
                    }
                }
            }
            Some(col)
        });
        let n = cols.len();
        cols.into_iter().collect::<Option<Vec<_>>>().ok_or_else(|| {
            DsmlError::resource(format!(
                "fit_sparse: not enough memory for {n} feature bundles x {} rows ({:.1} GB of bins); \
                 use fewer rows, raise min_samples_leaf or use fit_stream",
                x.rows,
                n as f64 * x.rows as f64 / 1e9
            ))
        })
    }

    /// Rewrite a tree grown on bundles (splits are bundle-bin bitsets) as ordinary
    /// threshold splits on the original features. Every bundle split separates one
    /// member's bins by a threshold, so the member and threshold are recoverable.
    fn unbundle(&self, tree: &mut HTree) {
        for nd in tree.nodes.iter_mut().filter(|n| !n.leaf) {
            let j = nd.feature;
            let left0 = bit(&nd.cat_left, 0);
            let mut found = None;
            for m in &self.members[j] {
                let left = |b: u8| {
                    if b == m.zero_bin {
                        left0
                    } else {
                        bit(&nd.cat_left, m.encode(b))
                    }
                };
                if (0..m.n_bins as u8).any(|b| left(b) != left0) {
                    let t = (0..m.n_bins as u8).filter(|&b| left(b)).max().unwrap_or(0);
                    found = Some((m.feature, t));
                    break;
                }
            }
            let (f, t) = found.expect("a bundle split separates one member's bins");
            nd.feature = f;
            nd.bin_threshold = u16::from(t);
            // NaN at prediction time is treated like 0
            nd.missing_left = left0;
            nd.cat_left = vec![];
        }
    }
}

/// Whether a row with bin `b` goes left under split `s` (branch-free).
#[inline]
fn goes_left(b: u8, s: &SplitInfo) -> bool {
    match &s.cat {
        None => (b != MISSING && b <= s.bin) | (b == MISSING && s.missing_left),
        // bit 255 (MISSING) is never set
        Some(w) => bit(w, b) | (b == MISSING && s.missing_left),
    }
}

/// Number of rows of `rows` that go left under `s`.
fn count_left(rows: &[AtomicU32], col: &[u8], s: &SplitInfo) -> usize {
    let sparse = is_sparse(rows);
    let mut n = 0;
    for (j, a) in rows.iter().enumerate() {
        if sparse {
            if let Some(k) = rows.get(j + PREFETCH_AHEAD) {
                dsml_core::simd::prefetch(&col[k.load(Relaxed) as usize]);
            }
        }
        n += usize::from(goes_left(col[a.load(Relaxed) as usize], s));
    }
    n
}

/// Whether the (ascending) row indices are spread out enough that gathers by row
/// miss the cache and benefit from software prefetch.
fn is_sparse(rows: &[AtomicU32]) -> bool {
    match (rows.first(), rows.last()) {
        (Some(a), Some(z)) => (z.load(Relaxed) - a.load(Relaxed)) as usize + 1 > 2 * rows.len(),
        _ => false,
    }
}

/// Stable scatter of `src` into `dst`: left rows from `dst[wl]` on, right rows from
/// `dst[wr]` on. The target index is chosen without a branch.
fn scatter(
    src: &[AtomicU32],
    dst: &[AtomicU32],
    col: &[u8],
    s: &SplitInfo,
    mut wl: usize,
    mut wr: usize,
) {
    let sparse = is_sparse(src);
    for (j, a) in src.iter().enumerate() {
        if sparse {
            if let Some(k) = src.get(j + PREFETCH_AHEAD) {
                dsml_core::simd::prefetch(&col[k.load(Relaxed) as usize]);
            }
        }
        let i = a.load(Relaxed);
        let left = goes_left(col[i as usize], s);
        let k = if left { wl } else { wr };
        dst[k].store(i, Relaxed);
        wl += usize::from(left);
        wr += usize::from(!left);
    }
}

#[inline]
fn ld(a: &AtomicU64) -> f64 {
    f64::from_bits(a.load(Relaxed))
}
#[inline]
fn st_u(a: &AtomicU64, v: u64) {
    a.store(v, Relaxed);
}

#[inline]
fn st(a: &AtomicU64, v: f64) {
    a.store(v.to_bits(), Relaxed)
}
fn atomics(v: impl IntoIterator<Item = f64>) -> Vec<AtomicU64> {
    v.into_iter().map(|x| AtomicU64::new(x.to_bits())).collect()
}

/// Sums buffers across the workers of a data-parallel fit
/// ([`HistGradientBoostingClassifier::fit_distributed`]). Every worker must receive
/// bit-identical sums (a ring all-reduce does), so all of them grow the same trees.
/// Any `FnMut(&mut [f64])` is a reducer, e.g.
/// `|buf: &mut [f64]| member.all_reduce_sum(buf)` with a `dsml_distributed` ring member.
pub trait HistReducer {
    /// Replace `buf` with the element-wise sum of every worker's `buf`.
    fn all_reduce_sum(&mut self, buf: &mut [f64]);
}

impl<F: FnMut(&mut [f64])> HistReducer for F {
    fn all_reduce_sum(&mut self, buf: &mut [f64]) {
        self(buf)
    }
}

type Reducer<'r> = Option<&'r mut dyn HistReducer>;

/// A histogram builder outside the CPU pool, e.g. a GPU (see the `dsml-gpu` crate).
/// Training with a backend uses quantized gradients: integer sums make the result
/// independent of the order in which the device adds them.
pub trait HistBackend {
    /// Row-major bins of the `n` training rows (`n × d` bytes; 255 = missing).
    /// Called once per fit.
    fn load_bins(&mut self, rowbins: &[u8], n: usize, d: usize) -> Result<()>;
    /// Per-row quantized gradient and hessian, packed as `(g as i8 as u8) << 8 | h`.
    /// Called after every gradient pass.
    fn load_gradients(&mut self, gh: &[u16]) -> Result<()>;
    /// For the given rows, the sums `[Σg, Σh, count]` per feature and bin, as
    /// `d × 256` entries (slot 255 = missing).
    fn histogram(&mut self, rows: &[u32]) -> Result<Vec<[i64; 3]>>;
}

/// Reference [`HistBackend`] on the CPU (single thread), for testing other backends.
#[derive(Default)]
pub struct CpuHistBackend {
    bins: Vec<u8>,
    d: usize,
    gh: Vec<u16>,
}

impl HistBackend for CpuHistBackend {
    fn load_bins(&mut self, rowbins: &[u8], _n: usize, d: usize) -> Result<()> {
        self.bins = rowbins.to_vec();
        self.d = d;
        Ok(())
    }
    fn load_gradients(&mut self, gh: &[u16]) -> Result<()> {
        self.gh = gh.to_vec();
        Ok(())
    }
    fn histogram(&mut self, rows: &[u32]) -> Result<Vec<[i64; 3]>> {
        let d = self.d;
        let mut out = vec![[0i64; 3]; d * SLOTS];
        for &r in rows {
            let r = r as usize;
            let v = self.gh[r];
            let (g, h) = (i64::from((v >> 8) as u8 as i8), i64::from(v & 0xff));
            for (f, &b) in self.bins[r * d..(r + 1) * d].iter().enumerate() {
                let e = &mut out[f * SLOTS + b as usize];
                e[0] += g;
                e[1] += h;
                e[2] += 1;
            }
        }
        Ok(out)
    }
}

/// The fit's histogram backend, if any, and the reason it was dropped, if it failed.
struct Backend<'b> {
    dev: Option<&'b mut dyn HistBackend>,
    error: Option<String>,
}

impl Backend<'_> {
    fn none() -> Self {
        Backend {
            dev: None,
            error: None,
        }
    }
    /// Run `f` on the device; on failure fall back to the CPU for the rest of the fit.
    fn call<T>(&mut self, f: impl FnOnce(&mut dyn HistBackend) -> Result<T>) -> Option<T> {
        let dev = self.dev.as_deref_mut()?;
        match f(dev) {
            Ok(v) => Some(v),
            Err(e) => {
                self.error = Some(e.to_string());
                self.dev = None;
                None
            }
        }
    }
}

/// Binned training (and validation) data, ready for boosting.
struct Prepared {
    binner: Binner,
    /// Column-major bins of the training rows.
    binned: Vec<Vec<u8>>,
    y: Vec<f64>,
    /// Class indices of the training rows (classifiers).
    enc: Vec<usize>,
    binned_v: Vec<Vec<u8>>,
    yv: Vec<f64>,
    cv: Vec<usize>,
    classes: Vec<f64>,
    n_features: usize,
    /// Query-group row offsets (ranking only; empty otherwise).
    groups: Vec<usize>,
    /// Set when `binned` holds exclusive-feature bundles (sparse input).
    bundling: Option<Bundling>,
}

struct GrowParams {
    max_leaf_nodes: usize,
    max_depth: Option<usize>,
    min_samples_leaf: usize,
    l2: f64,
    lr: f64,
    /// Per feature: +1 increasing, -1 decreasing, 0 free (empty = none).
    monotonic: Vec<i8>,
    /// Per feature: categorical (empty = none).
    categorical: Vec<bool>,
    /// Interaction-constraint groups, every feature in at least one (empty = none).
    groups: Vec<Vec<usize>>,
    /// Exclusive feature bundles when training on sparse input.
    bundling: Option<Arc<Bundling>>,
}

/// Training objective.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Loss {
    Logistic,
    Squared,
    Absolute,
    Quantile(f64),
    Poisson,
    Gamma,
    Tweedie(f64),
    LambdaRank,
}

impl Loss {
    fn parse(name: &str, quantile: f64, power: f64, classifier: bool) -> Result<Loss> {
        let l = match (classifier, name) {
            (true, "" | "log_loss") => Loss::Logistic,
            (false, "" | "squared_error") => Loss::Squared,
            (false, "absolute_error") => Loss::Absolute,
            (false, "quantile") => {
                if !(quantile > 0.0 && quantile < 1.0) {
                    return Err(DsmlError::param("quantile", "must be in (0, 1)"));
                }
                Loss::Quantile(quantile)
            }
            (false, "poisson") => Loss::Poisson,
            (false, "gamma") => Loss::Gamma,
            (false, "tweedie") => {
                if !(1.0..=2.0).contains(&power) || power == 1.0 || power == 2.0 {
                    return Err(DsmlError::param(
                        "tweedie_power",
                        "must be in (1, 2); use loss = poisson or gamma for 1 or 2",
                    ));
                }
                Loss::Tweedie(power)
            }
            (false, "lambdarank") => Loss::LambdaRank,
            _ => {
                return Err(DsmlError::param(
                    "loss",
                    if classifier {
                        "classifiers support log_loss"
                    } else {
                        "one of squared_error, absolute_error, quantile, poisson, gamma, tweedie, lambdarank"
                    },
                ))
            }
        };
        Ok(l)
    }
    /// Constant hessian (1): histograms then need no hessian pass.
    fn const_hess(self) -> bool {
        matches!(self, Loss::Squared | Loss::Absolute | Loss::Quantile(_))
    }
    /// Raw scores are log-means (predictions are `exp(raw)`).
    fn log_link(self) -> bool {
        matches!(self, Loss::Poisson | Loss::Gamma | Loss::Tweedie(_))
    }
    /// Quantile that leaf values are re-fitted to after each tree (LightGBM-style leaf
    /// renewal), for losses whose gradient carries no magnitude.
    fn renew_quantile(self) -> Option<f64> {
        match self {
            Loss::Absolute => Some(0.5),
            Loss::Quantile(a) => Some(a),
            _ => None,
        }
    }
    /// Gradient and hessian of a regression loss at raw score `f`.
    #[inline]
    fn grad(self, y: f64, f: f64) -> (f64, f64) {
        match self {
            Loss::Squared => (f - y, 1.0),
            Loss::Absolute => ((f - y).signum() * f64::from(u8::from(f != y)), 1.0),
            Loss::Quantile(a) => (if y > f { -a } else { 1.0 - a }, 1.0),
            Loss::Poisson => {
                let mu = f.exp();
                (mu - y, mu.max(1e-16))
            }
            Loss::Gamma => {
                let t = y * (-f).exp();
                (1.0 - t, t.max(1e-16))
            }
            Loss::Tweedie(p) => {
                let (a, b) = (((1.0 - p) * f).exp(), ((2.0 - p) * f).exp());
                (-y * a + b, (-y * (1.0 - p) * a + (2.0 - p) * b).max(1e-16))
            }
            Loss::Logistic | Loss::LambdaRank => unreachable!("not a pointwise regression loss"),
        }
    }
    /// Pointwise loss (up to constants) for early stopping.
    fn loss(self, y: f64, f: f64) -> f64 {
        match self {
            Loss::Squared => (f - y).powi(2),
            Loss::Absolute => (f - y).abs(),
            Loss::Quantile(a) => {
                let d = y - f;
                if d >= 0.0 {
                    a * d
                } else {
                    (a - 1.0) * d
                }
            }
            Loss::Poisson => f.exp() - y * f,
            Loss::Gamma => y * (-f).exp() + f,
            Loss::Tweedie(p) => {
                -y * ((1.0 - p) * f).exp() / (1.0 - p) + ((2.0 - p) * f).exp() / (2.0 - p)
            }
            Loss::Logistic | Loss::LambdaRank => 0.0,
        }
    }
    /// Check the targets are in the loss's domain.
    fn check_targets(self, y: &[f64]) -> Result<()> {
        let bad = match self {
            Loss::Poisson | Loss::Tweedie(_) => {
                y.iter().any(|&v| v < 0.0) || y.iter().all(|&v| v == 0.0)
            }
            Loss::Gamma => y.iter().any(|&v| v <= 0.0),
            Loss::LambdaRank => y
                .iter()
                .any(|&v| !(0.0..=31.0).contains(&v) || v.fract() != 0.0),
            _ => false,
        };
        if bad {
            return Err(DsmlError::invalid(match self {
                Loss::Gamma => "gamma loss needs strictly positive targets",
                Loss::LambdaRank => "lambdarank needs integer relevance labels in 0..=31",
                _ => "poisson / tweedie loss needs non-negative targets that are not all zero",
            }));
        }
        Ok(())
    }
}

/// `a`-quantile of `v` (linear interpolation), reordering `v`; O(len).
fn quantile_select(v: &mut [f64], a: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let pos = a * (v.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let len = v.len();
    let (_, &mut x, rest) = v.select_nth_unstable_by(lo, f64::total_cmp);
    if lo + 1 >= len || pos == lo as f64 {
        return x;
    }
    let y = rest.iter().copied().fold(f64::INFINITY, f64::min);
    x + (pos - lo as f64) * (y - x)
}

/// LambdaMART gradients of one query group (NDCG, σ = 1), accumulated into `g`, `h`.
fn lambdarank_group(y: &[f64], f: &[f64], g: &mut [f64], h: &mut [f64]) {
    let m = y.len();
    g.iter_mut().for_each(|v| *v = 0.0);
    h.iter_mut().for_each(|v| *v = 0.0);
    let gain = |l: f64| l.exp2() - 1.0;
    let disc = |r: usize| 1.0 / ((r + 2) as f64).log2();
    let mut ideal: Vec<f64> = y.to_vec();
    ideal.sort_by(|a, b| b.total_cmp(a));
    let max_dcg: f64 = ideal
        .iter()
        .enumerate()
        .map(|(r, &l)| gain(l) * disc(r))
        .sum();
    if max_dcg <= 0.0 {
        return;
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| f[b].total_cmp(&f[a]).then(a.cmp(&b)));
    let mut rank = vec![0; m];
    for (r, &i) in order.iter().enumerate() {
        rank[i] = r;
    }
    for i in 0..m {
        for j in 0..m {
            if y[i] <= y[j] {
                continue;
            }
            let delta =
                (gain(y[i]) - gain(y[j])).abs() * (disc(rank[i]) - disc(rank[j])).abs() / max_dcg;
            let rho = 1.0 / (1.0 + (f[i] - f[j]).exp());
            g[i] -= rho * delta;
            g[j] += rho * delta;
            let hh = rho * (1.0 - rho) * delta;
            h[i] += hh;
            h[j] += hh;
        }
    }
    h.iter_mut().for_each(|v| *v = v.max(1e-16));
}

/// Per-fit state shared with the pool workers. Every element is written by at most
/// one task per pool run (tasks own disjoint row ranges), so relaxed atomics, which
/// compile to plain loads and stores, give race-free shared writes in safe Rust.
struct Shared {
    /// Two buffers of row indices. A leaf's rows are a range of one buffer; splitting
    /// it scatters them into the same range of the other buffer, so partitioning
    /// needs no copy back. Ranges of live leaves never overlap.
    rows: [Vec<AtomicU32>; 2],
    /// Gradients and hessians (`f64` bits).
    g: Vec<AtomicU64>,
    h: Vec<AtomicU64>,
    /// Raw scores, row-major n × k.
    fs: Vec<AtomicU64>,
    /// Softmax probabilities, row-major n × k (multiclass only).
    prob: Vec<AtomicU64>,
    /// Packed quantized gradients (see [`QG_SHIFT`]) and their (gradient, hessian)
    /// units (`f64` bits), when `quantized_grad` is on.
    q: Vec<AtomicU64>,
    qscale: [AtomicU64; 2],
}

/// Units of parallel work, run by the fit's persistent [`scoped_pool`] workers.
enum Task {
    /// One part of the histograms and split searches after a leaf has been split.
    Grow(Box<Grow>),
    /// Quantize rows `r0..r1` of the gradients into `Shared::q` (stochastic rounding
    /// seeded by `seed`).
    Quantize { r0: usize, r1: usize, seed: u64 },
    /// LambdaMART gradients of query groups `g0..g1`.
    RankGrad { g0: usize, g1: usize },
    /// Histogram of `rows[buf][lo..hi]` for features `f0..f1`.
    Hist {
        buf: usize,
        lo: usize,
        hi: usize,
        f0: usize,
        f1: usize,
    },
    /// Count the rows of `rows[buf][lo..hi]` that go left under `split`.
    Count {
        buf: usize,
        lo: usize,
        hi: usize,
        split: SplitInfo,
    },
    /// Scatter `rows[buf][lo..hi]` into the other buffer: left rows from `wl`,
    /// right rows from `wr`.
    Scatter {
        buf: usize,
        lo: usize,
        hi: usize,
        split: SplitInfo,
        wl: usize,
        wr: usize,
    },
    /// Set `rows[0][i] = i` for `i` in `r0..r1`.
    Iota { r0: usize, r1: usize },
    /// Add `v` to output `c` of the scores of rows `rows[buf][lo..hi]`.
    AddLeaf {
        buf: usize,
        lo: usize,
        hi: usize,
        v: f64,
        c: usize,
    },
    /// Gradients and hessians of rows `r0..r1` for output `c`.
    Grad { r0: usize, r1: usize, c: usize },
    /// Softmax of the raw scores of rows `r0..r1`.
    Softmax { r0: usize, r1: usize },
    /// Add the predictions of `tree` to output `c` of training rows `r0..r1`.
    Predict {
        c: usize,
        r0: usize,
        r1: usize,
        tree: Arc<HTree>,
    },
}

/// The totals of a leaf and the constraints on splitting it.
#[derive(Clone)]
struct Node {
    /// Sums of the gradients and hessians, and the number of rows.
    sums: [f64; 3],
    /// Monotonic-constraint bounds on the unscaled leaf value.
    bounds: (f64, f64),
    /// Features allowed by interaction constraints (`None` = all).
    allowed: Option<Arc<Vec<bool>>>,
}

/// The histogram of the smaller child of a split.
enum Small<T> {
    Built(T),
    /// To be built from `rows[buf][lo..hi]`: (buf, lo, hi).
    Rows(usize, usize, usize),
}

/// Input of [`Task::Grow`]: the features from `f0` on that one histogram part holds.
struct Grow {
    f0: usize,
    small: Small<HistPart>,
    /// The part of the parent, turned into the larger child's by subtraction.
    parent: Option<HistPart>,
    /// The smaller and the larger child, if they may be split.
    nodes: [Option<Node>; 2],
}

/// Output of [`Task::Grow`]: parts and best splits of the smaller and the larger child.
type Grown = [(HistPart, Option<SplitInfo>); 2];

enum Out {
    Grow(Box<Grown>),
    Hist(HistPart),
    Count(usize),
    Done,
}

/// Read-only inputs of one fit plus the shared state.
struct Ctx<'a> {
    /// Column-major bins (partitioning, prediction).
    binned: &'a [Vec<u8>],
    /// Row-major copy of the same bins (histograms).
    rowbins: &'a [u8],
    nbins: &'a [usize],
    shared: &'a Shared,
    classifier: bool,
    const_hess: bool,
    k: usize,
    enc: &'a [usize],
    y: &'a [f64],
    loss: Loss,
    /// Query-group row offsets (ranking only).
    groups: &'a [usize],
    quantized: bool,
    gp: &'a GrowParams,
    /// Features in one part of a histogram.
    part: usize,
    /// Histogram parts of finished leaves, for reuse.
    spare: std::sync::Mutex<Vec<HistPart>>,
}

impl Ctx<'_> {
    /// An empty part, with the storage of a finished one if there is any. All parts come from
    /// here and return through [`Ctx::recycle`], so there are never more than one tree needs.
    fn empty_part(&self) -> HistPart {
        let spare = self.spare.lock().ok().and_then(|mut s| s.pop());
        let mut part = spare.unwrap_or_default();
        part.clear();
        part
    }
    /// Cut the slots of all features into parts.
    fn cut(&self, data: &[[f64; 3]]) -> Hist {
        let parts = data.chunks(self.part * SLOTS).map(|slots| {
            let mut part = self.empty_part();
            part.extend_from_slice(slots);
            part
        });
        Hist {
            parts: parts.collect(),
        }
    }
    /// Keep the parts of histograms that are no longer needed.
    fn recycle(&self, parts: impl IntoIterator<Item = HistPart>) {
        if let Ok(mut spare) = self.spare.lock() {
            spare.extend(parts);
        }
    }

    /// Histogram of `rows[buf][lo..hi]` for features `f0..f1`.
    fn histogram(
        &self,
        (buf, lo, hi): (usize, usize, usize),
        (f0, f1): (usize, usize),
    ) -> HistPart {
        let sh = self.shared;
        let hs = (!self.const_hess).then_some(&sh.h[..]);
        let mut out = self.empty_part();
        out.resize((f1 - f0) * SLOTS, [0.0; 3]);
        // the kernels' compact partial sums are exact or near-exact only up to
        // HCHUNK rows: feed them sub-chunks and accumulate in f64
        for a in (lo..hi).step_by(HCHUNK) {
            let rows = &sh.rows[buf][a..(a + HCHUNK).min(hi)];
            let d = self.binned.len();
            if self.quantized {
                let scale = (ld(&sh.qscale[0]), ld(&sh.qscale[1]));
                hist_block_quantized(self.rowbins, d, (f0, f1), rows, &sh.q, scale, &mut out);
            } else {
                hist_block(self.rowbins, d, (f0, f1), rows, &sh.g, hs, &mut out);
            }
        }
        out
    }

    fn grow(&self, t: Grow) -> Grown {
        let f1 = (t.f0 + self.part).min(self.binned.len());
        let small = match t.small {
            Small::Built(part) => part,
            Small::Rows(buf, lo, hi) => {
                let mut part = self.histogram((buf, lo, hi), (t.f0, f1));
                if self.const_hess {
                    part.iter_mut().for_each(|e| e[1] = e[2]);
                }
                part
            }
        };
        let mut large = t.parent.unwrap_or_default();
        if t.nodes[1].is_some() {
            for (a, b) in large.iter_mut().zip(&small) {
                a[0] -= b[0];
                a[1] -= b[1];
                a[2] -= b[2];
            }
        }
        let find = |part: &HistPart, node: &Option<Node>| {
            let node = node.as_ref()?;
            let cons = NodeCons {
                lo: node.bounds.0,
                hi: node.bounds.1,
                allowed: node.allowed.as_deref().map(Vec::as_slice),
            };
            let [g, h, n] = node.sums;
            best_split(part, self.nbins, g, h, n, self.gp, &cons, t.f0..f1)
        };
        let best = [find(&small, &t.nodes[0]), find(&large, &t.nodes[1])];
        [(small, best[0]), (large, best[1])]
    }

    fn work(&self, t: Task) -> Out {
        let sh = self.shared;
        match t {
            Task::Hist {
                buf,
                lo,
                hi,
                f0,
                f1,
            } => Out::Hist(self.histogram((buf, lo, hi), (f0, f1))),
            Task::Grow(t) => Out::Grow(Box::new(self.grow(*t))),
            Task::Count { buf, lo, hi, split } => Out::Count(count_left(
                &sh.rows[buf][lo..hi],
                &self.binned[split.feature],
                &split,
            )),
            Task::Scatter {
                buf,
                lo,
                hi,
                split,
                wl,
                wr,
            } => {
                scatter(
                    &sh.rows[buf][lo..hi],
                    &sh.rows[1 - buf],
                    &self.binned[split.feature],
                    &split,
                    wl,
                    wr,
                );
                Out::Done
            }
            Task::Iota { r0, r1 } => {
                for (i, a) in sh.rows[0][r0..r1].iter().enumerate() {
                    a.store((r0 + i) as u32, Relaxed);
                }
                Out::Done
            }
            Task::AddLeaf { buf, lo, hi, v, c } => {
                let k = self.k;
                for r in &sh.rows[buf][lo..hi] {
                    let a = &sh.fs[r.load(Relaxed) as usize * k + c];
                    st(a, ld(a) + v);
                }
                Out::Done
            }
            Task::Grad { r0, r1, c } => {
                let k = self.k;
                for i in r0..r1 {
                    if self.classifier {
                        let (yi, p) = if k == 1 {
                            (
                                self.enc[i] as f64,
                                dsml_numerical::special::sigmoid(ld(&sh.fs[i])),
                            )
                        } else {
                            (f64::from(self.enc[i] == c), ld(&sh.prob[i * k + c]))
                        };
                        st(&sh.g[i], p - yi);
                        st(&sh.h[i], (p * (1.0 - p)).max(1e-16));
                    } else {
                        let (g, h) = self.loss.grad(self.y[i], ld(&sh.fs[i]));
                        st(&sh.g[i], g);
                        if !self.const_hess {
                            st(&sh.h[i], h);
                        }
                    }
                }
                Out::Done
            }
            Task::Quantize { r0, r1, seed } => {
                let (sg, sh_) = (ld(&sh.qscale[0]), ld(&sh.qscale[1]));
                for i in r0..r1 {
                    // stateless per-row uniform from a 64-bit mix, so results do not
                    // depend on the task split
                    let mut z = seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    z ^= z >> 31;
                    let u1 = (z >> 11) as f64 / (1u64 << 53) as f64;
                    let u2 = ((z & 0x7ff) as f64 + 0.5) / 2048.0;
                    let gq = (ld(&sh.g[i]) / sg + u1).floor().clamp(-127.0, 127.0) as i64;
                    let hq = if self.const_hess {
                        0
                    } else {
                        (ld(&sh.h[i]) / sh_ + u2).floor().clamp(0.0, 255.0) as u64
                    };
                    st_u(&sh.q[i], ((gq << QG_SHIFT) as u64) | (hq << QH_SHIFT) | 1);
                }
                Out::Done
            }
            Task::RankGrad { g0, g1 } => {
                let (mut f, mut g, mut h) = (vec![], vec![], vec![]);
                for q in g0..g1 {
                    let (a, b) = (self.groups[q], self.groups[q + 1]);
                    f.clear();
                    f.extend(sh.fs[a..b].iter().map(ld));
                    g.resize(b - a, 0.0);
                    h.resize(b - a, 0.0);
                    lambdarank_group(&self.y[a..b], &f, &mut g, &mut h);
                    for (j, i) in (a..b).enumerate() {
                        st(&sh.g[i], g[j]);
                        st(&sh.h[i], h[j]);
                    }
                }
                Out::Done
            }
            Task::Softmax { r0, r1 } => {
                let k = self.k;
                let mut row = vec![0.0; k];
                for i in r0..r1 {
                    for (c, v) in row.iter_mut().enumerate() {
                        *v = ld(&sh.fs[i * k + c]);
                    }
                    dsml_numerical::special::softmax_inplace(&mut row);
                    for (c, &v) in row.iter().enumerate() {
                        st(&sh.prob[i * k + c], v);
                    }
                }
                Out::Done
            }
            Task::Predict { c, r0, r1, tree } => {
                let k = self.k;
                for i in r0..r1 {
                    let a = &sh.fs[i * k + c];
                    st(a, ld(a) + tree.predict_cols(self.binned, i));
                }
                Out::Done
            }
        }
    }
}

/// How to share out the histogram of `n` rows: (row blocks, feature groups). Every row block
/// yields a full histogram that is merged serially, so wide data is split by features first (groups
/// of at least `FEATURES_PER_TASK`) and only then by rows; narrow data mostly by rows.
fn hist_blocks(pool: &Pool<'_, Task, Out>, n: usize, d: usize) -> (usize, usize) {
    const FEATURES_PER_TASK: usize = 16;
    let tasks_wanted = (2 * pool.threads()).min((n * d / WORK_PER_TASK).max(1));
    let groups = (d / FEATURES_PER_TASK).clamp(1, tasks_wanted);
    let blocks = (tasks_wanted / groups).clamp(1, n.div_ceil(HCHUNK).max(1));
    (blocks, groups)
}

/// Histogram updates worth one task: smaller tasks cost more in dispatch than they save.
const WORK_PER_TASK: usize = 1 << 15;

/// Build the histogram of `rows[lo..hi]`. Rows are cut into fixed-size blocks whose
/// partial histograms are summed in block order, and blocks are split further by
/// feature when there are fewer blocks than threads. Per-feature sums depend only on
/// the block boundaries, so the result does not depend on the thread count. With a
/// constant hessian (squared error) the hessian sum is the count.
fn build_hist(
    pool: &Pool<'_, Task, Out>,
    ctx: &Ctx<'_>,
    buf: usize,
    lo: usize,
    hi: usize,
    red: &mut Reducer<'_>,
    be: &mut Backend<'_>,
) -> Hist {
    let d = ctx.binned.len();
    let n = hi - lo;
    if be.dev.is_some() {
        let rows: Vec<u32> = ctx.shared.rows[buf][lo..hi]
            .iter()
            .map(|a| a.load(Relaxed))
            .collect();
        if let Some(sums) = be.call(|b| b.histogram(&rows)) {
            if sums.len() == d * SLOTS {
                let (sg, sh) = (ld(&ctx.shared.qscale[0]), ld(&ctx.shared.qscale[1]));
                let mut hist: HistPart = sums
                    .iter()
                    .map(|e| [e[0] as f64 * sg, e[1] as f64 * sh, e[2] as f64])
                    .collect();
                if ctx.const_hess {
                    for e in &mut hist {
                        e[1] = e[2];
                    }
                }
                return ctx.cut(&hist);
            }
            be.error = Some(format!(
                "backend returned {} histogram entries, expected {}",
                sums.len(),
                d * SLOTS
            ));
            be.dev = None;
        }
    }
    let (n_blocks, groups) = hist_blocks(pool, n, d);
    let rows_per = n.div_ceil(n_blocks).max(1);
    let per = d.div_ceil(groups).max(1);
    let mut tasks = Vec::with_capacity(n_blocks * groups);
    for b in 0..n_blocks {
        let (a, z) = (
            (lo + b * rows_per).min(hi),
            (lo + (b + 1) * rows_per).min(hi),
        );
        for f0 in (0..d).step_by(per) {
            tasks.push(Task::Hist {
                buf,
                lo: a,
                hi: z,
                f0,
                f1: (f0 + per).min(d),
            });
        }
    }
    let n_groups = d.div_ceil(per);
    let mut outs = pool.run(tasks).into_iter();
    let mut hist: Option<HistPart> = None;
    for _ in 0..n_blocks {
        let mut data = Vec::with_capacity(d * SLOTS);
        for _ in 0..n_groups {
            match outs.next() {
                Some(Out::Hist(v)) => data.extend_from_slice(&v),
                _ => unreachable!("histogram task returns a histogram"),
            }
        }
        match &mut hist {
            None => hist = Some(data),
            Some(acc) => {
                for (a, b) in acc.iter_mut().zip(&data) {
                    a[0] += b[0];
                    a[1] += b[1];
                    a[2] += b[2];
                }
            }
        }
    }
    let mut hist = hist.unwrap_or_else(|| vec![[0.0; 3]; d * SLOTS]);
    if let Some(r) = red.as_deref_mut() {
        // data-parallel fit: sum this histogram over every worker's shard
        let mut flat: Vec<f64> = hist.iter().flatten().copied().collect();
        r.all_reduce_sum(&mut flat);
        for (e, v) in hist.iter_mut().zip(flat.chunks_exact(3)) {
            e.copy_from_slice(v);
        }
    }
    if ctx.const_hess {
        for e in &mut hist {
            e[1] = e[2];
        }
    }
    ctx.cut(&hist)
}

/// Rows per partition task; ranges below `2 * PART_BLOCK` are partitioned inline.
const PART_BLOCK: usize = 1 << 14;

/// Stable partition of `rows[buf][start..end]` into the same range of the other
/// buffer; returns the split point. Blocks count their left rows in parallel, then
/// scatter in parallel to their prefix-sum offsets.
fn split_rows(
    pool: &Pool<'_, Task, Out>,
    ctx: &Ctx<'_>,
    buf: usize,
    start: usize,
    end: usize,
    s: &SplitInfo,
) -> usize {
    let (src, dst) = (&ctx.shared.rows[buf], &ctx.shared.rows[1 - buf]);
    let col = &ctx.binned[s.feature];
    if end - start < 2 * PART_BLOCK || pool.threads() == 1 {
        let mid = start + count_left(&src[start..end], col, s);
        scatter(&src[start..end], dst, col, s, start, mid);
        return mid;
    }
    let blocks: Vec<(usize, usize)> = (start..end)
        .step_by(PART_BLOCK)
        .map(|lo| (lo, (lo + PART_BLOCK).min(end)))
        .collect();
    let counts: Vec<usize> = pool
        .run(
            blocks
                .iter()
                .map(|&(lo, hi)| Task::Count {
                    buf,
                    lo,
                    hi,
                    split: *s,
                })
                .collect(),
        )
        .into_iter()
        .map(|o| match o {
            Out::Count(c) => c,
            _ => unreachable!("count task returns a count"),
        })
        .collect();
    let mid = start + counts.iter().sum::<usize>();
    let (mut wl, mut wr) = (start, mid);
    let mut tasks = Vec::with_capacity(blocks.len());
    for (&(lo, hi), &nl) in blocks.iter().zip(&counts) {
        tasks.push(Task::Scatter {
            buf,
            lo,
            hi,
            split: *s,
            wl,
            wr,
        });
        wl += nl;
        wr += hi - lo - nl;
    }
    pool.run(tasks);
    mid
}

/// Grow one tree leaf-wise over `rows[0][..n_rows]`. Returns the tree and, for every
/// final leaf, its row range `(buffer, start, end)` and value — used to update the
/// training scores in O(n) without traversing the tree.
fn grow_tree(
    pool: &Pool<'_, Task, Out>,
    ctx: &Ctx<'_>,
    n_rows: usize,
    p: &GrowParams,
    red: &mut Reducer<'_>,
    be: &mut Backend<'_>,
) -> (HTree, Vec<(usize, usize, usize, usize, f64)>) {
    struct Leaf {
        node: usize,
        /// Row buffer holding this leaf's rows.
        buf: usize,
        start: usize,
        end: usize,
        /// Rows in the leaf over all workers (= `end - start` for a local fit).
        count: f64,
        hist: Hist,
        g: f64,
        h: f64,
        depth: usize,
        split: Option<SplitInfo>,
        /// Monotonic-constraint bounds on the unscaled leaf value.
        lo: f64,
        hi: f64,
        /// Interaction groups still usable below this leaf, and the features they allow.
        active: Option<Vec<bool>>,
        allowed: Option<Arc<Vec<bool>>>,
    }
    let raw_value = |gs: f64, hs: f64, lo: f64, hi: f64| (-gs / (hs + p.l2)).clamp(lo, hi);
    let leaf_value = |gs: f64, hs: f64, lo: f64, hi: f64| p.lr * raw_value(gs, hs, lo, hi);
    let allowed_of = |active: &[bool]| {
        let mut a = vec![false; ctx.nbins.len()];
        for (grp, _) in p.groups.iter().zip(active).filter(|(_, &on)| on) {
            for &f in grp {
                a[f] = true;
            }
        }
        a
    };
    let node_of = |l: &Leaf| Node {
        sums: [l.g, l.h, l.count],
        bounds: (l.lo, l.hi),
        allowed: l.allowed.clone(),
    };
    // Histograms and best splits of two sibling leaves, one task per histogram part. The splits
    // are reduced in feature order, so ties resolve as in one pass over the features.
    let grow = |parent: Hist,
                small: Small<Hist>,
                nodes: [Option<Node>; 2]|
     -> [(Hist, Option<SplitInfo>); 2] {
        let mut parents = parent.parts.into_iter();
        let mut small = match small {
            Small::Built(h) => Small::Built(h.parts.into_iter()),
            Small::Rows(buf, lo, hi) => Small::Rows(buf, lo, hi),
        };
        let tasks = (0..ctx.nbins.len())
            .step_by(ctx.part)
            .map(|f0| {
                Task::Grow(Box::new(Grow {
                    f0,
                    small: match &mut small {
                        Small::Built(parts) => {
                            Small::Built(parts.next().expect("one part per task"))
                        }
                        Small::Rows(buf, lo, hi) => Small::Rows(*buf, *lo, *hi),
                    },
                    parent: parents.next(),
                    nodes: nodes.clone(),
                }))
            })
            .collect();
        let mut out = [(Hist::none(), None), (Hist::none(), None)];
        for o in pool.run(tasks) {
            let Out::Grow(parts) = o else {
                unreachable!("grow task returns histogram parts")
            };
            for ((hist, best), (part, split)) in out.iter_mut().zip(*parts) {
                hist.parts.push(part);
                if let Some(s) = split {
                    if best.as_ref().map_or(true, |b: &SplitInfo| s.gain > b.gain) {
                        *best = Some(s);
                    }
                }
            }
        }
        out
    };
    let new_leaf = |value: f64| HNode {
        feature: 0,
        bin_threshold: 0,
        missing_left: false,
        left: 0,
        right: 0,
        value,
        leaf: true,
        cat_left: vec![],
    };
    // histograms of many rows are shared out by rows first; so are those of other machines and
    // devices
    let whole = |n: usize, red: &Reducer<'_>, be: &Backend<'_>| {
        red.is_some() || be.dev.is_some() || hist_blocks(pool, n, ctx.nbins.len()).0 > 1
    };
    let hist = if whole(n_rows, red, be) {
        build_hist(pool, ctx, 0, 0, n_rows, red, be)
    } else {
        let [(hist, _), _] = grow(Hist::none(), Small::Rows(0, 0, n_rows), [None, None]);
        hist
    };
    // root sums from the first feature's histogram (every row lands in one slot)
    let (gt, ht, nt) = hist
        .first_feature()
        .iter()
        .fold((0.0, 0.0, 0.0), |(a, b, c), e| {
            (a + e[0], b + e[1], c + e[2])
        });
    let mut tree = HTree {
        nodes: vec![new_leaf(leaf_value(
            gt,
            ht,
            f64::NEG_INFINITY,
            f64::INFINITY,
        ))],
    };
    let can_split = |l: &Leaf| {
        p.max_depth.map(|m| l.depth < m).unwrap_or(true)
            && l.count >= 2.0 * p.min_samples_leaf as f64
    };
    let mut root = Leaf {
        node: 0,
        buf: 0,
        start: 0,
        end: n_rows,
        count: nt,
        hist: Hist::none(),
        g: gt,
        h: ht,
        depth: 0,
        split: None,
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
        active: None,
        allowed: None,
    };
    if !p.groups.is_empty() {
        let active = vec![true; p.groups.len()];
        root.allowed = Some(Arc::new(allowed_of(&active)));
        root.active = Some(active);
    }
    if can_split(&root) {
        let nodes = [Some(node_of(&root)), None];
        let [(hist, split), _] = grow(Hist::none(), Small::Built(hist), nodes);
        (root.hist, root.split) = (hist, split);
    }
    let mut leaves = vec![root];
    let mut n_leaves = 1;
    while n_leaves < p.max_leaf_nodes {
        // best-first: expand the leaf with the largest gain
        let Some(pos) = leaves
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.split.map(|s| (i, s.gain)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
        else {
            break;
        };
        let leaf = leaves.swap_remove(pos);
        let s = leaf.split.expect("has split");
        let mid = split_rows(pool, ctx, leaf.buf, leaf.start, leaf.end, &s);
        let cbuf = 1 - leaf.buf;
        let (lg, lh) = (s.gl, s.hl);
        let (rg, rh) = (leaf.g - lg, leaf.h - lh);
        let (lr, rr) = ((leaf.start, mid), (mid, leaf.end));
        let (ln_count, rn_count) = (s.nl, leaf.count - s.nl);
        // decided on global counts so every worker builds the same child's histogram
        let left_small = ln_count <= rn_count;
        let small = if left_small { lr } else { rr };
        // monotonic constraint: children's values stay on their side of the midpoint
        let ((llo, lhi), (rlo, rhi)) = match p.monotonic.get(s.feature).copied().unwrap_or(0) {
            m if m != 0 && s.cat.is_none() => {
                let mid = (raw_value(lg, lh, leaf.lo, leaf.hi)
                    + raw_value(rg, rh, leaf.lo, leaf.hi))
                    / 2.0;
                if m > 0 {
                    ((leaf.lo, mid), (mid, leaf.hi))
                } else {
                    ((mid, leaf.hi), (leaf.lo, mid))
                }
            }
            _ => ((leaf.lo, leaf.hi), (leaf.lo, leaf.hi)),
        };
        // interaction constraints: keep only the groups that contain the split feature
        let child_active = leaf.active.as_ref().map(|a| {
            a.iter()
                .zip(&p.groups)
                .map(|(&on, grp)| on && grp.contains(&s.feature))
                .collect::<Vec<bool>>()
        });
        let child_allowed = child_active.as_deref().map(|a| Arc::new(allowed_of(a)));
        let ln = tree.nodes.len();
        tree.nodes.push(new_leaf(leaf_value(lg, lh, llo, lhi)));
        tree.nodes.push(new_leaf(leaf_value(rg, rh, rlo, rhi)));
        let nd = &mut tree.nodes[leaf.node];
        nd.leaf = false;
        nd.feature = s.feature;
        nd.bin_threshold = s.bin as u16;
        nd.missing_left = s.missing_left;
        nd.cat_left = s.cat.map(|w| w.to_vec()).unwrap_or_default();
        nd.left = ln;
        nd.right = ln + 1;
        n_leaves += 1;
        let child = |node, (start, end), count, g, h, (lo, hi)| Leaf {
            node,
            buf: cbuf,
            start,
            end,
            count,
            hist: Hist::none(),
            g,
            h,
            depth: leaf.depth + 1,
            split: None,
            lo,
            hi,
            active: child_active.clone(),
            allowed: child_allowed.clone(),
        };
        let mut children = [
            child(ln, lr, ln_count, lg, lh, (llo, lhi)),
            child(ln + 1, rr, rn_count, rg, rh, (rlo, rhi)),
        ];
        // the smaller child's histogram is built from its rows, the larger one's is the rest of
        // the parent's; neither is needed for leaves that stay leaves
        if !left_small {
            children.swap(0, 1);
        }
        let last = n_leaves >= p.max_leaf_nodes;
        let nodes = [0, 1].map(|i| {
            let l = &children[i];
            (!last && can_split(l)).then(|| node_of(l))
        });
        if nodes.iter().any(Option::is_some) {
            let small = if whole(small.1 - small.0, red, be) {
                Small::Built(build_hist(pool, ctx, cbuf, small.0, small.1, red, be))
            } else {
                Small::Rows(cbuf, small.0, small.1)
            };
            for (l, (hist, split)) in children.iter_mut().zip(grow(leaf.hist, small, nodes)) {
                (l.hist, l.split) = (hist, split);
            }
        }
        if !left_small {
            children.swap(0, 1);
        }
        leaves.extend(children);
    }
    ctx.recycle(leaves.iter_mut().flat_map(|l| l.hist.parts.drain(..)));
    let ranges = leaves
        .iter()
        .map(|l| (l.node, l.buf, l.start, l.end, tree.nodes[l.node].value))
        .collect();
    (tree, ranges)
}

fn binner_ref_is_cat(b: &Option<Binner>, f: usize) -> bool {
    b.as_ref().is_some_and(|b| b.is_categorical(f))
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
            /// Fraction of rows sampled (without replacement) for each tree; 1 = all.
            #[state(default)]
            pub subsample: f64,
            /// Gradient-based one-side sampling (LightGBM): keep the 20 % of rows with
            /// the largest |gradient|, sample 10 % of the rest and up-weight them.
            #[state(default)]
            pub goss: bool,
            /// Objective. Classifiers: `log_loss`. Regressors: `squared_error` (default),
            /// `absolute_error`, `quantile` (see `quantile`), `poisson`, `gamma`,
            /// `tweedie` (see `tweedie_power`) or `lambdarank` (with
            /// [`fit_ranking`](Self::fit_ranking)). Empty means the default.
            #[state(default)]
            pub loss: String,
            /// Target quantile for `loss = "quantile"`.
            #[state(default)]
            pub quantile: f64,
            /// Tweedie variance power in (1, 2) for `loss = "tweedie"`.
            #[state(default)]
            pub tweedie_power: f64,
            /// Per feature: +1 (prediction non-decreasing in it), -1 (non-increasing) or
            /// 0. Empty means unconstrained. Not for multiclass classification.
            #[state(default)]
            pub monotonic_cst: Vec<i8>,
            /// Groups of features allowed to interact: a branch only splits on features
            /// sharing a group with every feature above it. Features in no group form a
            /// group of their own. Empty means unconstrained.
            #[state(default)]
            pub interaction_cst: Vec<Vec<usize>>,
            /// Indices of categorical features, split natively by category subsets.
            /// Their values must be integer codes in `0..max_bins - 1` (NaN = missing);
            /// unseen categories at prediction time follow the missing-value branch.
            #[state(default)]
            pub categorical_features: Vec<usize>,
            /// Build histograms from 8-bit stochastically rounded gradients and
            /// hessians (LightGBM's `use_quantized_grad`): half the histogram memory
            /// and one integer add per update. Split gains and leaf values use the
            /// rescaled sums, which are unbiased.
            #[state(default)]
            pub quantized_grad: bool,
            /// Why the last [`fit_with_backend`](Self::fit_with_backend) fell back to
            /// the CPU part-way, if it did.
            #[state(default)]
            pub backend_error: Option<String>,
            pub binner: Option<Binner>,
            /// iterations × trees-per-iteration
            pub trees: Vec<Vec<HTree>>,
            pub baseline: Vec<f64>,
            classes: Vec<f64>,
            n_features: Option<usize>,
        }
        impl Default for $ty {
            fn default() -> Self {
                $ty { learning_rate: 0.1, max_iter: 100, max_leaf_nodes: 31, max_depth: None, min_samples_leaf: 20, l2_regularization: 0.0, max_bins: 255, early_stopping: false, n_iter_no_change: 10, validation_fraction: 0.1, random_state: Some(0), subsample: 1.0, goss: false, loss: String::new(), quantile: 0.5, tweedie_power: 1.5, monotonic_cst: vec![], interaction_cst: vec![], categorical_features: vec![], quantized_grad: false, backend_error: None, binner: None, trees: vec![], baseline: vec![], classes: vec![], n_features: None }
            }
        }
        hyper_params!($ty, $name; learning_rate: f64, max_iter: usize, max_leaf_nodes: usize, max_depth: opt_usize, min_samples_leaf: usize, l2_regularization: f64, max_bins: usize, early_stopping: bool, n_iter_no_change: usize, validation_fraction: f64, random_state: opt_u64, subsample: f64, goss: bool, loss: string, quantile: f64, tweedie_power: f64, quantized_grad: bool);
        impl $ty {
            fn check_params(&self) -> Result<f64> {
                if self.max_bins < 2 || self.max_bins > 255 {
                    return Err(DsmlError::param("max_bins", "must be in [2, 255]"));
                }
                let subsample = if self.subsample == 0.0 { 1.0 } else { self.subsample };
                if !(subsample > 0.0 && subsample <= 1.0) {
                    return Err(DsmlError::param("subsample", "must be in (0, 1]"));
                }
                if self.goss && subsample < 1.0 {
                    return Err(DsmlError::param("goss", "use either goss or subsample < 1, not both"));
                }
                Ok(subsample)
            }

            fn loss_fn(&self) -> Result<Loss> {
                Loss::parse(&self.loss, self.quantile, self.tweedie_power, $classifier)
            }

            /// Categorical-feature mask for `d` features.
            fn cat_mask(&self, d: usize) -> Result<Vec<bool>> {
                let mut m = vec![false; d];
                for &f in &self.categorical_features {
                    if f >= d {
                        return Err(DsmlError::param("categorical_features", format!("feature {f} out of range for {d} features")));
                    }
                    m[f] = true;
                }
                Ok(m)
            }

            /// Validated (monotonic, interaction groups) for `d` features and `k` outputs.
            fn constraints(&self, d: usize, k: usize, categorical: &[bool], loss: Loss) -> Result<(Vec<i8>, Vec<Vec<usize>>)> {
                let mono = self.monotonic_cst.clone();
                if !mono.is_empty() {
                    if mono.len() != d {
                        return Err(DsmlError::param("monotonic_cst", format!("needs one entry per feature ({d})")));
                    }
                    if mono.iter().any(|&m| !(-1..=1).contains(&m)) {
                        return Err(DsmlError::param("monotonic_cst", "entries must be -1, 0 or 1"));
                    }
                    if k > 1 && mono.iter().any(|&m| m != 0) {
                        return Err(DsmlError::unsupported("monotonic_cst is not supported for multiclass classification"));
                    }
                    if mono.iter().zip(categorical).any(|(&m, &c)| m != 0 && c) {
                        return Err(DsmlError::param("monotonic_cst", "categorical features cannot be monotonic"));
                    }
                    if loss.renew_quantile().is_some() && mono.iter().any(|&m| m != 0) {
                        return Err(DsmlError::unsupported("monotonic_cst is not supported with absolute_error / quantile loss"));
                    }
                }
                let mut groups = Vec::new();
                if !self.interaction_cst.is_empty() {
                    let mut listed = vec![false; d];
                    for grp in &self.interaction_cst {
                        if let Some(&f) = grp.iter().find(|&&f| f >= d) {
                            return Err(DsmlError::param("interaction_cst", format!("feature {f} out of range for {d} features")));
                        }
                        for &f in grp {
                            listed[f] = true;
                        }
                        groups.push(grp.clone());
                    }
                    groups.extend((0..d).filter(|&f| !listed[f]).map(|f| vec![f]));
                }
                Ok((mono, groups))
            }

            /// Learning to rank (LambdaMART, NDCG): rows of `x` come in query groups of
            /// `group_sizes` consecutive rows; `y` holds integer relevance labels (0..=31).
            /// Needs `loss = "lambdarank"`; `predict` then returns ranking scores.
            pub fn fit_ranking(&mut self, x: &Matrix, y: &[f64], group_sizes: &[usize]) -> Result<()> {
                if $classifier || self.loss_fn()? != Loss::LambdaRank {
                    return Err(DsmlError::param("loss", "fit_ranking needs a regressor with loss = \"lambdarank\""));
                }
                check_xy_allow_nan(x, y)?;
                self.check_params()?;
                if self.early_stopping {
                    return Err(DsmlError::unsupported("early stopping is not supported for ranking"));
                }
                if group_sizes.iter().sum::<usize>() != x.nrows() || group_sizes.contains(&0) {
                    return Err(DsmlError::invalid("group_sizes must be positive and sum to the number of rows"));
                }
                let mut groups = vec![0];
                for &g in group_sizes {
                    groups.push(groups[groups.len() - 1] + g);
                }
                let binner = Binner::fit_categorical(x, self.max_bins, &self.cat_mask(x.ncols())?)?;
                let prep = Prepared {
                    binned: binner.transform(x),
                    y: y.to_vec(),
                    enc: vec![],
                    binned_v: vec![],
                    yv: vec![],
                    cv: vec![],
                    classes: vec![],
                    n_features: x.ncols(),
                    binner,
                    groups,
                    bundling: None,
                };
                self.train(prep, None, Backend::none())
            }

            /// Sorted (train, validation) row indices: a random `validation_fraction`
            /// is held out when early stopping is on.
            fn validation_split(&self, n_all: usize) -> (Vec<usize>, Vec<usize>) {
                if self.early_stopping && n_all > 20 {
                    let mut rng = Rng::from_option(self.random_state);
                    let p = rng.permutation(n_all);
                    let nv = ((self.validation_fraction * n_all as f64) as usize).clamp(1, n_all - 1);
                    let (mut a, mut b) = (p[nv..].to_vec(), p[..nv].to_vec());
                    a.sort_unstable();
                    b.sort_unstable();
                    (a, b)
                } else {
                    ((0..n_all).collect(), vec![])
                }
            }

            /// Out-of-core fit: train on data too large to hold as `f64`.
            ///
            /// `open` must return an iterator over the same `(X, y)` chunks every time it
            /// is called (e.g. by re-opening a Parquet row-group or CSV chunk reader); it
            /// is called twice. The first pass reservoir-samples up to
            /// 200 000 rows for the bin edges and collects the targets; the second bins
            /// each chunk as it arrives. Only the binned data is kept: 1 byte per cell
            /// instead of 8, plus a few `f64` buffers per row for the boosting state.
            pub fn fit_stream<F, I>(&mut self, mut open: F) -> Result<()>
            where
                F: FnMut() -> Result<I>,
                I: Iterator<Item = Result<(Matrix, Vec<f64>)>>,
            {
                self.check_params()?;
                let mut rng = Rng::from_option(self.random_state).fork(7);
                let (mut sample, mut y_all) = (Vec::new(), Vec::new());
                let mut d: Option<usize> = None;
                let mut seen = 0usize;
                for chunk in open()? {
                    let (x, y) = chunk?;
                    check_xy_allow_nan(&x, &y)?;
                    let dd = *d.get_or_insert(x.ncols());
                    if x.ncols() != dd {
                        return Err(DsmlError::shape("fit_stream chunk columns", dd, x.ncols()));
                    }
                    for r in 0..x.nrows() {
                        if seen < EDGE_SAMPLE {
                            sample.extend_from_slice(x.row(r));
                        } else {
                            let j = rng.gen_range(seen + 1);
                            if j < EDGE_SAMPLE {
                                sample[j * dd..(j + 1) * dd].copy_from_slice(x.row(r));
                            }
                        }
                        seen += 1;
                    }
                    y_all.extend_from_slice(&y);
                }
                let d = d.ok_or_else(|| DsmlError::invalid("fit_stream: the stream is empty"))?;
                let binner = Binner::fit_categorical(&Matrix::from_vec(sample.len() / d, d, sample)?, self.max_bins, &self.cat_mask(d)?)?;
                let (classes, enc_all) = if $classifier {
                    let c = check_classification_targets(&y_all)?;
                    let e = encode_labels(&y_all, &c)?;
                    (c, e)
                } else {
                    (vec![], vec![])
                };
                let (tr, va) = self.validation_split(seen);
                let mut is_val = vec![false; seen];
                for &i in &va {
                    is_val[i] = true;
                }
                let mut binned: Vec<Vec<u8>> = (0..d).map(|_| Vec::with_capacity(tr.len())).collect();
                let mut binned_v: Vec<Vec<u8>> = (0..d).map(|_| Vec::with_capacity(va.len())).collect();
                let mut row = 0usize;
                for chunk in open()? {
                    let (x, _) = chunk?;
                    if x.ncols() != d || row + x.nrows() > seen {
                        return Err(DsmlError::invalid("fit_stream: the stream changed between passes"));
                    }
                    let mask = &is_val[row..row + x.nrows()];
                    for (f, col) in binner.transform(&x).into_iter().enumerate() {
                        for (&b, &v) in col.iter().zip(mask) {
                            if v { binned_v[f].push(b) } else { binned[f].push(b) }
                        }
                    }
                    row += x.nrows();
                }
                if row != seen {
                    return Err(DsmlError::invalid("fit_stream: the stream changed between passes"));
                }
                let prep = Prepared {
                    binned,
                    y: tr.iter().map(|&i| y_all[i]).collect(),
                    enc: if $classifier { tr.iter().map(|&i| enc_all[i]).collect() } else { vec![] },
                    binned_v,
                    yv: va.iter().map(|&i| y_all[i]).collect(),
                    cv: if $classifier { va.iter().map(|&i| enc_all[i]).collect() } else { vec![] },
                    classes,
                    n_features: d,
                    binner,
                    groups: vec![],
                    bundling: None,
                };
                self.train(prep, None, Backend::none())
            }

            /// Data-parallel fit: call on every worker, each with its own shard of rows.
            ///
            /// All workers must pass the same hyper-parameters, the same `binner` (e.g.
            /// [`Binner::fit`] on a sample, broadcast from one worker) and, for
            /// classifiers, the same sorted `classes`. Histograms, baseline statistics and
            /// early-stopping losses are summed with `reducer` (a ring all-reduce, say), so
            /// every worker grows identical trees while touching only its own rows; the
            /// network traffic per tree node is one histogram (`features × 256 × 3`
            /// values), independent of the number of rows. Row sampling (`subsample`,
            /// `goss`) is not supported here.
            pub fn fit_distributed(
                &mut self,
                binner: Binner,
                x: &Matrix,
                y: &[f64],
                classes: &[f64],
                reducer: &mut dyn HistReducer,
            ) -> Result<()> {
                check_xy_allow_nan(x, y)?;
                self.check_params()?;
                if self.goss || (self.subsample != 0.0 && self.subsample < 1.0) {
                    return Err(DsmlError::unsupported("fit_distributed does not support row sampling"));
                }
                let loss = self.loss_fn()?;
                if loss.renew_quantile().is_some() || loss == Loss::LambdaRank {
                    return Err(DsmlError::unsupported("fit_distributed supports squared_error, poisson, gamma, tweedie and log_loss"));
                }
                if binner.edges.len() != x.ncols() {
                    return Err(DsmlError::shape("fit_distributed binner features", binner.edges.len(), x.ncols()));
                }
                let enc_all = if $classifier {
                    if classes.len() < 2 || !classes.windows(2).all(|w| w[0] < w[1]) {
                        return Err(DsmlError::param("classes", "need at least two sorted, distinct classes"));
                    }
                    encode_labels(y, classes)?
                } else {
                    vec![]
                };
                let (tr, va) = self.validation_split(x.nrows());
                let xt = x.select_rows(&tr);
                let prep = Prepared {
                    binned: binner.transform(&xt),
                    y: tr.iter().map(|&i| y[i]).collect(),
                    enc: tr.iter().filter(|_| $classifier).map(|&i| enc_all[i]).collect(),
                    binned_v: binner.transform(&x.select_rows(&va)),
                    yv: va.iter().map(|&i| y[i]).collect(),
                    cv: va.iter().filter(|_| $classifier).map(|&i| enc_all[i]).collect(),
                    classes: if $classifier { classes.to_vec() } else { vec![] },
                    n_features: x.ncols(),
                    binner,
                    groups: vec![],
                    bundling: None,
                };
                self.train(prep, Some(reducer), Backend::none())
            }

            /// Boosting on prepared (binned) data. With a reducer, statistics are summed
            /// over all workers.
            fn train(&mut self, prep: Prepared, mut red: Reducer<'_>, mut be: Backend<'_>) -> Result<()> {
                let subsample = self.check_params()?;
                let Prepared { binner, binned, y, enc, binned_v, yv, cv, classes, n_features, groups, bundling } = prep;
                let loss = self.loss_fn()?;
                if !$classifier {
                    loss.check_targets(&y)?;
                }
                let mut rng = Rng::from_option(self.random_state).fork(1);
                let n = y.len();
                let nbins: Vec<usize> = match &bundling {
                    Some(bd) => bd.n_bins.clone(),
                    None => (0..binned.len()).map(|f| binner.n_bins(f)).collect(),
                };
                let k = if $classifier { if classes.len() == 2 { 1 } else { classes.len() } } else { 1 };
                // baseline from (global) class counts or target sum
                let mut stats = if $classifier {
                    let mut v = vec![0.0; classes.len() + 1];
                    for &e in &enc {
                        v[e] += 1.0;
                    }
                    v[classes.len()] = n as f64;
                    v
                } else {
                    vec![y.iter().sum::<f64>(), n as f64]
                };
                if let Some(r) = red.as_deref_mut() {
                    r.all_reduce_sum(&mut stats);
                }
                let total = stats[stats.len() - 1];
                if total == 0.0 {
                    return Err(DsmlError::invalid("no training rows"));
                }
                self.baseline = if $classifier {
                    if k == 1 { let p = (stats[1] / total).clamp(1e-6, 1.0 - 1e-6); vec![(p / (1.0 - p)).ln()] } else { (0..k).map(|c| (stats[c] / total).max(1e-6).ln()).collect() }
                } else {
                    vec![match loss {
                        Loss::Squared => stats[0] / total,
                        Loss::Absolute | Loss::Quantile(_) => quantile_select(&mut y.clone(), loss.renew_quantile().unwrap_or(0.5)),
                        Loss::LambdaRank => 0.0,
                        _ => (stats[0] / total).max(1e-12).ln(),
                    }]
                };
                let va_len = yv.len();
                let validating = if red.is_some() { self.early_stopping } else { va_len > 0 };
                self.classes = classes;
                self.binner = Some(binner);
                self.trees.clear();
                self.n_features = Some(n_features);
                let categorical: Vec<bool> = (0..n_features).map(|f| binner_ref_is_cat(&self.binner, f)).collect();
                let (monotonic, igroups) = self.constraints(n_features, k, &categorical, loss)?;
                if bundling.is_some() && (!monotonic.is_empty() || !igroups.is_empty() || categorical.contains(&true)) {
                    return Err(DsmlError::unsupported("sparse input does not support monotonic, interaction or categorical options"));
                }
                let bundling = bundling.map(Arc::new);
                let gp = GrowParams { max_leaf_nodes: self.max_leaf_nodes.max(2), max_depth: self.max_depth, min_samples_leaf: self.min_samples_leaf.max(1), l2: self.l2_regularization.max(0.0) + 1e-12, lr: self.learning_rate, monotonic, categorical, groups: igroups, bundling: bundling.clone() };
                let const_hess = !$classifier && loss.const_hess() && !self.goss;
                let quantized = self.quantized_grad || be.dev.is_some();
                self.backend_error = None;
                if n > u32::MAX as usize {
                    return Err(DsmlError::resource("HistGradientBoosting supports at most 2^32 - 1 training rows per worker"));
                }
                let shared = Shared {
                    rows: [(0..n).map(|i| AtomicU32::new(i as u32)).collect(), (0..n).map(|_| AtomicU32::new(0)).collect()],
                    g: atomics(std::iter::repeat(0.0).take(n)),
                    h: atomics(std::iter::repeat(0.0).take(if const_hess { 0 } else { n })),
                    fs: atomics((0..n * k).map(|j| self.baseline[j % k])),
                    prob: atomics(std::iter::repeat(0.0).take(if $classifier && k > 1 { n * k } else { 0 })),
                    q: (0..if quantized { n } else { 0 }).map(|_| AtomicU64::new(0)).collect(),
                    qscale: [AtomicU64::new(0), AtomicU64::new(0)],
                };
                let d = binned.len();
                let mut rowbins = vec![0u8; n * d];
                for (f, col) in binned.iter().enumerate() {
                    for (i, &b) in col.iter().enumerate() {
                        rowbins[i * d + f] = b;
                    }
                }
                if be.dev.is_some() {
                    be.call(|b| b.load_bins(&rowbins, n, d));
                }
                let ctx = Ctx { binned: &binned, rowbins: &rowbins, nbins: &nbins, shared: &shared, classifier: $classifier, const_hess, k, enc: &enc, y: &y, loss, groups: &groups, quantized, gp: &gp, part: d.div_ceil(default_threads()).max(MIN_PART), spare: Default::default() };
                // ranking: gradient tasks over whole query groups, ~GBLOCK rows each
                let mut rank_tasks = vec![];
                if loss == Loss::LambdaRank {
                    let mut g0 = 0;
                    for q in 1..groups.len() {
                        if groups[q] - groups[g0] >= 16_384 || q == groups.len() - 1 {
                            rank_tasks.push((g0, q));
                            g0 = q;
                        }
                    }
                }
                let mut fv: Vec<f64> = (0..va_len * k).map(|j| self.baseline[j % k]).collect();
                let (mut best, mut since) = (f64::INFINITY, 0usize);
                const GBLOCK: usize = 16_384;
                let blocks = |n: usize| (0..n).step_by(GBLOCK).map(move |r0| (r0, (r0 + GBLOCK).min(n)));
                let (max_iter, n_iter_no_change, goss) = (self.max_iter, self.n_iter_no_change, self.goss);
                let trees = &mut self.trees;
                // One block of rows gives no work to more threads than there are histogram parts;
                // any others would only compete for the tasks.
                let one_block = n <= GBLOCK;
                let threads = if one_block { default_threads().min(d.div_ceil(ctx.part)) } else { default_threads() };
                scoped_pool(threads, |t| ctx.work(t), |pool| {
                    for _ in 0..max_iter {
                        if $classifier && k > 1 {
                            pool.run(blocks(n).map(|(r0, r1)| Task::Softmax { r0, r1 }).collect());
                        }
                        let mut iter_trees = Vec::with_capacity(k);
                        for c in 0..k {
                            if loss == Loss::LambdaRank {
                                pool.run(rank_tasks.iter().map(|&(g0, g1)| Task::RankGrad { g0, g1 }).collect());
                            } else {
                                pool.run(blocks(n).map(|(r0, r1)| Task::Grad { r0, r1, c }).collect());
                            }
                            // row sampling: GOSS or uniform subsample
                            let sample: Option<Vec<usize>> = if goss {
                                let gabs: Vec<f64> = shared.g.iter().map(|a| ld(a).abs()).collect();
                                let top = ((GOSS_TOP * n as f64) as usize).clamp(1, n);
                                let mut order: Vec<usize> = (0..n).collect();
                                if top < n {
                                    order.select_nth_unstable_by(top - 1, |&a, &b| gabs[b].total_cmp(&gabs[a]));
                                }
                                let mut rows = order[..top].to_vec();
                                let rest = &order[top..];
                                let m = ((GOSS_OTHER * n as f64) as usize).min(rest.len());
                                if m > 0 {
                                    let amp = (1.0 - GOSS_TOP) / GOSS_OTHER;
                                    for j in rng.sample_without_replacement(rest.len(), m) {
                                        let i = rest[j];
                                        st(&shared.g[i], ld(&shared.g[i]) * amp);
                                        st(&shared.h[i], ld(&shared.h[i]) * amp);
                                        rows.push(i);
                                    }
                                }
                                rows.sort_unstable();
                                Some(rows)
                            } else if subsample < 1.0 {
                                let m = ((subsample * n as f64) as usize).max(1);
                                let mut rows = rng.sample_without_replacement(n, m);
                                rows.sort_unstable();
                                Some(rows)
                            } else {
                                None
                            };
                            if ctx.quantized {
                                // units so the largest |g| maps to 127 and the largest h to 255
                                let gmax = shared.g.iter().map(|a| ld(a).abs()).fold(0.0, f64::max);
                                let hmax = if const_hess { 1.0 } else { shared.h.iter().map(ld).fold(0.0, f64::max) };
                                st(&shared.qscale[0], if gmax > 0.0 { gmax / 127.0 } else { 1.0 });
                                st(&shared.qscale[1], if hmax > 0.0 { hmax / 255.0 } else { 1.0 });
                                let seed = rng.next_u64();
                                pool.run(blocks(n).map(|(r0, r1)| Task::Quantize { r0, r1, seed }).collect());
                                if be.dev.is_some() {
                                    let gh: Vec<u16> = shared.q.iter().map(|a| {
                                        let v = a.load(Relaxed);
                                        let g = ((v as i64) >> QG_SHIFT) as i8 as u8;
                                        let h = ((v >> QH_SHIFT) & QH_MASK).min(255) as u16;
                                        (u16::from(g) << 8) | h
                                    }).collect();
                                    be.call(|b| b.load_gradients(&gh));
                                }
                            }
                            let n_rows = match &sample {
                                Some(rows) => {
                                    for (a, &i) in shared.rows[0].iter().zip(rows) {
                                        a.store(i as u32, Relaxed);
                                    }
                                    rows.len()
                                }
                                None => {
                                    // restore 0..n so the root histogram reads memory in order
                                    pool.run(blocks(n).map(|(r0, r1)| Task::Iota { r0, r1 }).collect());
                                    n
                                }
                            };
                            let (mut t, mut ranges) = grow_tree(pool, &ctx, n_rows, &gp, &mut red, &mut be);
                            if let Some(a) = loss.renew_quantile() {
                                // leaf renewal: each leaf's value becomes the quantile of its residuals
                                let lr = gp.lr;
                                let vals = par_range(ranges.len(), default_threads(), |j| {
                                    let (_, buf, s, e, _) = ranges[j];
                                    let mut r: Vec<f64> = shared.rows[buf][s..e].iter().map(|i| { let i = i.load(Relaxed) as usize; y[i] - ld(&shared.fs[i]) }).collect();
                                    lr * quantile_select(&mut r, a)
                                });
                                for (rg, v) in ranges.iter_mut().zip(vals) {
                                    t.nodes[rg.0].value = v;
                                    rg.4 = v;
                                }
                            }
                            let t = if n_rows < n {
                                // rows outside the sample: traverse the tree on binned columns
                                let ta = Arc::new(t);
                                pool.run(blocks(n).map(|(r0, r1)| Task::Predict { c, r0, r1, tree: Arc::clone(&ta) }).collect());
                                Arc::try_unwrap(ta).unwrap_or_else(|a| (*a).clone())
                            } else {
                                // every row's leaf is known from the leaf row ranges
                                let mut tasks = vec![];
                                for (_, buf, s, e, v) in ranges {
                                    for lo in (s..e).step_by(GBLOCK) {
                                        tasks.push(Task::AddLeaf { buf, lo, hi: (lo + GBLOCK).min(e), v, c });
                                    }
                                }
                                if one_block {
                                    for task in tasks {
                                        ctx.work(task);
                                    }
                                } else {
                                    pool.run(tasks);
                                }
                                t
                            };
                            if validating {
                                for (i, out) in fv.chunks_mut(k).enumerate() {
                                    out[c] += t.predict_cols(&binned_v, i);
                                }
                            }
                            iter_trees.push(t);
                        }
                        trees.push(iter_trees);
                        if validating {
                            let local = if $classifier {
                                fv.chunks(k).zip(&cv).map(|(f, &ci)| if k == 1 { let p = dsml_numerical::special::sigmoid(f[0]).clamp(1e-15, 1.0 - 1e-15); if ci == 1 { -p.ln() } else { -(1.0 - p).ln() } } else { dsml_numerical::special::logsumexp(f) - f[ci] }).sum::<f64>()
                            } else {
                                fv.iter().zip(&yv).map(|(f, y)| loss.loss(*y, *f)).sum::<f64>()
                            };
                            // validation loss over every worker's held-out rows
                            let mut lv = [local, va_len as f64];
                            if let Some(r) = red.as_deref_mut() {
                                r.all_reduce_sum(&mut lv);
                            }
                            let loss = if lv[1] > 0.0 { lv[0] / lv[1] } else { best };
                            if loss < best - 1e-7 {
                                best = loss;
                                since = 0;
                            } else {
                                since += 1;
                                if since >= n_iter_no_change {
                                    let keep = trees.len() - since;
                                    trees.truncate(keep.max(1));
                                    break;
                                }
                            }
                        }
                    }
                });
                self.backend_error = be.error.take();
                if let Some(bd) = &bundling {
                    // trees were grown on bundles: rewrite them on the original features
                    for t in self.trees.iter_mut().flatten() {
                        bd.unbundle(t);
                    }
                }
                Ok(())
            }

            /// Fit on sparse CSR input (implicit entries are 0; NaN is not allowed).
            /// Mutually exclusive features (e.g. one-hot or bag-of-words columns that are
            /// never non-zero together) are bundled into shared columns, so memory and
            /// time scale with the bundles rather than the raw feature count. The fitted
            /// model is the same kind as from [`Estimator::fit`] and predicts dense or
            /// sparse input ([`predict_sparse`](Self::predict_sparse)).
            pub fn fit_sparse(&mut self, x: &CsrMatrix, y: &[f64]) -> Result<()> {
                x.validate()?;
                if y.len() != x.rows {
                    return Err(DsmlError::shape("fit_sparse y", x.rows, y.len()));
                }
                if x.data.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
                    return Err(DsmlError::invalid("fit_sparse: values must be finite"));
                }
                self.check_params()?;
                let loss = self.loss_fn()?;
                if loss == Loss::LambdaRank {
                    return Err(DsmlError::param("loss", "lambdarank needs query groups: use fit_ranking"));
                }
                let (classes, enc_all) = if $classifier {
                    let c = check_classification_targets(y)?;
                    let e = encode_labels(y, &c)?;
                    (c, e)
                } else {
                    (vec![], vec![])
                };
                let (tr, va) = self.validation_split(x.rows);
                let xt = if va.is_empty() { x.to_csc() } else { x.select_rows(&tr).to_csc() };
                let binner = Binner::fit_sparse(&xt, self.max_bins);
                let bundling = Bundling::build(&xt, &binner, self.min_samples_leaf.max(1));
                let prep = Prepared {
                    binned: bundling.encode(&xt, &binner)?,
                    y: tr.iter().map(|&i| y[i]).collect(),
                    enc: if $classifier { tr.iter().map(|&i| enc_all[i]).collect() } else { vec![] },
                    binned_v: if va.is_empty() { vec![] } else { bundling.encode(&x.select_rows(&va).to_csc(), &binner)? },
                    yv: va.iter().map(|&i| y[i]).collect(),
                    cv: if $classifier { va.iter().map(|&i| enc_all[i]).collect() } else { vec![] },
                    classes,
                    n_features: x.cols,
                    binner,
                    groups: vec![],
                    bundling: Some(bundling),
                };
                self.train(prep, None, Backend::none())
            }

            /// Raw scores of sparse rows: each thread keeps one dense scratch row, sets a
            /// row's stored entries, evaluates the forest and clears them again, so the
            /// cost per row is its non-zeros plus the tree traversals.
            fn raw_sparse(&self, x: &CsrMatrix) -> Result<Matrix> {
                x.validate()?;
                if Some(x.cols) != self.n_features {
                    return Err(DsmlError::shape("predict_sparse features", self.n_features.unwrap_or(0), x.cols));
                }
                let b = self.binner.as_ref().ok_or_else(|| DsmlError::not_fitted($name))?;
                let k = self.baseline.len();
                let forest = FlatForest::new(&self.trees, b);
                const BLOCK: usize = 256;
                let threads = if x.rows * self.trees.len().max(1) > 20_000 { default_threads() } else { 1 };
                let blocks = par_range(x.rows.div_ceil(BLOCK), threads, |bi| {
                    let mut row = vec![0.0; x.cols];
                    let mut out = Vec::with_capacity(BLOCK * k);
                    for r in bi * BLOCK..((bi + 1) * BLOCK).min(x.rows) {
                        let (a, z) = (x.indptr[r], x.indptr[r + 1]);
                        for j in a..z {
                            row[x.indices[j]] = x.data[j];
                        }
                        let mut acc = self.baseline.clone();
                        for (t, &root) in forest.roots.iter().enumerate() {
                            acc[t % k] += forest.eval(root, &row);
                        }
                        out.extend_from_slice(&acc);
                        for j in a..z {
                            row[x.indices[j]] = 0.0;
                        }
                    }
                    out
                });
                Matrix::from_vec(x.rows, k, blocks.concat())
            }

            /// [`Estimator::predict`] for sparse CSR input.
            pub fn predict_sparse(&self, x: &CsrMatrix) -> Result<Vec<f64>> {
                let raw = self.raw_sparse(x)?;
                if $classifier {
                    return Ok(proba_to_labels(&self.proba_from_raw(raw), &self.classes));
                }
                let raw = raw.col(0);
                if self.loss_fn()?.log_link() {
                    return Ok(raw.into_iter().map(f64::exp).collect());
                }
                Ok(raw)
            }

            /// [`Estimator::predict_proba`] for sparse CSR input (classifiers).
            pub fn predict_proba_sparse(&self, x: &CsrMatrix) -> Result<Matrix> {
                if !$classifier {
                    return Err(DsmlError::unsupported("regressors have no predict_proba"));
                }
                Ok(self.proba_from_raw(self.raw_sparse(x)?))
            }

            fn proba_from_raw(&self, mut f: Matrix) -> Matrix {
                if f.ncols() == 1 {
                    return Matrix::from_fn(f.nrows(), 2, |r, c| { let p = dsml_numerical::special::sigmoid(f.get(r, 0)); if c == 1 { p } else { 1.0 - p } });
                }
                softmax_rows(&mut f);
                f
            }

            fn fit_impl(&mut self, x_all: &Matrix, y_all: &[f64], be: Backend<'_>) -> Result<()> {
                let (classes, enc_all) = if $classifier { prepare_classification_allow_nan(x_all, y_all)? } else { check_xy_allow_nan(x_all, y_all)?; (vec![], vec![]) };
                self.check_params()?;
                let (tr, va) = self.validation_split(x_all.nrows());
                let x_sel;
                let x: &Matrix = if va.is_empty() { x_all } else { x_sel = x_all.select_rows(&tr); &x_sel };
                if self.loss_fn()? == Loss::LambdaRank {
                    return Err(DsmlError::param("loss", "lambdarank needs query groups: use fit_ranking"));
                }
                let binner = Binner::fit_categorical(x, self.max_bins, &self.cat_mask(x.ncols())?)?;
                let prep = Prepared {
                    binned: binner.transform(x),
                    y: tr.iter().map(|&i| y_all[i]).collect(),
                    enc: if $classifier { tr.iter().map(|&i| enc_all[i]).collect() } else { vec![] },
                    // validation rows are binned once and scored incrementally
                    binned_v: if va.is_empty() { vec![] } else { binner.transform(&x_all.select_rows(&va)) },
                    yv: va.iter().map(|&i| y_all[i]).collect(),
                    cv: if $classifier { va.iter().map(|&i| enc_all[i]).collect() } else { vec![] },
                    classes,
                    n_features: x_all.ncols(),
                    binner,
                    groups: vec![],
                    bundling: None,
                };
                self.train(prep, None, be)
            }

            /// Fit with histograms built by `backend` (e.g. `dsml_gpu::GpuHistBackend`).
            /// Gradients are quantized as with `quantized_grad`. If the backend fails
            /// part-way, training continues on the CPU and
            /// [`backend_error`](Self::backend_error) says why.
            pub fn fit_with_backend(&mut self, x: &Matrix, y: &[f64], backend: &mut dyn HistBackend) -> Result<()> {
                self.fit_impl(x, y, Backend { dev: Some(backend), error: None })
            }

            pub fn new(max_iter: usize, learning_rate: f64) -> Self {
                $ty { max_iter, learning_rate, ..Default::default() }
            }
            pub fn n_iter(&self) -> usize {
                self.trees.len()
            }
            fn raw(&self, x: &Matrix) -> Matrix {
                let b = self.binner.as_ref().expect("fitted");
                let k = self.baseline.len();
                if x.nrows() < FLATTEN_MIN_ROWS {
                    let mut out = Matrix::from_fn(x.nrows(), k, |_, c| self.baseline[c]);
                    for (r, row) in x.rows_iter().enumerate() {
                        for (c, t) in self.trees.iter().flat_map(|it| it.iter().enumerate()) {
                            out[(r, c)] += t.predict_raw(b, row);
                        }
                    }
                    return out;
                }
                let forest = FlatForest::new(&self.trees, b);
                // Row blocks in parallel; inside a block the trees are the outer loop, so a
                // tree's nodes stay in cache across the block. Each row still adds the
                // trees in order, so results equal a row-by-row loop exactly.
                const BLOCK: usize = 64;
                let n = x.nrows();
                let n_blocks = n.div_ceil(BLOCK);
                let work = n * self.trees.len().max(1);
                let threads = if work > 20_000 { default_threads() } else { 1 };
                let blocks = par_range(n_blocks, threads, |bi| {
                    let r0 = bi * BLOCK;
                    let r1 = (r0 + BLOCK).min(n);
                    let mut out: Vec<f64> = (r0..r1).flat_map(|_| self.baseline.iter().copied()).collect();
                    for (t, &root) in forest.roots.iter().enumerate() {
                        let c = t % k;
                        for (j, r) in (r0..r1).enumerate() {
                            out[j * k + c] += forest.eval(root, x.row(r));
                        }
                    }
                    out
                });
                Matrix::from_vec(n, k, blocks.concat()).expect("shape")
            }
        }
        impl Estimator for $ty {
            fn name(&self) -> &'static str {
                $name
            }
            fn fit(&mut self, x_all: &Matrix, y_all: &[f64]) -> Result<()> {
                self.fit_impl(x_all, y_all, Backend::none())
            }
            fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
                check_fitted_predict_allow_nan(x, self.n_features, $name)?;
                if $classifier {
                    return Ok(proba_to_labels(&self.predict_proba(x)?, &self.classes));
                }
                let raw = self.raw(x).col(0);
                if self.loss_fn()?.log_link() {
                    return Ok(raw.into_iter().map(f64::exp).collect());
                }
                Ok(raw)
            }
            fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
                if !$classifier {
                    return Err(DsmlError::unsupported("regressors have no predict_proba"));
                }
                check_fitted_predict_allow_nan(x, self.n_features, $name)?;
                Ok(self.proba_from_raw(self.raw(x)))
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
        // sampling variants keep accuracy
        for (goss, sub) in [(true, 1.0), (false, 0.5)] {
            let mut m = HistGradientBoostingClassifier::new(200, 0.1);
            m.goss = goss;
            m.subsample = sub;
            m.fit(&x.select_rows(&tr), &y[..1500]).unwrap();
            let acc = m.score(&x.select_rows(&te), &y[1500..]).unwrap();
            assert!(acc > 0.88, "goss={goss} subsample={sub}: {acc}");
        }
        let mut bad = HistGradientBoostingRegressor::new(5, 0.1);
        bad.subsample = 1.5;
        assert!(bad.fit(&x, &yr).is_err());
        // out-of-core fit on chunks matches the in-memory fit exactly
        let xs = x.select_rows(&tr);
        let mut mem = HistGradientBoostingClassifier::new(60, 0.1);
        mem.fit(&xs, &y[..1500]).unwrap();
        let mut st = HistGradientBoostingClassifier::new(60, 0.1);
        st.fit_stream(|| {
            Ok((0..1500).step_by(400).map(|a| {
                let idx: Vec<usize> = (a..(a + 400).min(1500)).collect();
                Ok((xs.select_rows(&idx), y[a..(a + 400).min(1500)].to_vec()))
            }))
        })
        .unwrap();
        let xt = x.select_rows(&te);
        assert_eq!(
            mem.predict_proba(&xt).unwrap(),
            st.predict_proba(&xt).unwrap()
        );
        // missing-only feature still predicts
        let xm = Matrix::from_fn(3, 5, |_, _| f64::NAN);
        assert_eq!(c3.predict(&xm).unwrap().len(), 3);
    }

    #[test]
    fn distributed_fit_matches_single_machine() {
        let mut rng = Rng::new(21);
        let x = Matrix::from_fn(6000, 6, |_, _| rng.normal());
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| if r[0] * r[1] + r[2] > 0.2 { 1.0 } else { 0.0 })
            .collect();
        let yr: Vec<f64> = x.rows_iter().map(|r| r[0].sin() + 0.5 * r[3]).collect();
        let binner = Binner::fit(&x, 255);
        let classes = [0.0, 1.0];
        let world = 3;
        let shard = |w: usize| -> Vec<usize> { (w * 2000..(w + 1) * 2000).collect() };
        let members = dsml_distributed::allreduce::ring(world);
        let fitted: Vec<(
            HistGradientBoostingClassifier,
            HistGradientBoostingRegressor,
        )> = std::thread::scope(|s| {
            let handles: Vec<_> = members
                .into_iter()
                .enumerate()
                .map(|(w, m)| {
                    let (x, y, yr, binner) = (&x, &y, &yr, binner.clone());
                    s.spawn(move || {
                        let idx = shard(w);
                        let xs = x.select_rows(&idx);
                        let ys: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
                        let yrs: Vec<f64> = idx.iter().map(|&i| yr[i]).collect();
                        let mut red = |b: &mut [f64]| m.all_reduce_sum(b);
                        let mut c = HistGradientBoostingClassifier::new(40, 0.2);
                        c.early_stopping = true;
                        c.fit_distributed(binner.clone(), &xs, &ys, &classes, &mut red)
                            .unwrap();
                        let mut r = HistGradientBoostingRegressor::new(40, 0.2);
                        r.fit_distributed(binner, &xs, &yrs, &[], &mut red).unwrap();
                        (c, r)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        // every worker holds the same model
        for (c, r) in &fitted[1..] {
            assert_eq!(c.trees, fitted[0].0.trees);
            assert_eq!(r.trees, fitted[0].1.trees);
        }
        let mut single = HistGradientBoostingRegressor::new(40, 0.2);
        single.fit(&x, &yr).unwrap();
        let (pd, ps) = (
            fitted[0].1.predict(&x).unwrap(),
            single.predict(&x).unwrap(),
        );
        let max_diff = pd
            .iter()
            .zip(&ps)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(max_diff < 1e-6, "{max_diff}");
        assert!(fitted[0].0.score(&x, &y).unwrap() > 0.9);
        assert!(fitted[0].0.n_iter() <= 40);
    }

    #[test]
    fn flat_forest_matches_binned_traversal() {
        let mut rng = Rng::new(5);
        let mut x = Matrix::from_fn(3000, 5, |_, _| (rng.normal() * 4.0).round() / 4.0);
        for i in (0..3000).step_by(17) {
            x.set(i, 2, f64::NAN);
        }
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| {
                if r[0] + r[1] * r[2].max(0.0) > 0.0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let mut m = HistGradientBoostingClassifier::new(30, 0.2);
        m.max_bins = 31;
        m.fit(&x, &y).unwrap();
        let b = m.binner.as_ref().unwrap();
        // probe values: training values (on bin edges), NaN and infinities
        let mut probe = x.select_rows(&(0..500).collect::<Vec<_>>());
        probe.set(0, 0, f64::INFINITY);
        probe.set(1, 1, f64::NEG_INFINITY);
        probe.set(2, 3, f64::NAN);
        let raw = m.raw(&probe);
        for r in 0..probe.nrows() {
            let bins: Vec<u8> = probe
                .row(r)
                .iter()
                .enumerate()
                .map(|(j, &v)| b.bin(j, v))
                .collect();
            let want = m
                .trees
                .iter()
                .fold(m.baseline[0], |acc, it| acc + it[0].predict_binned(&bins));
            assert_eq!(raw.get(r, 0), want, "row {r}");
        }
    }

    fn paths(t: &HTree, i: usize, path: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        let n = &t.nodes[i];
        if n.leaf {
            out.push(path.clone());
            return;
        }
        path.push(n.feature);
        paths(t, n.left, path, out);
        paths(t, n.right, path, out);
        path.pop();
    }

    #[test]
    fn monotonic_and_interaction_constraints() {
        let mut rng = Rng::new(3);
        let x = Matrix::from_fn(3000, 4, |_, _| rng.uniform(-2.0, 2.0));
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| r[0] + (3.0 * r[0]).sin() + r[1] * r[2] + 0.3 * rng.normal())
            .collect();
        let mut m = HistGradientBoostingRegressor::new(60, 0.2);
        m.monotonic_cst = vec![1, 0, 0, -1];
        m.interaction_cst = vec![vec![0, 1], vec![2, 3]];
        m.fit(&x, &y).unwrap();
        // non-decreasing in feature 0 for fixed other features
        for r in 0..20 {
            let base = x.row(r).to_vec();
            let grid = Matrix::from_fn(50, 4, |i, j| {
                if j == 0 {
                    -2.0 + 4.0 * i as f64 / 49.0
                } else {
                    base[j]
                }
            });
            let p = m.predict(&grid).unwrap();
            assert!(p.windows(2).all(|w| w[1] >= w[0] - 1e-12), "row {r}: {p:?}");
            let grid3 = Matrix::from_fn(50, 4, |i, j| {
                if j == 3 {
                    -2.0 + 4.0 * i as f64 / 49.0
                } else {
                    base[j]
                }
            });
            let p3 = m.predict(&grid3).unwrap();
            assert!(p3.windows(2).all(|w| w[1] <= w[0] + 1e-12));
        }
        // every root-to-leaf path stays inside one interaction group
        for it in &m.trees {
            let mut out = vec![];
            paths(&it[0], 0, &mut vec![], &mut out);
            for p in out {
                let ok =
                    p.iter().all(|f| [0, 1].contains(f)) || p.iter().all(|f| [2, 3].contains(f));
                assert!(ok, "path {p:?}");
            }
        }
        let bad = HistGradientBoostingRegressor {
            monotonic_cst: vec![1],
            ..Default::default()
        };
        assert!(bad.clone().fit(&x, &y).is_err());
    }

    #[test]
    fn native_categorical_splits() {
        let mut rng = Rng::new(4);
        let n = 4000;
        let mut x = Matrix::from_fn(n, 2, |_, j| {
            if j == 0 {
                rng.gen_range(12) as f64
            } else {
                rng.normal()
            }
        });
        for i in (0..n).step_by(37) {
            x.set(i, 0, f64::NAN);
        }
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| f64::from(u8::from([1.0, 4.0, 7.0, 10.0].contains(&r[0]))))
            .collect();
        // one split per tree: only a category-subset split can isolate {1, 4, 7, 10}
        let mut cat = HistGradientBoostingClassifier::new(20, 0.5);
        cat.max_leaf_nodes = 2;
        cat.categorical_features = vec![0];
        cat.fit(&x, &y).unwrap();
        let mut num = cat.clone();
        num.categorical_features = vec![];
        num.fit(&x, &y).unwrap();
        let acc = |m: &HistGradientBoostingClassifier| {
            m.predict(&x)
                .unwrap()
                .iter()
                .zip(&y)
                .filter(|(a, b)| a == b)
                .count() as f64
                / n as f64
        };
        assert!(acc(&cat) > 0.99, "categorical {}", acc(&cat));
        assert!(
            acc(&num) < acc(&cat) - 0.05,
            "numeric {} vs categorical {}",
            acc(&num),
            acc(&cat)
        );
        // flattened predictor agrees with the binned traversal, unseen categories included
        let mut probe = x.select_rows(&(0..300).collect::<Vec<_>>());
        probe.set(0, 0, 11.5);
        probe.set(1, 0, 40.0);
        probe.set(2, 0, -1.0);
        let b = cat.binner.as_ref().unwrap();
        let raw = cat.raw(&probe);
        for r in 0..probe.nrows() {
            let bins: Vec<u8> = probe
                .row(r)
                .iter()
                .enumerate()
                .map(|(j, &v)| b.bin(j, v))
                .collect();
            let want = cat
                .trees
                .iter()
                .fold(cat.baseline[0], |a, it| a + it[0].predict_binned(&bins));
            assert_eq!(raw.get(r, 0), want, "row {r}");
        }
        // non-integer categories are rejected at fit time
        let mut bad = x.clone();
        bad.set(5, 0, 2.5);
        assert!(cat.clone().fit(&bad, &y).is_err());
    }

    #[test]
    fn quantile_absolute_poisson_losses() {
        let mut rng = Rng::new(6);
        let n = 6000;
        let x = Matrix::from_fn(n, 3, |_, _| rng.uniform(-1.0, 1.0));
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| 2.0 * r[0] + rng.normal() * (1.0 + r[1].abs()))
            .collect();
        for (loss, a) in [
            ("quantile", 0.9),
            ("quantile", 0.2),
            ("absolute_error", 0.5),
        ] {
            let mut m = HistGradientBoostingRegressor::new(80, 0.1);
            m.loss = loss.into();
            m.quantile = a;
            m.fit(&x, &y).unwrap();
            let p = m.predict(&x).unwrap();
            let below = p.iter().zip(&y).filter(|(p, y)| y <= p).count() as f64 / n as f64;
            assert!((below - a).abs() < 0.05, "{loss} {a}: coverage {below}");
        }
        // Poisson: counts with log-mean 0.5 + x0
        let yc: Vec<f64> = x
            .rows_iter()
            .map(|r| {
                let lam = (0.5 + r[0]).exp();
                // Knuth sampling
                let (l, mut k, mut p) = ((-lam).exp(), 0.0, 1.0);
                loop {
                    p *= rng.uniform(0.0, 1.0);
                    if p <= l {
                        break k;
                    }
                    k += 1.0;
                }
            })
            .collect();
        let mut m = HistGradientBoostingRegressor::new(100, 0.1);
        m.loss = "poisson".into();
        m.fit(&x, &yc).unwrap();
        let p = m.predict(&x).unwrap();
        assert!(p.iter().all(|&v| v > 0.0));
        let err: f64 = x
            .rows_iter()
            .zip(&p)
            .map(|(r, &v)| (v.ln() - (0.5 + r[0])).abs())
            .sum::<f64>()
            / n as f64;
        assert!(err < 0.25, "mean |log error| {err}");
        let (mp, my) = (
            p.iter().sum::<f64>() / n as f64,
            yc.iter().sum::<f64>() / n as f64,
        );
        assert!(
            (mp / my - 1.0).abs() < 0.05,
            "mean prediction {mp} vs mean target {my}"
        );
        let mut bad = m.clone();
        assert!(
            bad.fit(&x, &y).is_err(),
            "negative targets must be rejected"
        );
    }

    #[test]
    fn lambdarank_learns_relevance() {
        let mut rng = Rng::new(8);
        let (groups, size) = (200, 20);
        let x = Matrix::from_fn(groups * size, 3, |_, _| rng.normal());
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| (r[0] * 1.5 + 1.5 + 0.3 * r[2]).round().clamp(0.0, 4.0))
            .collect();
        let mut m = HistGradientBoostingRegressor::new(50, 0.1);
        m.loss = "lambdarank".into();
        assert!(m.fit(&x, &y).is_err(), "plain fit needs groups");
        m.fit_ranking(&x, &y, &vec![size; groups]).unwrap();
        let s = m.predict(&x).unwrap();
        let ndcg = |scores: &[f64]| {
            let mut total = 0.0;
            for q in 0..groups {
                let (a, b) = (q * size, (q + 1) * size);
                let mut idx: Vec<usize> = (a..b).collect();
                idx.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
                let dcg: f64 = idx
                    .iter()
                    .take(10)
                    .enumerate()
                    .map(|(r, &i)| (y[i].exp2() - 1.0) / ((r + 2) as f64).log2())
                    .sum();
                let mut ideal: Vec<f64> = y[a..b].to_vec();
                ideal.sort_by(|p, q| q.total_cmp(p));
                let best: f64 = ideal
                    .iter()
                    .take(10)
                    .enumerate()
                    .map(|(r, &l)| (l.exp2() - 1.0) / ((r + 2) as f64).log2())
                    .sum();
                total += if best > 0.0 { dcg / best } else { 1.0 };
            }
            total / groups as f64
        };
        let random: Vec<f64> = (0..y.len()).map(|_| rng.normal()).collect();
        let (got, base) = (ndcg(&s), ndcg(&random));
        assert!(
            got > 0.95 && got > base + 0.2,
            "ndcg {got} vs random {base}"
        );
    }

    #[test]
    fn quantized_gradients_match_exact_accuracy() {
        let mut rng = Rng::new(9);
        let x = Matrix::from_fn(5000, 6, |_, _| rng.normal());
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| f64::from(u8::from(r[0] + r[1] * r[2] + 0.3 * rng.normal() > 0.0)))
            .collect();
        let yr: Vec<f64> = x
            .rows_iter()
            .map(|r| r[0] * 2.0 + r[1].sin() + 0.1 * rng.normal())
            .collect();
        let (tr, te): (Vec<usize>, Vec<usize>) = ((0..4000).collect(), (4000..5000).collect());
        let (xtr, xte) = (x.select_rows(&tr), x.select_rows(&te));
        let mut acc = vec![];
        let mut r2 = vec![];
        for q in [false, true] {
            let mut c = HistGradientBoostingClassifier::new(100, 0.1);
            c.quantized_grad = q;
            c.fit(&xtr, &y[..4000]).unwrap();
            let p = c.predict(&xte).unwrap();
            acc.push(p.iter().zip(&y[4000..]).filter(|(a, b)| a == b).count() as f64 / 1000.0);
            let mut m = HistGradientBoostingRegressor::new(100, 0.1);
            m.quantized_grad = q;
            m.fit(&xtr, &yr[..4000]).unwrap();
            let p = m.predict(&xte).unwrap();
            let mean = yr[4000..].iter().sum::<f64>() / 1000.0;
            let (ss, st) = p
                .iter()
                .zip(&yr[4000..])
                .fold((0.0, 0.0), |(a, b), (p, y)| {
                    (a + (p - y) * (p - y), b + (y - mean) * (y - mean))
                });
            r2.push(1.0 - ss / st);
        }
        assert!(
            acc[1] > acc[0] - 0.02,
            "accuracy exact {} quantized {}",
            acc[0],
            acc[1]
        );
        assert!(
            r2[1] > r2[0] - 0.01,
            "r2 exact {} quantized {}",
            r2[0],
            r2[1]
        );
    }

    #[test]
    fn bundling_scales_past_open_bundle_limit_and_prefilters() {
        // 40,000 binary features, each active in 1-30 random rows of 2,000: far more
        // than MAX_OPEN_BUNDLES bundles can hold, so slots must be reused.
        let (n, d) = (2000, 40_000);
        let mut rng = Rng::new(5);
        let mut coo = dsml_core::CooMatrix::new(n, d);
        let mut nnz = vec![0usize; d];
        for (f, c) in nnz.iter_mut().enumerate() {
            let k = 1 + rng.gen_range(30);
            let mut rows: Vec<usize> = (0..k).map(|_| rng.gen_range(n)).collect();
            rows.sort_unstable();
            rows.dedup();
            *c = rows.len();
            for r in rows {
                coo.push(r, f, 1.0).unwrap();
            }
        }
        let csc = coo.to_csr().to_csc();
        let binner = Binner::fit_sparse(&csc, 255);
        let all = Bundling::build(&csc, &binner, 1);
        let placed: usize = all.members.iter().map(Vec::len).sum();
        assert_eq!(placed, d, "every feature is bundled");
        // at least total-actives / rows bundles are needed (one active row per row and bundle)
        let floor = nnz.iter().sum::<usize>().div_ceil(n);
        assert!(all.members.len() >= floor);
        assert!(all.members.len() < 1500, "{} bundles", all.members.len());
        // no bundle holds two features active in the same row
        for m in &all.members {
            let mut seen = vec![false; n];
            for bm in m {
                for k in csc.indptr[bm.feature]..csc.indptr[bm.feature + 1] {
                    let r = csc.indices[k];
                    assert!(!seen[r], "conflict in a bundle");
                    seen[r] = true;
                }
            }
        }
        let kept = Bundling::build(&csc, &binner, 20);
        let kept_n: usize = kept.members.iter().map(Vec::len).sum();
        assert_eq!(
            kept_n,
            nnz.iter().filter(|&&c| c >= 20).count(),
            "rare features left out"
        );
    }

    #[test]
    fn sparse_fit_bundles_and_matches_dense() {
        let mut rng = Rng::new(11);
        // 8 one-hot groups of 30 categories plus 3 sparse numeric columns
        let (n, groups, cats) = (3000, 8, 30);
        let d = groups * cats + 3;
        let mut x = Matrix::zeros(n, d);
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut score = 0.0;
            for g in 0..groups {
                let c = rng.gen_range(cats);
                x.set(i, g * cats + c, 1.0);
                score += if c % 3 == 0 { 1.0 } else { -0.4 } * (g as f64 + 1.0).recip();
            }
            for j in 0..3 {
                if rng.uniform(0.0, 1.0) < 0.2 {
                    let v = rng.normal();
                    x.set(i, groups * cats + j, v);
                    score += 0.5 * v;
                }
            }
            y[i] = f64::from(u8::from(score + 0.2 * rng.normal() > 0.0));
        }
        let csr = CsrMatrix::from_dense(&x);
        let binner = Binner::fit_sparse(&csr.to_csc(), 255);
        assert_eq!(
            binner,
            Binner::fit(&x, 255),
            "sparse and dense bin edges agree"
        );
        let bd = Bundling::build(&csr.to_csc(), &binner, 1);
        assert!(
            bd.members.len() < 20,
            "{} bundles for {d} features",
            bd.members.len()
        );
        let mut sp = HistGradientBoostingClassifier::new(30, 0.2);
        sp.fit_sparse(&csr, &y).unwrap();
        let mut de = sp.clone();
        de.fit(&x, &y).unwrap();
        // every bundle-space threshold split and its unbundled form decide every row alike
        let cols = bd.encode(&csr.to_csc(), &binner).unwrap();
        for (j, ms) in bd.members.iter().enumerate() {
            for m in ms {
                for t in 0..m.n_bins as u8 - 1 {
                    let left0 = m.zero_bin <= t;
                    let mut w = [0u64; 4];
                    for c in 0..bd.n_bins[j] {
                        if m.decode(c).map_or(left0, |b| b <= t) {
                            w[c >> 6] |= 1 << (c & 63);
                        }
                    }
                    let leaf = |v| HNode {
                        feature: 0,
                        bin_threshold: 0,
                        missing_left: false,
                        left: 0,
                        right: 0,
                        value: v,
                        leaf: true,
                        cat_left: vec![],
                    };
                    let mut tree = HTree {
                        nodes: vec![
                            HNode {
                                feature: j,
                                leaf: false,
                                left: 1,
                                right: 2,
                                cat_left: w.to_vec(),
                                ..leaf(0.0)
                            },
                            leaf(1.0),
                            leaf(2.0),
                        ],
                    };
                    let bundled: Vec<f64> = (0..n).map(|i| tree.predict_cols(&cols, i)).collect();
                    bd.unbundle(&mut tree);
                    assert_eq!(tree.nodes[0].feature, m.feature);
                    for (i, &want) in bundled.iter().enumerate() {
                        let bins: Vec<u8> = x
                            .row(i)
                            .iter()
                            .enumerate()
                            .map(|(f, &v)| binner.bin(f, v))
                            .collect();
                        assert_eq!(
                            tree.predict_binned(&bins),
                            want,
                            "feature {} threshold {t} row {i}",
                            m.feature
                        );
                    }
                }
            }
        }
        let mut sp = HistGradientBoostingClassifier::new(30, 0.2);
        sp.fit_sparse(&csr, &y).unwrap();
        let mut de = sp.clone();
        de.fit(&x, &y).unwrap();
        // same trees up to f32 rounding of the rebuilt default bins (near-ties may flip
        // later splits), so compare model quality
        let logloss = |p: &Matrix| {
            -(0..n)
                .map(|i| p.get(i, y[i] as usize).max(1e-15).ln())
                .sum::<f64>()
                / n as f64
        };
        let (ls, ld_) = (
            logloss(&sp.predict_proba_sparse(&csr).unwrap()),
            logloss(&de.predict_proba(&x).unwrap()),
        );
        assert!((ls - ld_).abs() < 0.01, "log loss sparse {ls} dense {ld_}");
        assert_eq!(
            sp.trees[0][0].nodes[0].feature,
            de.trees[0][0].nodes[0].feature
        );
        assert_eq!(sp.predict(&x).unwrap(), sp.predict_sparse(&csr).unwrap());
        // regression with early stopping on the sparse path
        let yr: Vec<f64> = y
            .iter()
            .map(|v| v * 2.0 - 1.0 + 0.1 * rng.normal())
            .collect();
        let mut r = HistGradientBoostingRegressor::new(200, 0.1);
        r.early_stopping = true;
        r.fit_sparse(&csr, &yr).unwrap();
        assert!(r.n_iter() < 200 && r.n_iter() > 5);
    }

    /// Backend that fails after `ok` histogram calls.
    struct Flaky {
        inner: CpuHistBackend,
        ok: usize,
    }
    impl HistBackend for Flaky {
        fn load_bins(&mut self, b: &[u8], n: usize, d: usize) -> Result<()> {
            self.inner.load_bins(b, n, d)
        }
        fn load_gradients(&mut self, gh: &[u16]) -> Result<()> {
            self.inner.load_gradients(gh)
        }
        fn histogram(&mut self, rows: &[u32]) -> Result<Vec<[i64; 3]>> {
            if self.ok == 0 {
                return Err(DsmlError::numerical("device lost"));
            }
            self.ok -= 1;
            self.inner.histogram(rows)
        }
    }

    #[test]
    fn histogram_backend_matches_quantized_cpu() {
        let mut rng = Rng::new(12);
        let mut x = Matrix::from_fn(4000, 7, |_, _| rng.normal());
        for i in (0..4000).step_by(23) {
            x.set(i, 3, f64::NAN);
        }
        let y: Vec<f64> = x
            .rows_iter()
            .map(|r| f64::from(u8::from(r[0] - r[1] * r[2].abs() > 0.1)))
            .collect();
        let mut cpu = HistGradientBoostingClassifier::new(40, 0.2);
        cpu.quantized_grad = true;
        cpu.fit(&x, &y).unwrap();
        let mut dev = HistGradientBoostingClassifier::new(40, 0.2);
        dev.fit_with_backend(&x, &y, &mut CpuHistBackend::default())
            .unwrap();
        assert!(dev.backend_error.is_none());
        let (a, b) = (
            cpu.predict_proba(&x).unwrap(),
            dev.predict_proba(&x).unwrap(),
        );
        let diff = a
            .as_slice()
            .iter()
            .zip(b.as_slice())
            .map(|(p, q)| (p - q).abs())
            .fold(0.0, f64::max);
        assert!(diff < 1e-9, "backend vs CPU quantized: {diff}");
        // a failing device falls back to the CPU and reports why
        let mut fl = HistGradientBoostingClassifier::new(40, 0.2);
        fl.fit_with_backend(
            &x,
            &y,
            &mut Flaky {
                inner: CpuHistBackend::default(),
                ok: 50,
            },
        )
        .unwrap();
        assert!(fl
            .backend_error
            .as_deref()
            .is_some_and(|e| e.contains("device lost")));
        let c = fl.predict_proba(&x).unwrap();
        let diff = a
            .as_slice()
            .iter()
            .zip(c.as_slice())
            .map(|(p, q)| (p - q).abs())
            .fold(0.0, f64::max);
        assert!(diff < 1e-9, "fallback vs CPU quantized: {diff}");
    }

    #[test]
    fn single_rows_predict_like_batches() {
        let mut rng = Rng::new(9);
        let mut x = Matrix::from_fn(800, 4, |_, j| {
            if j == 3 {
                rng.gen_range(6) as f64
            } else {
                rng.normal()
            }
        });
        let y: Vec<f64> = (0..800)
            .map(|i| f64::from(x.get(i, 0) > 0.0) + f64::from(x.get(i, 3) as u8 % 2))
            .collect();
        (0..800).step_by(7).for_each(|i| x.set(i, i % 4, f64::NAN));
        let mut m = HistGradientBoostingClassifier::new(10, 0.2);
        m.categorical_features = vec![3];
        m.fit(&x, &y).unwrap();
        // categories that training has not seen, and values outside its range
        x.set(1, 3, 77.0);
        x.set(2, 3, 2.5);
        x.set(3, 0, 1e9);
        let batch = m.predict_proba(&x).unwrap();
        for (r, row) in x.rows_iter().enumerate() {
            let one = m.predict_proba(&Matrix::row_vector(row)).unwrap();
            assert_eq!(one.as_slice(), batch.row(r));
        }
    }

    /// The two-loop scan finds the split of a plain loop over the thresholds.
    #[test]
    fn plain_scan_matches_a_simple_loop() {
        let mut rng = Rng::new(2);
        let mut buf = Scan::default().thresholds;
        for case in 0..400 {
            let bins = 1 + rng.gen_range(SLOTS - 1);
            let hf: Vec<[f64; 3]> = (0..bins)
                .map(|_| {
                    // empty bins may hold a rounding error
                    let c = rng.gen_range(4) as f64;
                    let g = if c == 0.0 { 1e-17 } else { rng.normal() * c };
                    [g, 0.25 * c, c]
                })
                .collect();
            let missing = (case % 2 == 0).then(|| [rng.normal(), 0.5, 2.0]);
            let mut total = missing.unwrap_or([0.3, 0.75, 3.0]);
            for e in &hf {
                (0..3).for_each(|i| total[i] += e[i]);
            }
            let (l2, min_leaf, parent) = (0.1, 1.0 + (case % 5) as f64, 0.01);
            let score = |g: f64, h: f64| g * g / (h + l2);
            let mut best: Option<(u8, f64, [f64; 3])> = None;
            let mut acc = missing.unwrap_or([0.0; 3]);
            for (j, e) in hf.iter().enumerate() {
                (0..3).for_each(|i| acc[i] += e[i]);
                let empty = e[2] == 0.0 && !(missing.is_some() && j == 0);
                if empty || acc[2] < min_leaf || total[2] - acc[2] < min_leaf {
                    continue;
                }
                let right = score(total[0] - acc[0], total[1] - acc[1]);
                let gain = score(acc[0], acc[1]) + right - parent;
                if gain > best.map_or(1e-12, |b| b.1) {
                    best = Some((j as u8, gain, acc));
                }
            }
            let found = scan_plain(&hf, missing, total, (l2, min_leaf, parent), 1e-12, &mut buf);
            assert_eq!(found, best, "case {case}");
        }
    }
}
