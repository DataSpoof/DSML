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
use dsml_core::{DsmlError, Estimator, Matrix, Result, Rng};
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
}

/// A fitted histogram tree.
#[derive(Clone, Debug, PartialEq, Default, dsml_derive::State)]
pub struct HTree {
    pub nodes: Vec<HNode>,
}
impl HTree {
    #[cfg(test)]
    fn predict_binned(&self, bins: &[u8]) -> f64 {
        let mut i = 0;
        loop {
            let n = &self.nodes[i];
            if n.leaf {
                return n.value;
            }
            let b = bins[n.feature];
            let go_left = if b == MISSING {
                n.missing_left
            } else {
                b as u16 <= n.bin_threshold
            };
            i = if go_left { n.left } else { n.right };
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
            let b = cols[n.feature][i];
            let go_left = if b == MISSING {
                n.missing_left
            } else {
                b as u16 <= n.bin_threshold
            };
            j = if go_left { n.left } else { n.right };
        }
    }
}

/// All trees of a model flattened into one node array with raw-value thresholds, for
/// prediction without binning. A node with bin threshold `t` sends a value left iff
/// its bin is `<= t`, i.e. iff `v <= edges[t]` (always, for the last bin); NaN
/// follows the learned missing direction — exactly the binned decision.
struct FlatForest {
    nodes: Vec<FlatNode>,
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
}

impl FlatForest {
    fn new(trees: &[Vec<HTree>], binner: &Binner) -> Self {
        let mut nodes = Vec::new();
        let mut roots = Vec::new();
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
                nodes.push(FlatNode {
                    thr,
                    feature: n.feature as u32,
                    left: base + n.left as u32,
                    right: base + n.right as u32,
                    leaf: n.leaf,
                    missing_left: n.missing_left,
                });
            }
        }
        FlatForest { nodes, roots }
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
            let left = if v.is_nan() {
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
/// Rows per histogram partial. Partials are summed in a fixed order, so results do
/// not depend on the thread count.
const HCHUNK: usize = 16_384;
/// GOSS keeps the top 20 % of rows by |gradient| and samples 10 % of the rest
/// (LightGBM's defaults).
const GOSS_TOP: f64 = 0.2;
const GOSS_OTHER: f64 = 0.1;

/// Per-leaf histogram: `[feature][slot] -> [sum g, sum h, count]`.
#[derive(Clone)]
struct Hist {
    data: Vec<[f64; 3]>,
}

impl Hist {
    fn zeros(d: usize) -> Self {
        Hist {
            data: vec![[0.0; 3]; d * SLOTS],
        }
    }
    fn feature(&self, f: usize) -> &[[f64; 3]] {
        &self.data[f * SLOTS..(f + 1) * SLOTS]
    }
    fn add(&mut self, o: &Hist) {
        for (a, b) in self.data.iter_mut().zip(&o.data) {
            a[0] += b[0];
            a[1] += b[1];
            a[2] += b[2];
        }
    }
    fn minus(&self, o: &Hist) -> Hist {
        Hist {
            data: self
                .data
                .iter()
                .zip(&o.data)
                .map(|(a, b)| [a[0] - b[0], a[1] - b[1], a[2] - b[2]])
                .collect(),
        }
    }
}

/// Rows ahead to prefetch in [`hist_block`].
const PREFETCH_AHEAD: usize = 16;

/// Accumulate rows into the histograms of features `f0..f1` (`out` holds only those
/// features' slots). Bins are read from the row-major copy, so each row costs one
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
            let mut gh = vec![[[0.0f32; 4]; SLOTS]; f1 - f0];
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
            for (o, t) in out.chunks_exact_mut(SLOTS).zip(&gh) {
                for (o, e) in o.iter_mut().zip(t) {
                    *o = [f64::from(e[0]), f64::from(e[1]), f64::from(e[2])];
                }
            }
        }
        None => {
            // (g, count) pairs: one 128-bit add per update
            let mut gc = vec![[[0.0f64; 2]; SLOTS]; f1 - f0];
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
            for (o, t) in out.chunks_exact_mut(SLOTS).zip(&gc) {
                for (o, e) in o.iter_mut().zip(t) {
                    *o = [e[0], 0.0, e[1]];
                }
            }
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
}

fn best_split(
    hist: &Hist,
    nbins: &[usize],
    gt: f64,
    ht: f64,
    n: f64,
    p: &GrowParams,
) -> Option<SplitInfo> {
    let score = |g: f64, h: f64| g * g / (h + p.l2);
    let parent = score(gt, ht);
    let msl = p.min_samples_leaf as f64;
    let mut best: Option<SplitInfo> = None;
    for (f, &nb) in nbins.iter().enumerate() {
        let hf = hist.feature(f);
        let miss = hf[MISSING as usize];
        for missing_left in [false, true] {
            let (mut gl, mut hl, mut nl) = if missing_left {
                (miss[0], miss[1], miss[2])
            } else {
                (0.0, 0.0, 0.0)
            };
            for (b, e) in hf.iter().enumerate().take(nb.saturating_sub(1)) {
                gl += e[0];
                hl += e[1];
                nl += e[2];
                if e[2] == 0.0 && !(missing_left && b == 0) {
                    continue; // same partition as the previous bin
                }
                let nr = n - nl;
                if nl < msl || nr < msl {
                    continue;
                }
                let gain = score(gl, hl) + score(gt - gl, ht - hl) - parent;
                if gain > best.as_ref().map(|s| s.gain).unwrap_or(1e-12) {
                    best = Some(SplitInfo {
                        gain,
                        feature: f,
                        bin: b as u8,
                        missing_left,
                        gl,
                        hl,
                        nl,
                    });
                }
            }
            if miss[2] == 0.0 {
                break; // no missing values: direction irrelevant
            }
        }
    }
    best
}

/// Whether a row with bin `b` goes left under split `s` (branch-free).
#[inline]
fn goes_left(b: u8, s: &SplitInfo) -> bool {
    (b != MISSING && b <= s.bin) | (b == MISSING && s.missing_left)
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
}

struct GrowParams {
    max_leaf_nodes: usize,
    max_depth: Option<usize>,
    min_samples_leaf: usize,
    l2: f64,
    lr: f64,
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
}

/// Units of parallel work, run by the fit's persistent [`scoped_pool`] workers.
enum Task {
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

enum Out {
    Hist(Vec<[f64; 3]>),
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
}

impl Ctx<'_> {
    fn work(&self, t: Task) -> Out {
        let sh = self.shared;
        match t {
            Task::Hist {
                buf,
                lo,
                hi,
                f0,
                f1,
            } => {
                let hs = if self.const_hess {
                    None
                } else {
                    Some(&sh.h[..])
                };
                let mut out = vec![[0.0; 3]; (f1 - f0) * SLOTS];
                hist_block(
                    self.rowbins,
                    self.binned.len(),
                    (f0, f1),
                    &sh.rows[buf][lo..hi],
                    &sh.g,
                    hs,
                    &mut out,
                );
                Out::Hist(out)
            }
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
                        st(&sh.g[i], ld(&sh.fs[i]) - self.y[i]);
                        if !self.const_hess {
                            st(&sh.h[i], 1.0);
                        }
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
) -> Hist {
    let d = ctx.binned.len();
    let n = hi - lo;
    let n_blocks = n.div_ceil(HCHUNK).max(1);
    let by_work = (n * d / WORK_PER_TASK).max(1);
    let groups = (pool.threads().min(by_work) / n_blocks).clamp(1, d.max(1));
    let per = d.div_ceil(groups).max(1);
    let mut tasks = Vec::with_capacity(n_blocks * groups);
    for b in 0..n_blocks {
        let (a, z) = (lo + b * HCHUNK, (lo + (b + 1) * HCHUNK).min(hi));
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
    let mut hist: Option<Hist> = None;
    for _ in 0..n_blocks {
        let mut data = Vec::with_capacity(d * SLOTS);
        for _ in 0..n_groups {
            match outs.next() {
                Some(Out::Hist(v)) => data.extend_from_slice(&v),
                _ => unreachable!("histogram task returns a histogram"),
            }
        }
        let part = Hist { data };
        match &mut hist {
            None => hist = Some(part),
            Some(acc) => acc.add(&part),
        }
    }
    let mut hist = hist.unwrap_or_else(|| Hist::zeros(d));
    if let Some(r) = red.as_deref_mut() {
        // data-parallel fit: sum this histogram over every worker's shard
        let mut flat: Vec<f64> = hist.data.iter().flatten().copied().collect();
        r.all_reduce_sum(&mut flat);
        for (e, v) in hist.data.iter_mut().zip(flat.chunks_exact(3)) {
            e.copy_from_slice(v);
        }
    }
    if ctx.const_hess {
        for e in &mut hist.data {
            e[1] = e[2];
        }
    }
    hist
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
) -> (HTree, Vec<(usize, usize, usize, f64)>) {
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
    }
    let leaf_value = |gs: f64, hs: f64| -p.lr * gs / (hs + p.l2);
    let new_leaf = |value: f64| HNode {
        feature: 0,
        bin_threshold: 0,
        missing_left: false,
        left: 0,
        right: 0,
        value,
        leaf: true,
    };
    let hist = build_hist(pool, ctx, 0, 0, n_rows, red);
    // root sums from the first feature's histogram (every row lands in one slot)
    let (gt, ht, nt) = hist
        .feature(0)
        .iter()
        .fold((0.0, 0.0, 0.0), |(a, b, c), e| {
            (a + e[0], b + e[1], c + e[2])
        });
    let mut tree = HTree {
        nodes: vec![new_leaf(leaf_value(gt, ht))],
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
        hist,
        g: gt,
        h: ht,
        depth: 0,
        split: None,
    };
    if can_split(&root) {
        root.split = best_split(&root.hist, ctx.nbins, gt, ht, nt, p);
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
        let small_hist = build_hist(pool, ctx, cbuf, small.0, small.1, red);
        let large_hist = leaf.hist.minus(&small_hist);
        let (lhist, rhist) = if left_small {
            (small_hist, large_hist)
        } else {
            (large_hist, small_hist)
        };
        let ln = tree.nodes.len();
        tree.nodes.push(new_leaf(leaf_value(lg, lh)));
        tree.nodes.push(new_leaf(leaf_value(rg, rh)));
        let nd = &mut tree.nodes[leaf.node];
        nd.leaf = false;
        nd.feature = s.feature;
        nd.bin_threshold = s.bin as u16;
        nd.missing_left = s.missing_left;
        nd.left = ln;
        nd.right = ln + 1;
        n_leaves += 1;
        for (node, (start, end), count, hist, gg, hh) in [
            (ln, lr, ln_count, lhist, lg, lh),
            (ln + 1, rr, rn_count, rhist, rg, rh),
        ] {
            let mut l = Leaf {
                node,
                buf: cbuf,
                start,
                end,
                count,
                hist,
                g: gg,
                h: hh,
                depth: leaf.depth + 1,
                split: None,
            };
            if can_split(&l) {
                l.split = best_split(&l.hist, ctx.nbins, gg, hh, count, p);
            }
            leaves.push(l);
        }
    }
    let ranges = leaves
        .iter()
        .map(|l| (l.buf, l.start, l.end, tree.nodes[l.node].value))
        .collect();
    (tree, ranges)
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
            pub binner: Option<Binner>,
            /// iterations × trees-per-iteration
            pub trees: Vec<Vec<HTree>>,
            pub baseline: Vec<f64>,
            classes: Vec<f64>,
            n_features: Option<usize>,
        }
        impl Default for $ty {
            fn default() -> Self {
                $ty { learning_rate: 0.1, max_iter: 100, max_leaf_nodes: 31, max_depth: None, min_samples_leaf: 20, l2_regularization: 0.0, max_bins: 255, early_stopping: false, n_iter_no_change: 10, validation_fraction: 0.1, random_state: Some(0), subsample: 1.0, goss: false, binner: None, trees: vec![], baseline: vec![], classes: vec![], n_features: None }
            }
        }
        hyper_params!($ty, $name; learning_rate: f64, max_iter: usize, max_leaf_nodes: usize, max_depth: opt_usize, min_samples_leaf: usize, l2_regularization: f64, max_bins: usize, early_stopping: bool, n_iter_no_change: usize, validation_fraction: f64, random_state: opt_u64, subsample: f64, goss: bool);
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
                let binner = Binner::fit(&Matrix::from_vec(sample.len() / d, d, sample)?, self.max_bins);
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
                };
                self.train(prep, None)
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
                };
                self.train(prep, Some(reducer))
            }

            /// Boosting on prepared (binned) data. With a reducer, statistics are summed
            /// over all workers.
            fn train(&mut self, prep: Prepared, mut red: Reducer<'_>) -> Result<()> {
                let subsample = self.check_params()?;
                let Prepared { binner, binned, y, enc, binned_v, yv, cv, classes, n_features } = prep;
                let mut rng = Rng::from_option(self.random_state).fork(1);
                let n = y.len();
                let nbins: Vec<usize> = (0..binned.len()).map(|f| binner.n_bins(f)).collect();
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
                    vec![stats[0] / total]
                };
                let va_len = yv.len();
                let validating = if red.is_some() { self.early_stopping } else { va_len > 0 };
                self.classes = classes;
                self.binner = Some(binner);
                self.trees.clear();
                self.n_features = Some(n_features);
                let gp = GrowParams { max_leaf_nodes: self.max_leaf_nodes.max(2), max_depth: self.max_depth, min_samples_leaf: self.min_samples_leaf.max(1), l2: self.l2_regularization.max(0.0) + 1e-12, lr: self.learning_rate };
                let const_hess = !$classifier && !self.goss;
                if n > u32::MAX as usize {
                    return Err(DsmlError::resource("HistGradientBoosting supports at most 2^32 - 1 training rows per worker"));
                }
                let shared = Shared {
                    rows: [(0..n).map(|i| AtomicU32::new(i as u32)).collect(), (0..n).map(|_| AtomicU32::new(0)).collect()],
                    g: atomics(std::iter::repeat(0.0).take(n)),
                    h: atomics(std::iter::repeat(0.0).take(if const_hess { 0 } else { n })),
                    fs: atomics((0..n * k).map(|j| self.baseline[j % k])),
                    prob: atomics(std::iter::repeat(0.0).take(if $classifier && k > 1 { n * k } else { 0 })),
                };
                let d = binned.len();
                let mut rowbins = vec![0u8; n * d];
                for (f, col) in binned.iter().enumerate() {
                    for (i, &b) in col.iter().enumerate() {
                        rowbins[i * d + f] = b;
                    }
                }
                let ctx = Ctx { binned: &binned, rowbins: &rowbins, nbins: &nbins, shared: &shared, classifier: $classifier, const_hess, k, enc: &enc, y: &y };
                let mut fv: Vec<f64> = (0..va_len * k).map(|j| self.baseline[j % k]).collect();
                let (mut best, mut since) = (f64::INFINITY, 0usize);
                const GBLOCK: usize = 16_384;
                let blocks = |n: usize| (0..n).step_by(GBLOCK).map(move |r0| (r0, (r0 + GBLOCK).min(n)));
                let (max_iter, n_iter_no_change, goss) = (self.max_iter, self.n_iter_no_change, self.goss);
                let trees = &mut self.trees;
                scoped_pool(default_threads(), |t| ctx.work(t), |pool| {
                    for _ in 0..max_iter {
                        if $classifier && k > 1 {
                            pool.run(blocks(n).map(|(r0, r1)| Task::Softmax { r0, r1 }).collect());
                        }
                        let mut iter_trees = Vec::with_capacity(k);
                        for c in 0..k {
                            pool.run(blocks(n).map(|(r0, r1)| Task::Grad { r0, r1, c }).collect());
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
                            let (t, ranges) = grow_tree(pool, &ctx, n_rows, &gp, &mut red);
                            let t = if n_rows < n {
                                // rows outside the sample: traverse the tree on binned columns
                                let ta = Arc::new(t);
                                pool.run(blocks(n).map(|(r0, r1)| Task::Predict { c, r0, r1, tree: Arc::clone(&ta) }).collect());
                                Arc::try_unwrap(ta).unwrap_or_else(|a| (*a).clone())
                            } else {
                                // every row's leaf is known from the leaf row ranges
                                let mut tasks = vec![];
                                for (buf, s, e, v) in ranges {
                                    for lo in (s..e).step_by(GBLOCK) {
                                        tasks.push(Task::AddLeaf { buf, lo, hi: (lo + GBLOCK).min(e), v, c });
                                    }
                                }
                                pool.run(tasks);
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
                                fv.iter().zip(&yv).map(|(f, y)| (f - y).powi(2)).sum::<f64>()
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
                Ok(())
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
                let (classes, enc_all) = if $classifier { prepare_classification_allow_nan(x_all, y_all)? } else { check_xy_allow_nan(x_all, y_all)?; (vec![], vec![]) };
                self.check_params()?;
                let (tr, va) = self.validation_split(x_all.nrows());
                let x_sel;
                let x: &Matrix = if va.is_empty() { x_all } else { x_sel = x_all.select_rows(&tr); &x_sel };
                let binner = Binner::fit(x, self.max_bins);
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
                };
                self.train(prep, None)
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
}
