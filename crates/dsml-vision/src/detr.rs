//! A DETR-style set-prediction detector (Carion et al., 2020), sized for CPU training.
//!
//! * **Backbone**: three 3×3 convolutions with two 2×2 max-pools turn a `size × size` image
//!   into an `S × S` grid of `dim`-channel features, `S = size / 4`.
//! * **Encoder**: the grid becomes `S²` tokens plus a fixed 2-D sinusoidal position code,
//!   followed by pre-norm Transformer encoder blocks.
//! * **Decoder**: `n_queries` learned object queries go through pre-norm decoder layers
//!   (self-attention between queries, cross-attention to the encoded image, feed-forward).
//! * **Heads**: per query, `n_classes + 1` class logits (the last one is "no object") and
//!   a box `(cx, cy, w, h)` as fractions of the image (sigmoid).
//!
//! Training matches predictions to ground truth one-to-one with the Hungarian algorithm
//! ([`linear_sum_assignment`]) on the cost `−p(class) · w_cls + L1 · w_l1 + (1 − GIoU) · w_giou`.
//! The loss is class cross-entropy over all queries (unmatched queries learn "no object",
//! down-weighted by `no_object_weight`) plus L1 and generalised-IoU box losses on matched
//! queries. Because every object has exactly one query, prediction needs no
//! non-maximum suppression.
//!
//! This is a compact detector trained from scratch, not a reproduction of the published
//! DETR models or their weights.

use crate::detect::BBox;
use crate::image::Image;
use dsml_core::{DsmlError, Result, Rng};
use dsml_deep::layers::{
    sinusoidal_positions, Conv2d, LayerNorm, Linear, MultiHeadAttention, TransformerBlock,
};
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::{Bound, ParamId, ParamStore};
use dsml_deep::train::batches;
use dsml_tensor::{Tape, Tensor, Var};

/// Minimum-cost assignment of `rows` to distinct `cols` (`rows ≤ cols`) for a row-major
/// `rows × cols` cost matrix. Returns the column assigned to each row.
///
/// Hungarian algorithm with potentials, `O(rows² · cols)`.
pub fn linear_sum_assignment(cost: &[f64], rows: usize, cols: usize) -> Result<Vec<usize>> {
    if rows > cols {
        return Err(DsmlError::invalid(
            "linear_sum_assignment needs rows ≤ cols",
        ));
    }
    if cost.len() != rows * cols {
        return Err(DsmlError::invalid(
            "cost matrix size differs from rows × cols",
        ));
    }
    if cost.iter().any(|c| !c.is_finite()) {
        return Err(DsmlError::invalid("cost matrix must be finite"));
    }
    let (n, m) = (rows, cols);
    let inf = f64::INFINITY;
    let mut u = vec![0.0; n + 1];
    let mut v = vec![0.0; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];
    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0;
        let mut minv = vec![inf; m + 1];
        let mut used = vec![false; m + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = inf;
            let mut j1 = 0;
            for j in 1..=m {
                if !used[j] {
                    let cur = cost[(i0 - 1) * m + j - 1] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut ans = vec![0usize; n];
    for j in 1..=m {
        if p[j] != 0 {
            ans[p[j] - 1] = j - 1;
        }
    }
    Ok(ans)
}

/// Generalised IoU of two `(cx, cy, w, h)` boxes.
pub fn giou_cxcywh(a: [f32; 4], b: [f32; 4]) -> f32 {
    let c = |x: [f32; 4]| {
        [
            x[0] - x[2] / 2.0,
            x[1] - x[3] / 2.0,
            x[0] + x[2] / 2.0,
            x[1] + x[3] / 2.0,
        ]
    };
    let (a, b) = (c(a), c(b));
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let area = |x: [f32; 4]| (x[2] - x[0]).max(0.0) * (x[3] - x[1]).max(0.0);
    let union = area(a) + area(b) - inter + 1e-7;
    let enc = (a[2].max(b[2]) - a[0].min(b[0])) * (a[3].max(b[3]) - a[1].min(b[1])) + 1e-7;
    inter / union - (enc - union) / enc
}

/// Loss weights and training options.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct DetrConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f32,
    /// Class-loss weight of queries matched to no object (DETR uses 0.1).
    pub no_object_weight: f32,
    pub class_weight: f32,
    pub l1_weight: f32,
    pub giou_weight: f32,
    /// Randomly flip images (and boxes) horizontally.
    pub flip: bool,
    pub seed: u64,
}
impl Default for DetrConfig {
    fn default() -> Self {
        DetrConfig {
            epochs: 60,
            batch_size: 16,
            lr: 1e-3,
            no_object_weight: 0.1,
            class_weight: 1.0,
            l1_weight: 5.0,
            giou_weight: 2.0,
            flip: true,
            seed: 0,
        }
    }
}

/// One pre-norm decoder layer: query self-attention, cross-attention, feed-forward.
struct DecoderLayer {
    ln1: LayerNorm,
    self_attn: MultiHeadAttention,
    ln2: LayerNorm,
    cross: MultiHeadAttention,
    ln3: LayerNorm,
    ff1: Linear,
    ff2: Linear,
}
impl DecoderLayer {
    fn new(ps: &mut ParamStore, name: &str, dim: usize, heads: usize, rng: &mut Rng) -> Self {
        DecoderLayer {
            ln1: LayerNorm::new(ps, &format!("{name}.ln1"), dim),
            self_attn: MultiHeadAttention::new(ps, &format!("{name}.self"), dim, heads, rng),
            ln2: LayerNorm::new(ps, &format!("{name}.ln2"), dim),
            cross: MultiHeadAttention::new(ps, &format!("{name}.cross"), dim, heads, rng),
            ln3: LayerNorm::new(ps, &format!("{name}.ln3"), dim),
            ff1: Linear::new(ps, &format!("{name}.ff1"), dim, 2 * dim, rng),
            ff2: Linear::new(ps, &format!("{name}.ff2"), 2 * dim, dim, rng),
        }
    }
    fn forward<'t>(&self, p: &Bound<'t>, q: Var<'t>, mem: Var<'t>) -> Var<'t> {
        let h = self.ln1.forward(p, q);
        let q = q.add(self.self_attn.forward(p, h, h, None));
        let h = self.ln2.forward(p, q);
        let q = q.add(self.cross.forward(p, h, mem, None));
        let h = self.ln3.forward(p, q);
        q.add(self.ff2.forward(p, self.ff1.forward(p, h).gelu()))
    }
}

pub struct Detr {
    pub ps: ParamStore,
    c1: Conv2d,
    c2: Conv2d,
    c3: Conv2d,
    pos: Tensor,
    enc: Vec<TransformerBlock>,
    ln_mem: LayerNorm,
    queries: ParamId,
    dec: Vec<DecoderLayer>,
    ln_out: LayerNorm,
    cls: Linear,
    box1: Linear,
    box2: Linear,
    pub channels: usize,
    pub size: usize,
    pub grid: usize,
    pub n_classes: usize,
    pub n_queries: usize,
    pub dim: usize,
}

/// Corners `(x1, y1, x2, y2)` of `[N, 4]` boxes in `(cx, cy, w, h)` form.
type Corners<'t> = (Var<'t>, Var<'t>, Var<'t>, Var<'t>);
fn corners(x: Var<'_>) -> Corners<'_> {
    let (cx, cy) = (x.narrow(1, 0, 1), x.narrow(1, 1, 1));
    let hw = x.narrow(1, 2, 1).mul_scalar(0.5);
    let hh = x.narrow(1, 3, 1).mul_scalar(0.5);
    (cx.sub(hw), cy.sub(hh), cx.add(hw), cy.add(hh))
}

/// Element-wise max / min written with `abs`, so they are differentiable on the tape.
fn vmax<'t>(a: Var<'t>, b: Var<'t>) -> Var<'t> {
    a.add(b).add(a.sub(b).abs()).mul_scalar(0.5)
}
fn vmin<'t>(a: Var<'t>, b: Var<'t>) -> Var<'t> {
    a.add(b).sub(a.sub(b).abs()).mul_scalar(0.5)
}

impl Detr {
    /// `size` must be a multiple of 4 and `dim` a multiple of both 4 and `heads`.
    /// `n_queries` bounds the number of objects per image.
    pub fn new(
        channels: usize,
        size: usize,
        n_classes: usize,
        n_queries: usize,
        dim: usize,
        heads: usize,
        seed: u64,
    ) -> Result<Self> {
        if size < 8
            || size % 4 != 0
            || n_classes == 0
            || channels == 0
            || n_queries == 0
            || heads == 0
            || dim == 0
            || dim % 4 != 0
            || dim % heads != 0
        {
            return Err(DsmlError::invalid(
                "Detr needs size ≥ 8 divisible by 4, ≥ 1 channel/class/query, and dim divisible by 4 and heads",
            ));
        }
        let mut rng = Rng::new(seed);
        let mut ps = ParamStore::new();
        let w = (dim / 2).max(4);
        let c1 = Conv2d::new(&mut ps, "c1", channels, w, 3, 1, 1, &mut rng);
        let c2 = Conv2d::new(&mut ps, "c2", w, dim, 3, 1, 1, &mut rng);
        let c3 = Conv2d::new(&mut ps, "c3", dim, dim, 3, 1, 1, &mut rng);
        let s = size / 4;
        // 2-D position code: first half encodes the row, second half the column
        let half = dim / 2;
        let table = sinusoidal_positions(s, half);
        let mut pos = Tensor::zeros(&[s * s, dim]);
        for gy in 0..s {
            for gx in 0..s {
                let r = (gy * s + gx) * dim;
                pos.data[r..r + half].copy_from_slice(&table.data[gy * half..(gy + 1) * half]);
                pos.data[r + half..r + dim]
                    .copy_from_slice(&table.data[gx * half..(gx + 1) * half]);
            }
        }
        let enc = vec![TransformerBlock::new(
            &mut ps, "enc0", dim, heads, 2, &mut rng,
        )];
        let ln_mem = LayerNorm::new(&mut ps, "mem", dim);
        let qd: Vec<f32> = (0..n_queries * dim).map(|_| rng.normal() as f32).collect();
        let queries = ps.add("queries", Tensor::new(&[n_queries, dim], qd)?);
        let dec = (0..2)
            .map(|i| DecoderLayer::new(&mut ps, &format!("dec{i}"), dim, heads, &mut rng))
            .collect();
        let ln_out = LayerNorm::new(&mut ps, "out", dim);
        let cls = Linear::new(&mut ps, "cls", dim, n_classes + 1, &mut rng);
        let box1 = Linear::new(&mut ps, "box1", dim, dim, &mut rng);
        let box2 = Linear::new(&mut ps, "box2", dim, 4, &mut rng);
        Ok(Detr {
            ps,
            c1,
            c2,
            c3,
            pos,
            enc,
            ln_mem,
            queries,
            dec,
            ln_out,
            cls,
            box1,
            box2,
            channels,
            size,
            grid: s,
            n_classes,
            n_queries,
            dim,
        })
    }

    fn to_batch(&self, imgs: &[Image]) -> Result<Tensor> {
        let mut data = Vec::with_capacity(imgs.len() * self.channels * self.size * self.size);
        for im in imgs {
            if im.channels != self.channels {
                return Err(DsmlError::shape(
                    "image channels",
                    self.channels.to_string(),
                    im.channels.to_string(),
                ));
            }
            if im.width != self.size || im.height != self.size {
                data.extend(im.resize(self.size, self.size).to_chw());
            } else {
                data.extend(im.to_chw());
            }
        }
        Tensor::new(&[imgs.len(), self.channels, self.size, self.size], data)
    }

    /// Class logits `[B·Q, C+1]` and boxes `[B·Q, 4]`, rows ordered (image, query).
    fn raw<'t>(&self, tape: &'t Tape, p: &Bound<'t>, x: Tensor) -> (Var<'t>, Var<'t>) {
        let b = x.shape[0];
        let (s, d, nq) = (self.grid, self.dim, self.n_queries);
        let h = self.c1.forward(p, tape.constant(x)).relu().max_pool2d(2, 2);
        let h = self.c2.forward(p, h).relu().max_pool2d(2, 2);
        let h = self.c3.forward(p, h).relu(); // [B, D, S, S]
        let mut tok = h
            .permute(&[0, 2, 3, 1])
            .reshape(&[b, s * s, d])
            .add(tape.constant(self.pos.clone()));
        for e in &self.enc {
            tok = e.forward(p, tok, None, None);
        }
        let mem = self.ln_mem.forward(p, tok);
        let mut q = tape
            .constant(Tensor::zeros(&[b, 1, 1]))
            .add(p.v(self.queries)); // [B, Q, D]
        for l in &self.dec {
            q = l.forward(p, q, mem);
        }
        let out = self.ln_out.forward(p, q).reshape(&[b * nq, d]);
        let logits = self.cls.forward(p, out);
        let boxes = self
            .box2
            .forward(p, self.box1.forward(p, out).relu())
            .sigmoid();
        (logits, boxes)
    }

    /// Ground-truth boxes as normalised `(cx, cy, w, h)` and classes.
    fn norm_targets(boxes: &[BBox], w: usize, h: usize) -> Vec<([f32; 4], usize)> {
        let (w, h) = (w as f32, h as f32);
        boxes
            .iter()
            .map(|b| {
                let (x1, x2) = ((b.x1 / w).clamp(0.0, 1.0), (b.x2 / w).clamp(0.0, 1.0));
                let (y1, y2) = ((b.y1 / h).clamp(0.0, 1.0), (b.y2 / h).clamp(0.0, 1.0));
                (
                    [(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1],
                    b.class,
                )
            })
            .collect()
    }

    /// Train on images and their ground-truth boxes (pixel coordinates of each image,
    /// `class < n_classes`, at most `n_queries` boxes per image). Returns the mean loss
    /// per epoch.
    pub fn fit(
        &mut self,
        images: &[Image],
        boxes: &[Vec<BBox>],
        cfg: &DetrConfig,
    ) -> Result<Vec<f32>> {
        if images.is_empty() || images.len() != boxes.len() {
            return Err(DsmlError::invalid(
                "images and boxes must be non-empty and equal length",
            ));
        }
        if boxes.iter().flatten().any(|b| b.class >= self.n_classes) {
            return Err(DsmlError::invalid("box class out of range"));
        }
        if boxes.iter().any(|b| b.len() > self.n_queries) {
            return Err(DsmlError::invalid("an image has more boxes than n_queries"));
        }
        let (nq, nc) = (self.n_queries, self.n_classes);
        let k = nc + 1;
        let mut rng = Rng::new(cfg.seed);
        let mut opt = Adam::new(cfg.lr);
        let mut hist = vec![];
        for _ in 0..cfg.epochs {
            let mut tot = 0.0;
            let bs = batches(images.len(), cfg.batch_size, true, &mut rng);
            for bt in &bs {
                let mut imgs = Vec::with_capacity(bt.len());
                let mut gts = Vec::with_capacity(bt.len());
                for &i in bt {
                    let (im, bx) = if cfg.flip && rng.bernoulli(0.5) {
                        let w = images[i].width as f32;
                        let fl: Vec<BBox> = boxes[i]
                            .iter()
                            .map(|bb| BBox {
                                x1: w - bb.x2,
                                x2: w - bb.x1,
                                ..*bb
                            })
                            .collect();
                        (images[i].flip_horizontal(), fl)
                    } else {
                        (images[i].clone(), boxes[i].clone())
                    };
                    gts.push(Self::norm_targets(&bx, im.width, im.height));
                    imgs.push(im);
                }
                let rows = bt.len() * nq;
                let tape = Tape::new();
                let p = self.ps.bind(&tape);
                let (logits, pboxes) = self.raw(&tape, &p, self.to_batch(&imgs)?);
                let (lv, bv) = (logits.value(), pboxes.value());
                // Hungarian matching on the current predictions (no gradient)
                let mut cls_t = vec![0.0f32; rows * k];
                let mut cls_w = vec![cfg.no_object_weight; rows];
                let mut box_t = vec![0.5f32; rows * 4];
                let mut box_m = vec![0.0f32; rows];
                let mut n_gt = 0usize;
                for (bi, gt) in gts.iter().enumerate() {
                    let mut matched = vec![None; nq];
                    if !gt.is_empty() {
                        let mut cost = vec![0.0f64; gt.len() * nq];
                        for q in 0..nq {
                            let r = bi * nq + q;
                            let lg = &lv.data[r * k..(r + 1) * k];
                            let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            let z: f32 = lg.iter().map(|l| (l - mx).exp()).sum();
                            let pb = [
                                bv.data[r * 4],
                                bv.data[r * 4 + 1],
                                bv.data[r * 4 + 2],
                                bv.data[r * 4 + 3],
                            ];
                            for (g, (tb, c)) in gt.iter().enumerate() {
                                let prob = (lg[*c] - mx).exp() / z;
                                let l1: f32 = (0..4).map(|j| (pb[j] - tb[j]).abs()).sum();
                                cost[g * nq + q] = (-cfg.class_weight * prob
                                    + cfg.l1_weight * l1
                                    + cfg.giou_weight * (1.0 - giou_cxcywh(pb, *tb)))
                                    as f64;
                            }
                        }
                        for (g, q) in linear_sum_assignment(&cost, gt.len(), nq)?
                            .into_iter()
                            .enumerate()
                        {
                            matched[q] = Some(g);
                        }
                    }
                    for (q, m) in matched.into_iter().enumerate() {
                        let r = bi * nq + q;
                        match m {
                            Some(g) => {
                                let (tb, c) = gt[g];
                                cls_t[r * k + c] = 1.0;
                                cls_w[r] = 1.0;
                                box_t[r * 4..r * 4 + 4].copy_from_slice(&tb);
                                box_m[r] = 1.0;
                                n_gt += 1;
                            }
                            None => cls_t[r * k + nc] = 1.0,
                        }
                    }
                }
                let c =
                    |v: Vec<f32>, sh: &[usize]| tape.constant(Tensor::new(sh, v).expect("shape"));
                let wsum: f32 = cls_w.iter().sum();
                let cw = c(cls_w, &[rows, 1]);
                let cl = logits
                    .log_softmax()
                    .mul(c(cls_t, &[rows, k]))
                    .mul(cw)
                    .sum()
                    .mul_scalar(-cfg.class_weight / wsum);
                let mut loss = cl;
                if n_gt > 0 {
                    let ng = n_gt as f32;
                    let tb = c(box_t, &[rows, 4]);
                    let bm = c(box_m, &[rows, 1]);
                    let l1 = pboxes
                        .sub(tb)
                        .abs()
                        .mul(bm)
                        .sum()
                        .mul_scalar(cfg.l1_weight / ng);
                    // generalised IoU on matched queries
                    let (px1, py1, px2, py2) = corners(pboxes);
                    let (tx1, ty1, tx2, ty2) = corners(tb);
                    let iw = vmin(px2, tx2).sub(vmax(px1, tx1)).relu();
                    let ih = vmin(py2, ty2).sub(vmax(py1, ty1)).relu();
                    let inter = iw.mul(ih);
                    let pa = px2.sub(px1).mul(py2.sub(py1));
                    let ta = tx2.sub(tx1).mul(ty2.sub(ty1));
                    let union = pa.add(ta).sub(inter).add_scalar(1e-6);
                    let enc = vmax(px2, tx2)
                        .sub(vmin(px1, tx1))
                        .mul(vmax(py2, ty2).sub(vmin(py1, ty1)))
                        .add_scalar(1e-6);
                    let giou = inter.div(union).sub(enc.sub(union).div(enc));
                    let gl = giou
                        .neg()
                        .add_scalar(1.0)
                        .mul(bm)
                        .sum()
                        .mul_scalar(cfg.giou_weight / ng);
                    loss = loss.add(l1).add(gl);
                }
                tot += loss.item();
                let mut g = p.grads(&tape.backward(loss));
                clip_grad_norm(&mut g, 1.0);
                opt.step(&mut self.ps, &g);
            }
            hist.push(tot / bs.len() as f32);
            if !self.ps.all_finite() {
                return Err(DsmlError::numerical("DETR training diverged"));
            }
        }
        Ok(hist)
    }

    /// Detections per image in that image's pixel coordinates: every query whose best
    /// object class has probability ≥ `conf`. No NMS is applied.
    pub fn predict(&self, images: &[Image], conf: f32) -> Result<Vec<Vec<BBox>>> {
        let (nq, nc) = (self.n_queries, self.n_classes);
        let k = nc + 1;
        let mut res = vec![];
        for chunk in images.chunks(32) {
            let tape = Tape::new();
            let p = self.ps.bind(&tape);
            let (logits, boxes) = self.raw(&tape, &p, self.to_batch(chunk)?);
            let (lv, bv) = (logits.value(), boxes.value());
            for (bi, im) in chunk.iter().enumerate() {
                let (iw, ih) = (im.width as f32, im.height as f32);
                let mut dets = vec![];
                for q in 0..nq {
                    let r = bi * nq + q;
                    let lg = &lv.data[r * k..(r + 1) * k];
                    let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let z: f32 = lg.iter().map(|l| (l - mx).exp()).sum();
                    let (cls, score) = (0..nc)
                        .map(|c| (c, (lg[c] - mx).exp() / z))
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .expect("≥ 1 class");
                    if score < conf {
                        continue;
                    }
                    let b = &bv.data[r * 4..r * 4 + 4];
                    let (cx, cy, w, h) = (b[0] * iw, b[1] * ih, b[2] * iw, b[3] * ih);
                    dets.push(BBox {
                        x1: cx - w / 2.0,
                        y1: cy - h / 2.0,
                        x2: cx + w / 2.0,
                        y2: cy + h / 2.0,
                        score,
                        class: cls,
                    });
                }
                dets.sort_by(|a, b| b.score.total_cmp(&a.score));
                res.push(dets);
            }
        }
        Ok(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::yolo::mean_average_precision;

    #[test]
    fn hungarian_matches_brute_force() {
        let mut rng = Rng::new(3);
        for trial in 0..200 {
            let rows = 1 + trial % 4;
            let cols = rows + trial % 3;
            let cost: Vec<f64> = (0..rows * cols).map(|_| rng.next_f64() * 10.0).collect();
            let a = linear_sum_assignment(&cost, rows, cols).unwrap();
            let total: f64 = a.iter().enumerate().map(|(r, &c)| cost[r * cols + c]).sum();
            let mut distinct = a.clone();
            distinct.sort_unstable();
            distinct.dedup();
            assert_eq!(distinct.len(), rows);
            // brute force over all injective maps
            fn best(cost: &[f64], rows: usize, cols: usize, r: usize, used: &mut Vec<bool>) -> f64 {
                if r == rows {
                    return 0.0;
                }
                let mut b = f64::INFINITY;
                for c in 0..cols {
                    if !used[c] {
                        used[c] = true;
                        b = b.min(cost[r * cols + c] + best(cost, rows, cols, r + 1, used));
                        used[c] = false;
                    }
                }
                b
            }
            let bf = best(&cost, rows, cols, 0, &mut vec![false; cols]);
            assert!((total - bf).abs() < 1e-9, "{total} vs {bf}");
        }
        assert!(linear_sum_assignment(&[1.0, 2.0], 2, 1).is_err());
        assert!(linear_sum_assignment(&[f64::NAN], 1, 1).is_err());
    }

    #[test]
    fn giou_values() {
        let a = [0.5, 0.5, 0.2, 0.2];
        assert!((giou_cxcywh(a, a) - 1.0).abs() < 1e-5);
        // disjoint boxes give negative GIoU
        assert!(giou_cxcywh([0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]) < -0.5);
    }

    /// Dark noisy 32×32 RGB images with 1–2 squares: red = class 0, blue = class 1.
    fn scene(rng: &mut Rng) -> (Image, Vec<BBox>) {
        let mut im = Image::from_fn(32, 32, 3, |_, _, _| 0.1 + 0.05 * rng.normal() as f32);
        let mut boxes: Vec<BBox> = vec![];
        let n = 1 + rng.gen_range(2);
        let mut tries = 0;
        while boxes.len() < n && tries < 50 {
            tries += 1;
            let sz = 6 + rng.gen_range(6);
            let (x, y) = (rng.gen_range(32 - sz), rng.gen_range(32 - sz));
            let b = BBox {
                x1: x as f32,
                y1: y as f32,
                x2: (x + sz) as f32,
                y2: (y + sz) as f32,
                score: 1.0,
                class: rng.gen_range(2),
            };
            if boxes.iter().any(|o| crate::detect::iou(o, &b) > 0.0) {
                continue;
            }
            for yy in y..y + sz {
                for xx in x..x + sz {
                    im.set(xx, yy, if b.class == 0 { 0 } else { 2 }, 0.9);
                }
            }
            boxes.push(b);
        }
        (im, boxes)
    }

    #[test]
    fn detects_coloured_squares_without_nms() {
        let mut rng = Rng::new(4);
        let (imgs, boxes): (Vec<Image>, Vec<Vec<BBox>>) = (0..240).map(|_| scene(&mut rng)).unzip();
        let cfg = DetrConfig::default();
        // Training is chaotic, so platform float differences (aarch64 vs x86-64) change single
        // runs; all three bars must be met together on one of three initialisation seeds.
        let mut results = vec![];
        let mut det = None;
        for seed in 0..3u64 {
            let mut d = Detr::new(3, 32, 2, 4, 32, 4, seed).unwrap();
            let h = d.fit(&imgs[..200], &boxes[..200], &cfg).unwrap();
            let loss_halved = h.last().unwrap() < &(h[0] * 0.5);
            let pred = d.predict(&imgs[200..], 0.5).unwrap();
            let map = mean_average_precision(&pred, &boxes[200..], 2, 0.5);
            // set prediction: duplicates are rare without NMS
            let n_pred: usize = pred.iter().map(|p| p.len()).sum();
            let n_true: usize = boxes[200..].iter().map(|b| b.len()).sum();
            if loss_halved && map > 0.6 && n_pred <= n_true * 3 / 2 {
                det = Some(d);
                break;
            }
            results.push((h[0], *h.last().unwrap(), map, n_pred, n_true));
        }
        let mut det = det.unwrap_or_else(|| {
            panic!("no seed met the bars: (first loss, last loss, mAP, predictions, objects) = {results:?}")
        });
        // invalid inputs
        assert!(det.predict(&[Image::new(32, 32, 1)], 0.5).is_err());
        let too_many = vec![vec![BBox::new(0.0, 0.0, 4.0, 4.0); 5]];
        assert!(det.fit(&imgs[..1], &too_many, &cfg).is_err());
        assert!(Detr::new(3, 32, 2, 4, 30, 4, 0).is_err());
    }
}
