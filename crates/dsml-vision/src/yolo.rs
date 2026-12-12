//! A small single-shot grid detector in the style of YOLO (v1/v2-like heads, one box per cell).
//!
//! The input is resized to `size × size` and run through three 3×3 convolutions with two
//! 2×2 max-pools, giving an `S × S` grid with `S = size / 4`. A 1×1 head predicts, for each
//! cell, `5 + classes` numbers:
//!
//! * objectness logit,
//! * box centre offsets inside the cell (sigmoid → `[0, 1]`),
//! * box width and height as fractions of the image (sigmoid → `[0, 1]`),
//! * class logits.
//!
//! The ground-truth box whose centre falls in a cell is assigned to it. Training minimises
//! weighted objectness BCE over all cells plus box MSE and class cross-entropy over
//! assigned cells, with Adam and optional horizontal-flip augmentation. Prediction keeps
//! cells whose `objectness · class probability` exceeds a threshold and applies per-class
//! non-maximum suppression.
//!
//! This is a compact detector for small images and CPU training, not a reproduction of a
//! published YOLO model or its weights.

use crate::detect::{average_precision, nms, BBox};
use crate::image::Image;
use dsml_core::{DsmlError, Result, Rng};
use dsml_deep::layers::Conv2d;
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::{Bound, ParamStore};
use dsml_deep::train::batches;
use dsml_tensor::{Tape, Tensor, Var};

/// Loss weights and training options.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct DetectorTrainConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f32,
    /// Weight of objectness BCE on cells that contain an object.
    pub obj_pos_weight: f32,
    /// Weight of the box regression term.
    pub box_weight: f32,
    /// Randomly flip images (and boxes) horizontally.
    pub flip: bool,
    pub seed: u64,
}
impl Default for DetectorTrainConfig {
    fn default() -> Self {
        DetectorTrainConfig {
            epochs: 40,
            batch_size: 16,
            lr: 5e-3,
            obj_pos_weight: 5.0,
            box_weight: 5.0,
            flip: true,
            seed: 0,
        }
    }
}

pub struct GridDetector {
    pub ps: ParamStore,
    c1: Conv2d,
    c2: Conv2d,
    c3: Conv2d,
    head: Conv2d,
    pub channels: usize,
    pub size: usize,
    pub grid: usize,
    pub n_classes: usize,
}

fn softplus<'t>(z: Var<'t>) -> Var<'t> {
    // log(1 + e^z) = relu(z) + log(1 + e^-|z|), stable for large |z|
    z.relu().add(z.abs().neg().exp().add_scalar(1.0).log())
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

impl GridDetector {
    /// `size` must be a multiple of 4; `width` is the first layer's channel count.
    pub fn new(
        channels: usize,
        size: usize,
        n_classes: usize,
        width: usize,
        seed: u64,
    ) -> Result<Self> {
        if size < 8 || size % 4 != 0 || n_classes == 0 || channels == 0 || width == 0 {
            return Err(DsmlError::invalid(
                "GridDetector needs size ≥ 8 divisible by 4, and ≥ 1 channel, class and width",
            ));
        }
        let mut rng = Rng::new(seed);
        let mut ps = ParamStore::new();
        let c1 = Conv2d::new(&mut ps, "c1", channels, width, 3, 1, 1, &mut rng);
        let c2 = Conv2d::new(&mut ps, "c2", width, 2 * width, 3, 1, 1, &mut rng);
        let c3 = Conv2d::new(&mut ps, "c3", 2 * width, 2 * width, 3, 1, 1, &mut rng);
        let head = Conv2d::new(&mut ps, "head", 2 * width, 5 + n_classes, 1, 1, 0, &mut rng);
        // start with low objectness so early training is not flooded by false positives
        let hb = head.b;
        ps.tensors[hb].data[0] = -3.0;
        Ok(GridDetector {
            ps,
            c1,
            c2,
            c3,
            head,
            channels,
            size,
            grid: size / 4,
            n_classes,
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
    /// Raw head output `[B·S·S, 5 + C]`, rows ordered (image, gy, gx).
    fn raw<'t>(&self, tape: &'t Tape, p: &Bound<'t>, x: Tensor) -> Var<'t> {
        let h = self.c1.forward(p, tape.constant(x)).relu().max_pool2d(2, 2);
        let h = self.c2.forward(p, h).relu().max_pool2d(2, 2);
        let h = self.c3.forward(p, h).relu();
        let o = self.head.forward(p, h); // [B, K, S, S]
        let s = o.shape();
        o.permute(&[0, 2, 3, 1])
            .reshape(&[s[0] * s[2] * s[3], s[1]])
    }
    /// Per-cell targets: objectness, box (tx, ty, w, h) and class, for boxes in image pixels.
    fn targets(
        &self,
        boxes: &[BBox],
        img_w: usize,
        img_h: usize,
    ) -> Vec<Option<([f32; 4], usize)>> {
        let s = self.grid;
        let mut t = vec![None; s * s];
        for b in boxes {
            let (nx1, nx2) = (b.x1 / img_w as f32, b.x2 / img_w as f32);
            let (ny1, ny2) = (b.y1 / img_h as f32, b.y2 / img_h as f32);
            let (cx, cy) = ((nx1 + nx2) / 2.0, (ny1 + ny2) / 2.0);
            if !(0.0..1.0).contains(&cx) || !(0.0..1.0).contains(&cy) {
                continue;
            }
            let (gx, gy) = ((cx * s as f32) as usize, (cy * s as f32) as usize);
            let tx = cx * s as f32 - gx as f32;
            let ty = cy * s as f32 - gy as f32;
            let w = (nx2 - nx1).clamp(0.0, 1.0);
            let h = (ny2 - ny1).clamp(0.0, 1.0);
            t[gy * s + gx] = Some(([tx, ty, w, h], b.class));
        }
        t
    }

    /// Train on images and their ground-truth boxes (pixel coordinates of each image,
    /// `class` < `n_classes`). Returns the mean loss per epoch.
    pub fn fit(
        &mut self,
        images: &[Image],
        boxes: &[Vec<BBox>],
        cfg: &DetectorTrainConfig,
    ) -> Result<Vec<f32>> {
        if images.is_empty() || images.len() != boxes.len() {
            return Err(DsmlError::invalid(
                "images and boxes must be non-empty and equal length",
            ));
        }
        if boxes.iter().flatten().any(|b| b.class >= self.n_classes) {
            return Err(DsmlError::invalid("box class out of range"));
        }
        let (s, nc) = (self.grid, self.n_classes);
        let mut rng = Rng::new(cfg.seed);
        let mut opt = Adam::new(cfg.lr);
        let mut hist = vec![];
        for _ in 0..cfg.epochs {
            let mut tot = 0.0;
            let bs = batches(images.len(), cfg.batch_size, true, &mut rng);
            for b in &bs {
                let mut imgs = Vec::with_capacity(b.len());
                let mut obj_t = vec![0.0f32; b.len() * s * s];
                let mut obj_w = vec![1.0f32; b.len() * s * s];
                let mut box_t = vec![0.0f32; b.len() * s * s * 4];
                let mut box_m = vec![0.0f32; b.len() * s * s * 4];
                let mut cls_t = vec![0.0f32; b.len() * s * s * nc];
                for (bi, &i) in b.iter().enumerate() {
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
                    for (cell, t) in self
                        .targets(&bx, im.width, im.height)
                        .into_iter()
                        .enumerate()
                    {
                        if let Some((bt, c)) = t {
                            let r = bi * s * s + cell;
                            obj_t[r] = 1.0;
                            obj_w[r] = cfg.obj_pos_weight;
                            box_t[r * 4..r * 4 + 4].copy_from_slice(&bt);
                            box_m[r * 4..r * 4 + 4].iter_mut().for_each(|m| *m = 1.0);
                            cls_t[r * nc + c] = 1.0;
                        }
                    }
                    imgs.push(im);
                }
                let n_cells = (b.len() * s * s) as f32;
                let n_pos = obj_t.iter().sum::<f32>().max(1.0);
                let rows = b.len() * s * s;
                let tape = Tape::new();
                let p = self.ps.bind(&tape);
                let out = self.raw(&tape, &p, self.to_batch(&imgs)?);
                let c =
                    |v: Vec<f32>, sh: &[usize]| tape.constant(Tensor::new(sh, v).expect("shape"));
                // objectness: weighted BCE with logits = w·(softplus(z) − y·z)
                let z = out.narrow(1, 0, 1);
                let yt = c(obj_t, &[rows, 1]);
                let obj = softplus(z)
                    .sub(z.mul(yt))
                    .mul(c(obj_w, &[rows, 1]))
                    .sum()
                    .mul_scalar(1.0 / n_cells);
                // boxes on assigned cells
                let d = out
                    .narrow(1, 1, 4)
                    .sigmoid()
                    .sub(c(box_t, &[rows, 4]))
                    .mul(c(box_m, &[rows, 4]));
                let bl = d.mul(d).sum().mul_scalar(cfg.box_weight / n_pos);
                // classes on assigned cells
                let cl = out
                    .narrow(1, 5, nc)
                    .log_softmax()
                    .mul(c(cls_t, &[rows, nc]))
                    .sum()
                    .mul_scalar(-1.0 / n_pos);
                let loss = obj.add(bl).add(cl);
                tot += loss.item();
                let mut g = p.grads(&tape.backward(loss));
                clip_grad_norm(&mut g, 5.0);
                opt.step(&mut self.ps, &g);
            }
            hist.push(tot / bs.len() as f32);
            if !self.ps.all_finite() {
                return Err(DsmlError::numerical("detector training diverged"));
            }
        }
        Ok(hist)
    }

    /// Detections per image in that image's pixel coordinates, after per-class NMS.
    pub fn predict(&self, images: &[Image], conf: f32, iou_thresh: f32) -> Result<Vec<Vec<BBox>>> {
        if images.is_empty() {
            return Ok(vec![]);
        }
        let (s, k, nc) = (self.grid, 5 + self.n_classes, self.n_classes);
        let tape = Tape::new();
        let p = self.ps.bind(&tape);
        let out = self.raw(&tape, &p, self.to_batch(images)?).value();
        let mut res = vec![];
        for (bi, im) in images.iter().enumerate() {
            let (iw, ih) = (im.width as f32, im.height as f32);
            let mut cand = vec![];
            for cell in 0..s * s {
                let row = &out.data[(bi * s * s + cell) * k..(bi * s * s + cell + 1) * k];
                let obj = sigmoid(row[0]);
                let logits = &row[5..5 + nc];
                let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let z: f32 = logits.iter().map(|l| (l - mx).exp()).sum();
                let (cls, pc) = logits
                    .iter()
                    .enumerate()
                    .map(|(i, l)| (i, (l - mx).exp() / z))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .expect("≥ 1 class");
                let score = obj * pc;
                if score < conf {
                    continue;
                }
                let (gx, gy) = ((cell % s) as f32, (cell / s) as f32);
                let cx = (gx + sigmoid(row[1])) / s as f32 * iw;
                let cy = (gy + sigmoid(row[2])) / s as f32 * ih;
                let (w, h) = (sigmoid(row[3]) * iw, sigmoid(row[4]) * ih);
                cand.push(BBox {
                    x1: cx - w / 2.0,
                    y1: cy - h / 2.0,
                    x2: cx + w / 2.0,
                    y2: cy + h / 2.0,
                    score,
                    class: cls,
                });
            }
            res.push(
                nms(&cand, iou_thresh)
                    .into_iter()
                    .map(|i| cand[i])
                    .collect(),
            );
        }
        Ok(res)
    }
}

/// Mean over classes of VOC average precision at `iou_thresh`.
pub fn mean_average_precision(
    preds: &[Vec<BBox>],
    truths: &[Vec<BBox>],
    n_classes: usize,
    iou_thresh: f32,
) -> f32 {
    let mut total = 0.0;
    let mut counted = 0;
    for c in 0..n_classes {
        let f = |v: &[Vec<BBox>]| -> Vec<Vec<BBox>> {
            v.iter()
                .map(|bs| bs.iter().filter(|b| b.class == c).copied().collect())
                .collect()
        };
        let t = f(truths);
        if t.iter().all(|x| x.is_empty()) {
            continue;
        }
        total += average_precision(&f(preds), &t, iou_thresh);
        counted += 1;
    }
    if counted == 0 {
        0.0
    } else {
        total / counted as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
                    let ch = if b.class == 0 { 0 } else { 2 };
                    im.set(xx, yy, ch, 0.9);
                }
            }
            boxes.push(b);
        }
        (im, boxes)
    }

    #[test]
    fn detects_coloured_squares() {
        let mut rng = Rng::new(4);
        let (imgs, boxes): (Vec<Image>, Vec<Vec<BBox>>) = (0..200).map(|_| scene(&mut rng)).unzip();
        let mut det = GridDetector::new(3, 32, 2, 8, 0).unwrap();
        let cfg = DetectorTrainConfig {
            epochs: 30,
            ..Default::default()
        };
        let h = det.fit(&imgs[..170], &boxes[..170], &cfg).unwrap();
        assert!(h.last().unwrap() < &(h[0] * 0.5), "{h:?}");
        let pred = det.predict(&imgs[170..], 0.3, 0.4).unwrap();
        let map = mean_average_precision(&pred, &boxes[170..], 2, 0.5);
        assert!(map > 0.6, "mAP@0.5 = {map}");
        // wrong channel count and bad classes are errors
        assert!(det.predict(&[Image::new(32, 32, 1)], 0.5, 0.5).is_err());
        let bad = vec![vec![BBox {
            class: 5,
            ..BBox::new(0.0, 0.0, 4.0, 4.0)
        }]];
        assert!(det.fit(&imgs[..1], &bad, &cfg).is_err());
        assert!(GridDetector::new(3, 30, 2, 8, 0).is_err());
    }
}
