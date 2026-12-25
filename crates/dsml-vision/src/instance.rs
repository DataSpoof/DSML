//! Bottom-up instance segmentation in the style of Panoptic-DeepLab (Cheng et al., 2020),
//! sized for CPU training.
//!
//! A U-Net-shaped encoder–decoder (see [`crate::unet`]) predicts three things per pixel:
//!
//! * **semantic** logits over `n_classes + 1` labels (label 0 is background),
//! * a **centre heatmap** logit, trained towards a Gaussian at each instance's centroid,
//! * an **offset** `(dy, dx)` from the pixel to its instance's centroid (in units of the
//!   network input size).
//!
//! Inference keeps heatmap peaks (3×3 local maxima above `center_threshold`) as instance
//! centres and assigns every foreground pixel to the centre nearest to `pixel + offset`.
//! Each group takes the majority semantic class and a score of
//! `peak height × mean class probability`. Unlike semantic segmentation followed by
//! connected components, touching objects of the same class stay separate.
//!
//! [`mask_average_precision`] scores the result with mask IoU (COCO-style AP at a single
//! threshold, VOC all-point interpolation).
//!
//! This is a compact model trained from scratch, not a reproduction of a published
//! model or its weights.

use crate::image::Image;
use crate::unet::upsample2;
use dsml_core::{DsmlError, Result, Rng};
use dsml_deep::layers::Conv2d;
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::{Bound, ParamStore};
use dsml_deep::train::batches;
use dsml_tensor::{Tape, Tensor, Var};

/// Ground truth for one image.
#[derive(Clone, Debug, PartialEq)]
pub struct InstanceTarget {
    /// Row-major instance ids, `width · height` of them: 0 = background, `k` = instance `k`.
    pub ids: Vec<usize>,
    /// `classes[k - 1]` is the class (`< n_classes`) of instance `k`.
    pub classes: Vec<usize>,
}

/// One predicted instance.
#[derive(Clone, Debug, PartialEq)]
pub struct Instance {
    /// Row-major mask at the image's own resolution.
    pub mask: Vec<bool>,
    pub class: usize,
    pub score: f32,
}

/// Loss weights and training options.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct InstanceConfig {
    pub epochs: usize,
    pub batch_size: usize,
    pub lr: f32,
    /// Standard deviation of the centre Gaussian, in network-input pixels.
    pub center_sigma: f32,
    /// Weight of the heatmap loss.
    pub center_weight: f32,
    /// Weight of the offset L1 loss.
    pub offset_weight: f32,
    /// Randomly flip images (and targets) horizontally.
    pub flip: bool,
    pub seed: u64,
}
impl Default for InstanceConfig {
    fn default() -> Self {
        InstanceConfig {
            epochs: 40,
            batch_size: 8,
            lr: 5e-3,
            center_sigma: 1.5,
            center_weight: 1.0,
            offset_weight: 2.0,
            flip: true,
            seed: 0,
        }
    }
}

pub struct InstanceSegmenter {
    pub ps: ParamStore,
    convs: Vec<Conv2d>,
    head: Conv2d,
    pub channels: usize,
    pub size: usize,
    pub n_classes: usize,
    /// Minimum heatmap probability of an instance centre.
    pub center_threshold: f32,
    /// Groups with fewer pixels (at network resolution) are dropped.
    pub min_pixels: usize,
}

fn softplus<'t>(z: Var<'t>) -> Var<'t> {
    z.relu().add(z.abs().neg().exp().add_scalar(1.0).log())
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Nearest-neighbour resample of a `w×h` label map to `nw×nh`.
fn resample<T: Copy>(m: &[T], w: usize, h: usize, nw: usize, nh: usize) -> Vec<T> {
    (0..nh)
        .flat_map(|y| {
            (0..nw).map(move |x| m[(y * h / nh).min(h - 1) * w + (x * w / nw).min(w - 1)])
        })
        .collect()
}

impl InstanceSegmenter {
    /// `size` must be a multiple of 4.
    pub fn new(
        channels: usize,
        size: usize,
        n_classes: usize,
        width: usize,
        seed: u64,
    ) -> Result<Self> {
        if size < 4 || size % 4 != 0 || n_classes == 0 || channels == 0 || width == 0 {
            return Err(DsmlError::invalid(
                "InstanceSegmenter needs size divisible by 4 and ≥ 1 class, channel and width",
            ));
        }
        let mut rng = Rng::new(seed);
        let mut ps = ParamStore::new();
        let w = width;
        let spec = [
            ("enc1a", channels, w),
            ("enc1b", w, w),
            ("enc2a", w, 2 * w),
            ("enc2b", 2 * w, 2 * w),
            ("bota", 2 * w, 4 * w),
            ("botb", 4 * w, 4 * w),
            ("dec2a", 4 * w + 2 * w, 2 * w),
            ("dec2b", 2 * w, 2 * w),
            ("dec1a", 2 * w + w, w),
            ("dec1b", w, w),
        ];
        let convs = spec
            .iter()
            .map(|&(n, i, o)| Conv2d::new(&mut ps, n, i, o, 3, 1, 1, &mut rng))
            .collect();
        // semantic (C + 1) | centre (1) | offset (2)
        let head = Conv2d::new(&mut ps, "head", w, n_classes + 4, 1, 1, 0, &mut rng);
        let hb = head.b;
        ps.tensors[hb].data[n_classes + 1] = -3.0; // few centres at the start
        Ok(InstanceSegmenter {
            ps,
            convs,
            head,
            channels,
            size,
            n_classes,
            center_threshold: 0.3,
            min_pixels: 2,
        })
    }

    fn to_batch(&self, imgs: &[&Image]) -> Result<Tensor> {
        let mut data = vec![];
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
    fn two<'t>(&self, p: &Bound<'t>, i: usize, x: Var<'t>) -> Var<'t> {
        let x = self.convs[i].forward(p, x).relu();
        self.convs[i + 1].forward(p, x).relu()
    }
    /// Head output `[B·H·W, C + 4]`, rows ordered (image, y, x).
    fn raw<'t>(&self, tape: &'t Tape, p: &Bound<'t>, x: Tensor) -> Var<'t> {
        let e1 = self.two(p, 0, tape.constant(x));
        let e2 = self.two(p, 2, e1.max_pool2d(2, 2));
        let bt = self.two(p, 4, e2.max_pool2d(2, 2));
        let d2 = self.two(p, 6, Var::cat(&[upsample2(bt), e2], 1));
        let d1 = self.two(p, 8, Var::cat(&[upsample2(d2), e1], 1));
        let o = self.head.forward(p, d1);
        let s = o.shape();
        o.permute(&[0, 2, 3, 1])
            .reshape(&[s[0] * s[2] * s[3], s[1]])
    }

    /// Per-pixel targets at network resolution: semantic label, centre heat, offset, fg mask.
    fn targets(
        &self,
        t: &InstanceTarget,
        w: usize,
        h: usize,
        sigma: f32,
    ) -> (Vec<usize>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let n = self.size;
        let ids = resample(&t.ids, w, h, n, n);
        let k = t.classes.len();
        let mut sum = vec![(0.0f32, 0.0f32, 0usize); k + 1];
        for (i, &id) in ids.iter().enumerate() {
            if id > 0 {
                sum[id].0 += (i / n) as f32;
                sum[id].1 += (i % n) as f32;
                sum[id].2 += 1;
            }
        }
        let cent: Vec<Option<(f32, f32)>> = sum
            .iter()
            .map(|&(y, x, c)| (c > 0).then_some((y / c as f32, x / c as f32)))
            .collect();
        let mut sem = vec![0usize; n * n];
        let mut heat = vec![0.0f32; n * n];
        let mut off = vec![0.0f32; n * n * 2];
        let mut fg = vec![0.0f32; n * n];
        for (i, &id) in ids.iter().enumerate() {
            let (y, x) = ((i / n) as f32, (i % n) as f32);
            for &(cy, cx) in cent.iter().flatten() {
                let g = (-((y - cy).powi(2) + (x - cx).powi(2)) / (2.0 * sigma * sigma)).exp();
                heat[i] = heat[i].max(g);
            }
            if id > 0 {
                if let Some((cy, cx)) = cent[id] {
                    sem[i] = t.classes[id - 1] + 1;
                    off[i * 2] = (cy - y) / n as f32;
                    off[i * 2 + 1] = (cx - x) / n as f32;
                    fg[i] = 1.0;
                }
            }
        }
        (sem, heat, off, fg)
    }

    fn check(&self, images: &[Image], targets: &[InstanceTarget]) -> Result<()> {
        if images.is_empty() || images.len() != targets.len() {
            return Err(DsmlError::invalid(
                "images and targets must be non-empty and equal length",
            ));
        }
        for (im, t) in images.iter().zip(targets) {
            if t.ids.len() != im.width * im.height {
                return Err(DsmlError::invalid(
                    "instance map size differs from its image",
                ));
            }
            if t.ids.iter().any(|&id| id > t.classes.len()) {
                return Err(DsmlError::invalid("instance id without a class"));
            }
            if t.classes.iter().any(|&c| c >= self.n_classes) {
                return Err(DsmlError::invalid("instance class out of range"));
            }
        }
        Ok(())
    }

    /// Train on images and their instance maps. Returns the mean loss per epoch.
    pub fn fit(
        &mut self,
        images: &[Image],
        targets: &[InstanceTarget],
        cfg: &InstanceConfig,
    ) -> Result<Vec<f32>> {
        self.check(images, targets)?;
        let n = self.size;
        let k = self.n_classes + 1;
        let mut rng = Rng::new(cfg.seed);
        let mut opt = Adam::new(cfg.lr);
        let mut hist = vec![];
        for _ in 0..cfg.epochs {
            let mut tot = 0.0;
            let bs = batches(images.len(), cfg.batch_size, true, &mut rng);
            for b in &bs {
                let mut imgs = vec![];
                let (mut sem, mut heat, mut off, mut fg) = (vec![], vec![], vec![], vec![]);
                for &i in b {
                    let im = &images[i];
                    let (img, t) = if cfg.flip && rng.bernoulli(0.5) {
                        let (w, h) = (im.width, im.height);
                        let ids = (0..h)
                            .flat_map(|y| (0..w).map(move |x| (y, x)))
                            .map(|(y, x)| targets[i].ids[y * w + (w - 1 - x)])
                            .collect();
                        (
                            im.flip_horizontal(),
                            InstanceTarget {
                                ids,
                                classes: targets[i].classes.clone(),
                            },
                        )
                    } else {
                        (im.clone(), targets[i].clone())
                    };
                    let (s, hm, o, f) = self.targets(&t, img.width, img.height, cfg.center_sigma);
                    sem.extend(s);
                    heat.extend(hm);
                    off.extend(o);
                    fg.extend(f);
                    imgs.push(img);
                }
                let rows = b.len() * n * n;
                let n_fg = fg.iter().sum::<f32>().max(1.0);
                let refs: Vec<&Image> = imgs.iter().collect();
                let tape = Tape::new();
                let p = self.ps.bind(&tape);
                let out = self.raw(&tape, &p, self.to_batch(&refs)?);
                let c =
                    |v: Vec<f32>, sh: &[usize]| tape.constant(Tensor::new(sh, v).expect("shape"));
                let sl = out.narrow(1, 0, k).cross_entropy(&sem, None);
                // centre heatmap: BCE with logits, up-weighted near centres
                let wts: Vec<f32> = heat.iter().map(|h| 1.0 + 9.0 * h).collect();
                let z = out.narrow(1, k, 1);
                let hl = softplus(z)
                    .sub(z.mul(c(heat, &[rows, 1])))
                    .mul(c(wts, &[rows, 1]))
                    .sum()
                    .mul_scalar(cfg.center_weight / rows as f32);
                let ol = out
                    .narrow(1, k + 1, 2)
                    .sub(c(off, &[rows, 2]))
                    .abs()
                    .mul(c(fg, &[rows, 1]))
                    .sum()
                    .mul_scalar(cfg.offset_weight / n_fg);
                let loss = sl.add(hl).add(ol);
                tot += loss.item();
                let mut g = p.grads(&tape.backward(loss));
                clip_grad_norm(&mut g, 5.0);
                opt.step(&mut self.ps, &g);
            }
            hist.push(tot / bs.len() as f32);
            if !self.ps.all_finite() {
                return Err(DsmlError::numerical("instance segmenter training diverged"));
            }
        }
        Ok(hist)
    }

    /// Instances per image, highest score first, with masks at each image's resolution.
    pub fn predict(&self, images: &[Image]) -> Result<Vec<Vec<Instance>>> {
        let n = self.size;
        let px = n * n;
        let (nc, k) = (self.n_classes, self.n_classes + 1);
        let w = k + 3;
        let mut res = vec![];
        for chunk in images.chunks(16) {
            let refs: Vec<&Image> = chunk.iter().collect();
            let tape = Tape::new();
            let p = self.ps.bind(&tape);
            let out = self.raw(&tape, &p, self.to_batch(&refs)?).value();
            for (bi, im) in chunk.iter().enumerate() {
                let row = |i: usize| &out.data[(bi * px + i) * w..(bi * px + i + 1) * w];
                let probs: Vec<Vec<f32>> = (0..px)
                    .map(|i| {
                        let r = &row(i)[..k];
                        let mx = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        let z: f32 = r.iter().map(|l| (l - mx).exp()).sum();
                        r.iter().map(|l| (l - mx).exp() / z).collect()
                    })
                    .collect();
                let sem: Vec<usize> = probs
                    .iter()
                    .map(|p| (0..k).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap_or(0))
                    .collect();
                let heat: Vec<f32> = (0..px).map(|i| sigmoid(row(i)[k])).collect();
                // centres: 3×3 local maxima above threshold (ties broken by index)
                let mut peaks = vec![];
                for y in 0..n {
                    for x in 0..n {
                        let i = y * n + x;
                        let v = heat[i];
                        if v < self.center_threshold {
                            continue;
                        }
                        let mut is_max = true;
                        for dy in -1i64..=1 {
                            for dx in -1i64..=1 {
                                let (yy, xx) = (y as i64 + dy, x as i64 + dx);
                                if (dy, dx) == (0, 0)
                                    || yy < 0
                                    || xx < 0
                                    || yy >= n as i64
                                    || xx >= n as i64
                                {
                                    continue;
                                }
                                let j = yy as usize * n + xx as usize;
                                if heat[j] > v || (heat[j] == v && j < i) {
                                    is_max = false;
                                }
                            }
                        }
                        if is_max {
                            peaks.push((y as f32, x as f32, v));
                        }
                    }
                }
                let mut groups: Vec<Vec<usize>> = vec![vec![]; peaks.len()];
                if !peaks.is_empty() {
                    for i in 0..px {
                        if sem[i] == 0 {
                            continue;
                        }
                        let r = row(i);
                        let cy = (i / n) as f32 + r[k + 1] * n as f32;
                        let cx = (i % n) as f32 + r[k + 2] * n as f32;
                        let best = peaks
                            .iter()
                            .enumerate()
                            .map(|(j, &(py, pxx, _))| (j, (py - cy).powi(2) + (pxx - cx).powi(2)))
                            .min_by(|a, b| a.1.total_cmp(&b.1))
                            .map(|(j, _)| j)
                            .expect("peaks is non-empty");
                        groups[best].push(i);
                    }
                }
                let mut insts = vec![];
                for (g, pix) in groups.iter().enumerate() {
                    if pix.len() < self.min_pixels.max(1) {
                        continue;
                    }
                    let mut votes = vec![0usize; nc];
                    for &i in pix {
                        votes[sem[i] - 1] += 1;
                    }
                    let class = (0..nc).max_by_key(|&c| votes[c]).unwrap_or(0);
                    let mean_p =
                        pix.iter().map(|&i| probs[i][class + 1]).sum::<f32>() / pix.len() as f32;
                    let mut m = vec![false; px];
                    for &i in pix {
                        m[i] = true;
                    }
                    insts.push(Instance {
                        mask: resample(&m, n, n, im.width, im.height),
                        class,
                        score: peaks[g].2 * mean_p,
                    });
                }
                insts.sort_by(|a, b| b.score.total_cmp(&a.score));
                res.push(insts);
            }
        }
        Ok(res)
    }
}

/// Mean over classes of mask average precision at `iou_thresh`.
pub fn mask_average_precision(
    preds: &[Vec<Instance>],
    truths: &[InstanceTarget],
    n_classes: usize,
    iou_thresh: f32,
) -> f32 {
    let mut total = 0.0;
    let mut counted = 0;
    for c in 0..n_classes {
        // ground-truth masks of class c, per image
        let gts: Vec<Vec<Vec<bool>>> = truths
            .iter()
            .map(|t| {
                t.classes
                    .iter()
                    .enumerate()
                    .filter(|&(_, &cl)| cl == c)
                    .map(|(k, _)| t.ids.iter().map(|&id| id == k + 1).collect())
                    .collect()
            })
            .collect();
        let n_gt: usize = gts.iter().map(|g| g.len()).sum();
        if n_gt == 0 {
            continue;
        }
        let mut all: Vec<(f32, usize, &Instance)> = preds
            .iter()
            .enumerate()
            .flat_map(|(i, p)| {
                p.iter()
                    .filter(|x| x.class == c)
                    .map(move |x| (x.score, i, x))
            })
            .collect();
        all.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut used: Vec<Vec<bool>> = gts.iter().map(|g| vec![false; g.len()]).collect();
        let (mut tp, mut fp) = (0.0f32, 0.0f32);
        let mut pr = vec![];
        for (_, img, inst) in all {
            let best = gts[img]
                .iter()
                .enumerate()
                .filter(|(j, g)| !used[img][*j] && g.len() == inst.mask.len())
                .map(|(j, g)| {
                    let inter = g.iter().zip(&inst.mask).filter(|(a, b)| **a && **b).count();
                    let uni = g.iter().zip(&inst.mask).filter(|(a, b)| **a || **b).count();
                    (
                        j,
                        if uni == 0 {
                            0.0
                        } else {
                            inter as f32 / uni as f32
                        },
                    )
                })
                .max_by(|a, b| a.1.total_cmp(&b.1));
            match best {
                Some((j, v)) if v >= iou_thresh => {
                    used[img][j] = true;
                    tp += 1.0;
                }
                _ => fp += 1.0,
            }
            pr.push((tp / n_gt as f32, tp / (tp + fp)));
        }
        let mut ap = 0.0;
        let mut prev_r = 0.0;
        for i in 0..pr.len() {
            let p_max = pr[i..].iter().map(|x| x.1).fold(0.0, f32::max);
            ap += (pr[i].0 - prev_r) * p_max;
            prev_r = pr[i].0;
        }
        total += ap;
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

    /// 24×24 grey images with 2–3 squares: class 0 bright, class 1 mid-grey. Squares may
    /// touch, so connected components of the semantic mask would merge neighbours of the
    /// same class.
    fn scene(rng: &mut Rng) -> (Image, InstanceTarget) {
        let n = 24;
        let mut ids = vec![0usize; n * n];
        let mut classes = vec![];
        let mut rects: Vec<(usize, usize, usize)> = vec![];
        let want = 2 + rng.gen_range(2);
        let mut tries = 0;
        while classes.len() < want && tries < 100 {
            tries += 1;
            let sz = 6 + rng.gen_range(3);
            let (x, y) = (rng.gen_range(n - sz), rng.gen_range(n - sz));
            // no overlap, but touching is allowed
            if rects
                .iter()
                .any(|&(ox, oy, os)| x < ox + os && ox < x + sz && y < oy + os && oy < y + sz)
            {
                continue;
            }
            let cls = rng.gen_range(2);
            rects.push((x, y, sz));
            classes.push(cls);
            let id = classes.len();
            for yy in y..y + sz {
                for xx in x..x + sz {
                    ids[yy * n + xx] = id;
                }
            }
        }
        let im = Image::from_fn(n, n, 1, |x, y, _| {
            let v = match ids[y * n + x] {
                0 => 0.1,
                id if classes[id - 1] == 0 => 0.9,
                _ => 0.5,
            };
            v + 0.05 * rng.normal() as f32
        });
        (im, InstanceTarget { ids, classes })
    }

    #[test]
    fn separates_touching_instances() {
        let mut rng = Rng::new(21);
        let (imgs, tg): (Vec<Image>, Vec<InstanceTarget>) =
            (0..180).map(|_| scene(&mut rng)).unzip();
        let mut net = InstanceSegmenter::new(1, 24, 2, 8, 0).unwrap();
        let cfg = InstanceConfig::default();
        let h = net.fit(&imgs[..150], &tg[..150], &cfg).unwrap();
        assert!(h.last().unwrap() < &(h[0] * 0.5), "{h:?}");
        let pred = net.predict(&imgs[150..]).unwrap();
        let ap = mask_average_precision(&pred, &tg[150..], 2, 0.5);
        assert!(ap > 0.6, "mask AP@0.5 = {ap}");
        // masks come back at the image's resolution, also for other input sizes
        assert_eq!(pred[0][0].mask.len(), 24 * 24);
        let big = net.predict(&[imgs[150].resize(48, 48)]).unwrap();
        assert!(big[0].iter().all(|i| i.mask.len() == 48 * 48));
        // invalid inputs
        let bad = InstanceTarget {
            ids: vec![1; 24 * 24],
            classes: vec![],
        };
        assert!(net.fit(&imgs[..1], &[bad], &cfg).is_err());
        assert!(net.predict(&[Image::new(24, 24, 3)]).is_err());
        assert!(InstanceSegmenter::new(1, 22, 2, 8, 0).is_err());
    }

    #[test]
    fn perfect_predictions_score_one() {
        let mut rng = Rng::new(5);
        let (_, t) = scene(&mut rng);
        let preds: Vec<Instance> = t
            .classes
            .iter()
            .enumerate()
            .map(|(k, &c)| Instance {
                mask: t.ids.iter().map(|&id| id == k + 1).collect(),
                class: c,
                score: 1.0,
            })
            .collect();
        let ap = mask_average_precision(
            std::slice::from_ref(&preds),
            std::slice::from_ref(&t),
            2,
            0.5,
        );
        assert!((ap - 1.0).abs() < 1e-6, "{ap}");
        // merging two instances into one mask loses at least one match
        if t.classes.len() >= 2 && t.classes[0] == t.classes[1] {
            let merged = Instance {
                mask: preds[0]
                    .mask
                    .iter()
                    .zip(&preds[1].mask)
                    .map(|(a, b)| *a || *b)
                    .collect(),
                class: t.classes[0],
                score: 1.0,
            };
            assert!(mask_average_precision(&[vec![merged]], &[t], 2, 0.5) < 1.0);
        }
    }
}
