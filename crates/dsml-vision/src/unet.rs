//! U-Net semantic segmentation (Ronneberger et al., 2015), sized for CPU training.
//!
//! Two down-sampling levels and a bottleneck. Each stage is two 3×3 convolutions with
//! ReLU. The decoder upsamples with nearest neighbour, concatenates the matching encoder
//! features (skip connection) and applies two 3×3 convolutions. A 1×1 head gives per-pixel
//! class logits, and training minimises per-pixel cross-entropy with Adam.
//!
//! | stage      | resolution | channels |
//! |------------|------------|----------|
//! | enc1       | H          | w        |
//! | enc2       | H/2        | 2w       |
//! | bottleneck | H/4        | 4w       |
//! | dec2       | H/2        | 2w       |
//! | dec1       | H          | w        |
//!
//! Padded convolutions keep spatial sizes, so no cropping is needed. The input is resized
//! to `size × size` (a multiple of 4), and predicted masks are resized back with
//! nearest-neighbour sampling.

use crate::image::Image;
use dsml_core::{DsmlError, Result, Rng};
use dsml_deep::layers::Conv2d;
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::{Bound, ParamStore};
use dsml_deep::train::batches;
use dsml_tensor::{Tape, Tensor, Var};

pub struct UNet {
    pub ps: ParamStore,
    convs: Vec<Conv2d>,
    head: Conv2d,
    pub channels: usize,
    pub size: usize,
    pub n_classes: usize,
}

/// Nearest-neighbour 2× upsampling of `[B, C, H, W]` via broadcasting.
pub fn upsample2<'t>(x: Var<'t>) -> Var<'t> {
    let s = x.shape();
    let (b, c, h, w) = (s[0], s[1], s[2], s[3]);
    x.reshape(&[b, c, h, 1, w, 1])
        .add(x.tape().constant(Tensor::zeros(&[1, 1, 1, 2, 1, 2])))
        .reshape(&[b, c, 2 * h, 2 * w])
}

impl UNet {
    pub fn new(
        channels: usize,
        size: usize,
        n_classes: usize,
        width: usize,
        seed: u64,
    ) -> Result<Self> {
        if size < 4 || size % 4 != 0 || n_classes < 2 || channels == 0 || width == 0 {
            return Err(DsmlError::invalid(
                "UNet needs size divisible by 4, ≥ 2 classes, ≥ 1 channel and width",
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
        let head = Conv2d::new(&mut ps, "head", w, n_classes, 1, 1, 0, &mut rng);
        Ok(UNet {
            ps,
            convs,
            head,
            channels,
            size,
            n_classes,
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
    /// Per-pixel logits `[B·H·W, classes]`, rows ordered (image, y, x).
    fn logits<'t>(&self, tape: &'t Tape, p: &Bound<'t>, x: Tensor) -> Var<'t> {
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
    /// Nearest-neighbour resample of a `w×h` label mask to `nw×nh`.
    fn resample(mask: &[usize], w: usize, h: usize, nw: usize, nh: usize) -> Vec<usize> {
        (0..nh)
            .flat_map(|y| {
                (0..nw).map(move |x| mask[(y * h / nh).min(h - 1) * w + (x * w / nw).min(w - 1)])
            })
            .collect()
    }

    /// Train on images and row-major label masks (`width·height` labels per image).
    /// Returns the mean loss per epoch.
    pub fn fit(
        &mut self,
        images: &[Image],
        masks: &[Vec<usize>],
        epochs: usize,
        batch_size: usize,
        lr: f32,
        seed: u64,
    ) -> Result<Vec<f32>> {
        if images.is_empty() || images.len() != masks.len() {
            return Err(DsmlError::invalid(
                "images and masks must be non-empty and equal length",
            ));
        }
        for (im, m) in images.iter().zip(masks) {
            if m.len() != im.width * im.height {
                return Err(DsmlError::invalid("mask size differs from its image"));
            }
            if m.iter().any(|&c| c >= self.n_classes) {
                return Err(DsmlError::invalid("mask label out of range"));
            }
        }
        let mut rng = Rng::new(seed);
        let mut opt = Adam::new(lr);
        let mut hist = vec![];
        for _ in 0..epochs {
            let mut tot = 0.0;
            let bs = batches(images.len(), batch_size, true, &mut rng);
            for b in &bs {
                let refs: Vec<&Image> = b.iter().map(|&i| &images[i]).collect();
                let y: Vec<usize> = b
                    .iter()
                    .flat_map(|&i| {
                        let im = &images[i];
                        Self::resample(&masks[i], im.width, im.height, self.size, self.size)
                    })
                    .collect();
                let tape = Tape::new();
                let p = self.ps.bind(&tape);
                let loss = self
                    .logits(&tape, &p, self.to_batch(&refs)?)
                    .cross_entropy(&y, None);
                tot += loss.item();
                let mut g = p.grads(&tape.backward(loss));
                clip_grad_norm(&mut g, 5.0);
                opt.step(&mut self.ps, &g);
            }
            hist.push(tot / bs.len() as f32);
            if !self.ps.all_finite() {
                return Err(DsmlError::numerical("U-Net training diverged"));
            }
        }
        Ok(hist)
    }

    /// Predicted label mask per image, at the image's own resolution.
    pub fn predict(&self, images: &[Image]) -> Result<Vec<Vec<usize>>> {
        let mut out = vec![];
        for chunk in images.chunks(16) {
            let refs: Vec<&Image> = chunk.iter().collect();
            let tape = Tape::new();
            let p = self.ps.bind(&tape);
            let lg = self.logits(&tape, &p, self.to_batch(&refs)?).value();
            let k = self.n_classes;
            let px = self.size * self.size;
            for (bi, im) in chunk.iter().enumerate() {
                let lab: Vec<usize> = (0..px)
                    .map(|i| {
                        let r = &lg.data[(bi * px + i) * k..(bi * px + i + 1) * k];
                        (0..k).max_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap_or(0)
                    })
                    .collect();
                out.push(Self::resample(
                    &lab, self.size, self.size, im.width, im.height,
                ));
            }
        }
        Ok(out)
    }
}

/// Mean intersection-over-union over classes present in the truth or the prediction.
pub fn mean_iou(pred: &[Vec<usize>], truth: &[Vec<usize>], n_classes: usize) -> f32 {
    let (mut inter, mut uni) = (vec![0usize; n_classes], vec![0usize; n_classes]);
    for (p, t) in pred.iter().zip(truth) {
        for (&a, &b) in p.iter().zip(t) {
            if a == b {
                inter[a] += 1;
                uni[a] += 1;
            } else {
                if a < n_classes {
                    uni[a] += 1;
                }
                if b < n_classes {
                    uni[b] += 1;
                }
            }
        }
    }
    let ious: Vec<f32> = (0..n_classes)
        .filter(|&c| uni[c] > 0)
        .map(|c| inter[c] as f32 / uni[c] as f32)
        .collect();
    if ious.is_empty() {
        0.0
    } else {
        ious.iter().sum::<f32>() / ious.len() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upsample_is_nearest_and_differentiable() {
        let tape = Tape::new();
        let x = tape.constant(Tensor::new(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap());
        let u = upsample2(x);
        assert_eq!(u.shape(), vec![1, 1, 4, 4]);
        assert_eq!(
            u.value().data,
            vec![1., 1., 2., 2., 1., 1., 2., 2., 3., 3., 4., 4., 3., 3., 4., 4.]
        );
        let g = tape.backward(u.sum());
        assert_eq!(g.get(x).unwrap().data, vec![4.0; 4]);
    }

    /// Discs (class 1) and bars (class 2) of the same brightness: telling them apart needs
    /// spatial context, not just pixel intensity.
    fn scene(rng: &mut Rng) -> (Image, Vec<usize>) {
        let n = 16;
        let mut mask = vec![0usize; n * n];
        let (cx, cy, r) = (
            4.0 + rng.gen_range(8) as f32,
            4.0 + rng.gen_range(8) as f32,
            2.5 + rng.next_f64() as f32,
        );
        let by = rng.gen_range(n - 2);
        for y in 0..n {
            for x in 0..n {
                if y >= by && y < by + 2 && x >= 1 && x < n - 1 {
                    mask[y * n + x] = 2;
                }
                if ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)) <= r * r {
                    mask[y * n + x] = 1;
                }
            }
        }
        let im = Image::from_fn(n, n, 1, |x, y, _| {
            let on = mask[y * n + x] > 0;
            (if on { 0.8 } else { 0.2 }) + 0.08 * rng.normal() as f32
        });
        (im, mask)
    }

    #[test]
    fn segments_discs_and_bars() {
        let mut rng = Rng::new(11);
        let (imgs, masks): (Vec<Image>, Vec<Vec<usize>>) =
            (0..140).map(|_| scene(&mut rng)).unzip();
        let mut net = UNet::new(1, 16, 3, 6, 0).unwrap();
        let h = net
            .fit(&imgs[..120], &masks[..120], 30, 8, 1e-2, 1)
            .unwrap();
        assert!(h.last().unwrap() < &(h[0] * 0.5), "{h:?}");
        let pred = net.predict(&imgs[120..]).unwrap();
        let miou = mean_iou(&pred, &masks[120..], 3);
        assert!(miou > 0.7, "mIoU = {miou}");
        // predicting at another resolution resizes the mask back
        let big = imgs[120].resize(32, 32);
        assert_eq!(net.predict(&[big]).unwrap()[0].len(), 32 * 32);
        assert!(net.fit(&imgs[..1], &[vec![0; 3]], 1, 1, 1e-3, 0).is_err());
        assert!(UNet::new(1, 18, 3, 4, 0).is_err());
    }
}
