//! A small convolutional image classifier (conv → ReLU → pool ×2 → global-avg-pool → linear).

use crate::augment::Augment;
use crate::image::Image;
use dsml_core::{DsmlError, Result, Rng};
use dsml_deep::layers::{Conv2d, Linear};
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::{Bound, ParamStore};
use dsml_deep::train::batches;
use dsml_tensor::{Tape, Tensor, Var};

pub struct CnnClassifier {
    pub ps: ParamStore,
    conv1: Conv2d,
    conv2: Conv2d,
    head: Linear,
    pub channels: usize,
    pub size: usize,
    pub n_classes: usize,
    pub augment: Option<Augment>,
}

impl CnnClassifier {
    /// Images are resized to `size`×`size` with `channels` channels.
    pub fn new(channels: usize, size: usize, n_classes: usize, width: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut ps = ParamStore::new();
        let conv1 = Conv2d::new(&mut ps, "conv1", channels, width, 3, 1, 1, &mut rng);
        let conv2 = Conv2d::new(&mut ps, "conv2", width, 2 * width, 3, 1, 1, &mut rng);
        let head = Linear::new(&mut ps, "head", 2 * width, n_classes, &mut rng);
        CnnClassifier {
            ps,
            conv1,
            conv2,
            head,
            channels,
            size,
            n_classes,
            augment: None,
        }
    }
    fn to_batch(&self, imgs: &[&Image]) -> Result<Tensor> {
        let mut data = vec![];
        for im in imgs {
            if im.channels != self.channels {
                return Err(DsmlError::shape(
                    "image channels",
                    format!("{}", self.channels),
                    format!("{}", im.channels),
                ));
            }
            let im = if im.width != self.size || im.height != self.size {
                im.resize(self.size, self.size)
            } else {
                (*im).clone()
            };
            data.extend(im.to_chw());
        }
        Tensor::new(&[imgs.len(), self.channels, self.size, self.size], data)
    }
    fn logits<'t>(&self, tape: &'t Tape, p: &Bound<'t>, x: Tensor) -> Var<'t> {
        let h = self
            .conv1
            .forward(p, tape.constant(x))
            .relu()
            .max_pool2d(2, 2);
        let h = self.conv2.forward(p, h).relu().global_avg_pool2d();
        self.head.forward(p, h)
    }
    /// Train with Adam; returns per-epoch mean loss.
    pub fn fit(
        &mut self,
        images: &[Image],
        labels: &[usize],
        epochs: usize,
        batch_size: usize,
        lr: f32,
        seed: u64,
    ) -> Result<Vec<f32>> {
        if images.len() != labels.len() || images.is_empty() {
            return Err(DsmlError::invalid(
                "images and labels must be non-empty and equal length",
            ));
        }
        if labels.iter().any(|&l| l >= self.n_classes) {
            return Err(DsmlError::invalid("label out of range"));
        }
        let mut rng = Rng::new(seed);
        let mut opt = Adam::new(lr);
        let mut hist = vec![];
        for _ in 0..epochs {
            let mut tot = 0.0;
            let bs = batches(images.len(), batch_size, true, &mut rng);
            for b in &bs {
                let aug: Vec<Image> = b
                    .iter()
                    .map(|&i| match &self.augment {
                        Some(a) => a.apply(&images[i], &mut rng),
                        None => images[i].clone(),
                    })
                    .collect();
                let refs: Vec<&Image> = aug.iter().collect();
                let x = self.to_batch(&refs)?;
                let y: Vec<usize> = b.iter().map(|&i| labels[i]).collect();
                let tape = Tape::new();
                let p = self.ps.bind(&tape);
                let loss = self.logits(&tape, &p, x).cross_entropy(&y, None);
                tot += loss.item();
                let mut g = p.grads(&tape.backward(loss));
                clip_grad_norm(&mut g, 5.0);
                opt.step(&mut self.ps, &g);
            }
            hist.push(tot / bs.len() as f32);
        }
        Ok(hist)
    }
    pub fn predict_proba(&self, images: &[Image]) -> Result<Vec<Vec<f32>>> {
        let refs: Vec<&Image> = images.iter().collect();
        let tape = Tape::new();
        let bound = self.ps.bind(&tape);
        let p = self
            .logits(&tape, &bound, self.to_batch(&refs)?)
            .softmax()
            .value();
        Ok(p.data.chunks(self.n_classes).map(|c| c.to_vec()).collect())
    }
    pub fn predict(&self, images: &[Image]) -> Result<Vec<usize>> {
        Ok(self
            .predict_proba(images)?
            .iter()
            .map(|p| {
                (0..p.len())
                    .max_by(|&a, &b| p[a].total_cmp(&p[b]))
                    .unwrap_or(0)
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn learns_stripes_vs_blobs() {
        let mut rng = Rng::new(0);
        let mut imgs = vec![];
        let mut ys = vec![];
        for i in 0..80 {
            let cls = i % 2;
            let phase = rng.gen_range(4);
            imgs.push(Image::from_fn(12, 12, 1, |x, y, _| {
                let base = if cls == 0 {
                    ((x + phase) % 4 < 2) as u8 as f32
                } else {
                    (((x as f32 - 6.0).powi(2) + (y as f32 - 6.0).powi(2)) < 12.0) as u8 as f32
                };
                (base + 0.1 * rng.normal() as f32).clamp(0.0, 1.0)
            }));
            ys.push(cls);
        }
        let mut cnn = CnnClassifier::new(1, 12, 2, 8, 1);
        let h = cnn.fit(&imgs[..60], &ys[..60], 25, 16, 0.01, 2).unwrap();
        assert!(h.last().unwrap() < &h[0]);
        let pred = cnn.predict(&imgs[60..]).unwrap();
        let acc = pred.iter().zip(&ys[60..]).filter(|(a, b)| a == b).count();
        assert!(acc >= 18, "{acc}/20");
    }
}
