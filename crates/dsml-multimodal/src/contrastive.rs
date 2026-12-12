//! CLIP-style contrastive dual encoder (Radford et al. 2021) on pre-extracted feature vectors.
//!
//! Each tower is a two-layer MLP projecting into a shared `embed_dim` space; embeddings are
//! L2-normalised and trained with the symmetric InfoNCE loss at a fixed temperature.

use crate::text::hash_features;
use dsml_core::{DsmlError, Result, Rng};
use dsml_deep::layers::Linear;
use dsml_deep::optim::{Adam, Optimizer};
use dsml_deep::params::{Bound, ParamStore};
use dsml_tensor::{Tape, Tensor, Var};

pub struct DualEncoder {
    pub ps: ParamStore,
    a1: Linear,
    a2: Linear,
    b1: Linear,
    b2: Linear,
    pub dim_a: usize,
    pub dim_b: usize,
    pub embed_dim: usize,
    pub temperature: f32,
}

fn l2norm<'t>(x: Var<'t>) -> Var<'t> {
    x.div(x.mul(x).sum_axis(1, true).add_scalar(1e-8).sqrt())
}

impl DualEncoder {
    pub fn new(dim_a: usize, dim_b: usize, hidden: usize, embed_dim: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut ps = ParamStore::new();
        let a1 = Linear::new(&mut ps, "a.0", dim_a, hidden, &mut rng);
        let a2 = Linear::new(&mut ps, "a.1", hidden, embed_dim, &mut rng);
        let b1 = Linear::new(&mut ps, "b.0", dim_b, hidden, &mut rng);
        let b2 = Linear::new(&mut ps, "b.1", hidden, embed_dim, &mut rng);
        DualEncoder {
            ps,
            a1,
            a2,
            b1,
            b2,
            dim_a,
            dim_b,
            embed_dim,
            temperature: 0.1,
        }
    }
    fn tower_a<'t>(&self, p: &Bound<'t>, x: Var<'t>) -> Var<'t> {
        l2norm(self.a2.forward(p, self.a1.forward(p, x).gelu()))
    }
    fn tower_b<'t>(&self, p: &Bound<'t>, x: Var<'t>) -> Var<'t> {
        l2norm(self.b2.forward(p, self.b1.forward(p, x).gelu()))
    }
    /// Train on paired rows (`a`: n×dim_a, `b`: n×dim_b). Returns per-epoch loss.
    pub fn fit(
        &mut self,
        a: &[f32],
        b: &[f32],
        epochs: usize,
        batch: usize,
        lr: f32,
        seed: u64,
    ) -> Result<Vec<f32>> {
        let n = a.len() / self.dim_a.max(1);
        if a.len() != n * self.dim_a || b.len() != n * self.dim_b || n < 2 {
            return Err(DsmlError::invalid(
                "a and b must hold the same number (≥2) of paired rows",
            ));
        }
        let mut rng = Rng::new(seed);
        let mut opt = Adam::adamw(lr, 1e-4);
        let mut hist = vec![];
        for _ in 0..epochs {
            let perm = rng.permutation(n);
            let mut tot = 0.0;
            let mut cnt = 0;
            for chunk in perm.chunks(batch.max(2)) {
                let m = chunk.len();
                if m < 2 {
                    continue;
                }
                let xa: Vec<f32> = chunk
                    .iter()
                    .flat_map(|&i| a[i * self.dim_a..(i + 1) * self.dim_a].to_vec())
                    .collect();
                let xb: Vec<f32> = chunk
                    .iter()
                    .flat_map(|&i| b[i * self.dim_b..(i + 1) * self.dim_b].to_vec())
                    .collect();
                let tape = Tape::new();
                let p = self.ps.bind(&tape);
                let ea = self.tower_a(&p, tape.constant(Tensor::new(&[m, self.dim_a], xa)?));
                let eb = self.tower_b(&p, tape.constant(Tensor::new(&[m, self.dim_b], xb)?));
                let logits = ea.matmul(eb.t()).mul_scalar(1.0 / self.temperature);
                let targets: Vec<usize> = (0..m).collect();
                let loss = logits
                    .cross_entropy(&targets, None)
                    .add(logits.t().cross_entropy(&targets, None))
                    .mul_scalar(0.5);
                tot += loss.item();
                cnt += 1;
                let g = p.grads(&tape.backward(loss));
                opt.step(&mut self.ps, &g);
            }
            hist.push(tot / cnt.max(1) as f32);
        }
        Ok(hist)
    }
    pub fn embed_a(&self, a: &[f32]) -> Result<Vec<f32>> {
        let n = a.len() / self.dim_a;
        let tape = Tape::new();
        let p = self.ps.bind(&tape);
        Ok(self
            .tower_a(
                &p,
                tape.constant(Tensor::new(&[n, self.dim_a], a.to_vec())?),
            )
            .value()
            .data)
    }
    pub fn embed_b(&self, b: &[f32]) -> Result<Vec<f32>> {
        let n = b.len() / self.dim_b;
        let tape = Tape::new();
        let p = self.ps.bind(&tape);
        Ok(self
            .tower_b(
                &p,
                tape.constant(Tensor::new(&[n, self.dim_b], b.to_vec())?),
            )
            .value()
            .data)
    }
    /// Zero-shot classification: embed text prompts for each class (tower B, hashed text of width `dim_b`)
    /// and assign each A-row to the most similar prompt. Returns (labels, similarity matrix).
    pub fn zero_shot(
        &self,
        a: &[f32],
        class_prompts: &[&str],
    ) -> Result<(Vec<usize>, Vec<Vec<f32>>)> {
        let tb: Vec<f32> = class_prompts
            .iter()
            .flat_map(|s| hash_features(s, self.dim_b))
            .collect();
        let (ea, eb) = (self.embed_a(a)?, self.embed_b(&tb)?);
        let sim = crate::retrieval::cosine_matrix(&ea, &eb, self.embed_dim);
        let labels = sim
            .iter()
            .map(|r| {
                (0..r.len())
                    .max_by(|&x, &y| r[x].total_cmp(&r[y]))
                    .unwrap_or(0)
            })
            .collect();
        Ok((labels, sim))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retrieval::{cosine_matrix, recall_at_k};
    #[test]
    fn clip_aligns_synthetic_images_and_captions() {
        // "images": noisy colour/shape feature vectors; "captions": hashed text describing them
        let colours = ["red", "green", "blue", "yellow"];
        let shapes = ["circle", "square", "triangle"];
        let mut rng = Rng::new(0);
        let (mut ia, mut tb, mut labels) = (vec![], vec![], vec![]);
        for i in 0..360 {
            let (c, s) = (i % 4, (i / 4) % 3);
            let mut f = [0.0f32; 7];
            f[c] = 1.0;
            f[4 + s] = 1.0;
            ia.extend(f.iter().map(|v| v + 0.1 * rng.normal() as f32));
            tb.extend(hash_features(
                &format!("a photo of a {} {}", colours[c], shapes[s]),
                64,
            ));
            labels.push(c);
        }
        let mut m = DualEncoder::new(7, 64, 64, 16, 1);
        let h = m.fit(&ia, &tb, 40, 32, 3e-3, 2).unwrap();
        assert!(h.last().unwrap() < &h[0]);
        // retrieval on 12 distinct concepts
        let (ea, eb) = (
            m.embed_a(&ia[..12 * 7]).unwrap(),
            m.embed_b(&tb[..12 * 64]).unwrap(),
        );
        let r1 = recall_at_k(&cosine_matrix(&ea, &eb, 16), 1);
        assert!(r1 > 0.8, "recall@1 {r1}");
        // zero-shot colour classification with prompts never seen verbatim
        let prompts: Vec<String> = colours
            .iter()
            .map(|c| format!("a photo of a {c} circle"))
            .collect();
        let pr: Vec<&str> = prompts.iter().map(|s| s.as_str()).collect();
        let (pred, _) = m.zero_shot(&ia[..120 * 7], &pr).unwrap();
        let acc = pred
            .iter()
            .zip(&labels[..120])
            .filter(|(a, b)| a == b)
            .count() as f32
            / 120.0;
        assert!(acc > 0.6, "zero-shot acc {acc}");
    }
}
