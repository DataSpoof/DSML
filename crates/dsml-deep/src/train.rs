//! Training utilities: mini-batching, early stopping, history, checkpoints.

use dsml_core::Rng;

/// Mini-batch index iterator (optionally shuffled each epoch).
pub fn batches(n: usize, batch_size: usize, shuffle: bool, rng: &mut Rng) -> Vec<Vec<usize>> {
    let idx: Vec<usize> = if shuffle {
        rng.permutation(n)
    } else {
        (0..n).collect()
    };
    idx.chunks(batch_size.max(1)).map(|c| c.to_vec()).collect()
}

/// Stops training when the monitored loss has not improved by `min_delta` for `patience` checks.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct EarlyStopping {
    pub patience: usize,
    pub min_delta: f32,
    pub best: f32,
    pub best_epoch: usize,
    bad: usize,
}
impl EarlyStopping {
    pub fn new(patience: usize, min_delta: f32) -> Self {
        EarlyStopping {
            patience,
            min_delta,
            best: f32::INFINITY,
            best_epoch: 0,
            bad: 0,
        }
    }
    /// Returns (improved, should_stop).
    pub fn update(&mut self, loss: f32, epoch: usize) -> (bool, bool) {
        if loss < self.best - self.min_delta {
            self.best = loss;
            self.best_epoch = epoch;
            self.bad = 0;
            (true, false)
        } else {
            self.bad += 1;
            (false, self.bad >= self.patience)
        }
    }
}

/// Per-epoch metrics.
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct History {
    pub train_loss: Vec<f32>,
    pub val_loss: Vec<f32>,
    pub lr: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{
        causal_mask, sinusoidal_positions, Conv2d, Embedding, Gru, Linear, Lstm, TransformerBlock,
    };
    use crate::optim::{clip_grad_norm, Adam, Optimizer, Sgd};
    use crate::params::ParamStore;
    use dsml_tensor::{Tape, Tensor};

    #[test]
    fn cnn_learns_bar_orientation() {
        // 6x6 images with a horizontal (class 0) or vertical (class 1) bar
        let mut rng = Rng::new(0);
        let mut imgs = vec![];
        let mut labels = vec![];
        for i in 0..64 {
            let mut img = vec![0.0f32; 36];
            let pos = rng.gen_range(6);
            for k in 0..6 {
                let (r, c) = if i % 2 == 0 { (pos, k) } else { (k, pos) };
                img[r * 6 + c] = 1.0;
            }
            img.iter_mut().for_each(|v| *v += 0.1 * rng.normal() as f32);
            imgs.extend(img);
            labels.push(i % 2);
        }
        let x = Tensor::new(&[64, 1, 6, 6], imgs).unwrap();
        let mut ps = ParamStore::new();
        let conv = Conv2d::new(&mut ps, "conv", 1, 4, 3, 1, 1, &mut rng);
        let fc = Linear::new(&mut ps, "fc", 4 * 3 * 3, 2, &mut rng);
        let mut opt = Adam::new(0.01);
        let mut last = f32::INFINITY;
        for _ in 0..60 {
            let tape = Tape::new();
            let p = ps.bind(&tape);
            let h = conv
                .forward(&p, tape.constant(x.clone()))
                .relu()
                .max_pool2d(2, 2)
                .reshape(&[64, 36]);
            let loss = fc.forward(&p, h).cross_entropy(&labels, None);
            last = loss.item();
            let mut g = p.grads(&tape.backward(loss));
            clip_grad_norm(&mut g, 5.0);
            opt.step(&mut ps, &g);
        }
        assert!(last < 0.1, "{last}");
    }

    #[test]
    fn rnns_learn_sequence_sum_sign() {
        let mut rng = Rng::new(1);
        let (b, t) = (64, 6);
        let data: Vec<f32> = (0..b * t).map(|_| rng.normal() as f32).collect();
        let labels: Vec<usize> = (0..b)
            .map(|i| usize::from(data[i * t..(i + 1) * t].iter().sum::<f32>() > 0.0))
            .collect();
        let x = Tensor::new(&[b, t, 1], data).unwrap();
        for kind in ["lstm", "gru"] {
            let mut ps = ParamStore::new();
            let lstm = Lstm::new(&mut ps, "rnn", 1, 16, &mut rng);
            let gru = Gru::new(&mut ps, "gru", 1, 16, &mut rng);
            let head = Linear::new(&mut ps, "head", 16, 2, &mut rng);
            let mut opt = Adam::new(0.02);
            let mut acc = 0.0;
            for _ in 0..150 {
                let tape = Tape::new();
                let p = ps.bind(&tape);
                let xv = tape.constant(x.clone());
                let h = if kind == "lstm" {
                    lstm.forward(&p, xv).1
                } else {
                    gru.forward(&p, xv).1
                };
                let logits = head.forward(&p, h);
                let pred = logits.value().argmax_last();
                acc = pred.iter().zip(&labels).filter(|(a, b)| a == b).count() as f32 / b as f32;
                let loss = logits.cross_entropy(&labels, None);
                opt.step(&mut ps, &p.grads(&tape.backward(loss)));
            }
            assert!(acc > 0.9, "{kind}: {acc}");
        }
    }

    #[test]
    fn tiny_transformer_learns_copy_previous_token() {
        // predict token[t-1] at position t: requires attention
        let mut rng = Rng::new(2);
        let (vocab, d, t, b) = (8, 32, 8, 16);
        let mut ps = ParamStore::new();
        let emb = Embedding::new(&mut ps, "emb", vocab, d, &mut rng);
        let blk = TransformerBlock::new(&mut ps, "h0", d, 4, 2, &mut rng);
        let head = Linear::new(&mut ps, "head", d, vocab, &mut rng);
        let pos = sinusoidal_positions(t, d);
        let mask = causal_mask(t);
        let mut opt = Adam::adamw(0.01, 0.01);
        let mut last = 0.0;
        for _ in 0..200 {
            let ids: Vec<usize> = (0..b * t).map(|_| rng.gen_range(vocab)).collect();
            let mut targets = vec![usize::MAX; b * t];
            for s in 0..b {
                for p in 1..t {
                    targets[s * t + p] = ids[s * t + p - 1];
                }
            }
            let tape = Tape::new();
            let p = ps.bind(&tape);
            let x = emb
                .forward(&p, &ids)
                .reshape(&[b, t, d])
                .add(tape.constant(pos.clone()));
            let h = blk.forward(&p, x, Some(&mask), None);
            let logits = head.forward(&p, h).reshape(&[b * t, vocab]);
            let loss = logits.cross_entropy(&targets, Some(usize::MAX));
            last = loss.item();
            opt.step(&mut ps, &p.grads(&tape.backward(loss)));
        }
        assert!(last < 0.3, "{last}");
        // checkpoint round-trip
        let bytes = ps.to_safetensors(&Default::default());
        let mut ps2 = ps.clone();
        ps2.tensors
            .iter_mut()
            .for_each(|t| t.data.iter_mut().for_each(|v| *v = 0.0));
        ps2.load_safetensors(&bytes).unwrap();
        assert_eq!(ps2.tensors, ps.tensors);
        let _ = Sgd::new(0.1, 0.9).lr();
    }

    #[test]
    fn early_stopping() {
        let mut es = EarlyStopping::new(2, 0.0);
        let r: Vec<bool> = [1.0, 0.5, 0.6, 0.7]
            .iter()
            .enumerate()
            .map(|(i, l)| es.update(*l, i).1)
            .collect();
        assert_eq!(r, vec![false, false, false, true]);
        assert_eq!(es.best_epoch, 1);
    }
}
