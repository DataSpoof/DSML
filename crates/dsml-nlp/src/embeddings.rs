//! word2vec skip-gram with negative sampling (Mikolov et al. 2013).

use crate::text::words;
use dsml_core::{DsmlError, Result, Rng};
use std::collections::HashMap;

#[derive(Clone, Debug, dsml_derive::State)]
pub struct Word2Vec {
    pub dim: usize,
    pub window: usize,
    pub negative: usize,
    pub epochs: usize,
    pub lr: f32,
    pub min_count: usize,
    pub seed: u64,
    pub vocab: HashMap<String, usize>,
    pub words: Vec<String>,
    /// Input (word) vectors `[V × dim]`.
    pub vectors: Vec<f32>,
    ctx: Vec<f32>,
    /// Training threads. 0 or 1 trains sequentially and reproducibly. More threads update
    /// shared vectors without locks (Hogwild, as word2vec.c and gensim do), which is faster
    /// but makes the result depend on thread timing.
    #[state(default)]
    pub workers: usize,
    /// Subsampling threshold for frequent words (word2vec's `sample`, typically 1e-3 to 1e-5):
    /// an occurrence of a word with corpus frequency `f` is kept with probability
    /// `(sqrt(f / t) + 1) · t / f`. 0 keeps every word.
    #[state(default)]
    pub sample: f64,
}
impl Default for Word2Vec {
    fn default() -> Self {
        Word2Vec {
            dim: 50,
            window: 3,
            negative: 5,
            epochs: 5,
            lr: 0.025,
            min_count: 1,
            seed: 0,
            vocab: HashMap::new(),
            words: vec![],
            vectors: vec![],
            ctx: vec![],
            workers: 0,
            sample: 0.0,
        }
    }
}
/// f32 dot product with eight accumulators (vectorisable).
fn dot8(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca
        .remainder()
        .iter()
        .zip(cb.remainder())
        .map(|(x, y)| x * y)
        .sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-15.0, 15.0)).exp())
}
impl Word2Vec {
    pub fn fit(&mut self, corpus: &[String]) -> Result<()> {
        let sents: Vec<Vec<String>> = corpus.iter().map(|d| words(d)).collect();
        let mut counts: HashMap<String, usize> = HashMap::new();
        for s in &sents {
            for w in s {
                *counts.entry(w.clone()).or_default() += 1;
            }
        }
        let mut ws: Vec<(String, usize)> = counts
            .into_iter()
            .filter(|(_, c)| *c >= self.min_count)
            .collect();
        ws.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        if ws.is_empty() {
            return Err(DsmlError::invalid("word2vec: empty vocabulary"));
        }
        self.words = ws.iter().map(|w| w.0.clone()).collect();
        self.vocab = self
            .words
            .iter()
            .enumerate()
            .map(|(i, w)| (w.clone(), i))
            .collect();
        // unigram^0.75 table for negative sampling
        let pw: Vec<f64> = ws.iter().map(|w| (w.1 as f64).powf(0.75)).collect();
        let total: f64 = pw.iter().sum();
        let mut table = Vec::with_capacity(100_000);
        for (i, p) in pw.iter().enumerate() {
            for _ in 0..((p / total * 100_000.0).ceil() as usize) {
                table.push(i);
            }
        }
        let (v, d) = (self.words.len(), self.dim);
        let mut rng = Rng::new(self.seed);
        self.vectors = (0..v * d)
            .map(|_| ((rng.next_f64() - 0.5) / d as f64) as f32)
            .collect();
        self.ctx = vec![0.0; v * d];
        let ids: Vec<Vec<usize>> = sents
            .iter()
            .map(|s| {
                s.iter()
                    .filter_map(|w| self.vocab.get(w).copied())
                    .collect()
            })
            .collect();
        // probability of keeping each word under subsampling
        let n_tokens: usize = ws.iter().map(|w| w.1).sum();
        let keep: Vec<f64> = ws
            .iter()
            .map(|w| {
                if self.sample > 0.0 {
                    let t = self.sample * n_tokens as f64;
                    ((w.1 as f64 / t).sqrt() + 1.0) * t / w.1 as f64
                } else {
                    1.0
                }
            })
            .collect();
        let total_steps = (self.epochs * ids.iter().map(|s| s.len()).sum::<usize>()).max(1) as f32;
        // vectors live in relaxed atomics while training: with one worker this is ordinary
        // sequential SGD; with several it is lock-free Hogwild in safe code
        use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};
        let to_atomic = |x: &[f32]| {
            x.iter()
                .map(|v| AtomicU32::new(v.to_bits()))
                .collect::<Vec<_>>()
        };
        let (vecs, ctx) = (to_atomic(&self.vectors), to_atomic(&self.ctx));
        let progress = AtomicUsize::new(0);
        let workers = self.workers.max(1).min(ids.len().max(1));
        let (lr0, window, negative) = (self.lr, self.window.max(1), self.negative);
        let train = |part: &[Vec<usize>], mut rng: Rng| {
            let (mut center_v, mut grad, mut cv) =
                (vec![0.0f32; d], vec![0.0f32; d], vec![0.0f32; d]);
            let mut sent: Vec<usize> = Vec::new();
            for _ in 0..self.epochs {
                for s in part {
                    let mut step = progress.fetch_add(s.len(), Relaxed) as f32;
                    sent.clear();
                    if self.sample > 0.0 {
                        sent.extend(
                            s.iter()
                                .copied()
                                .filter(|&w| keep[w] >= 1.0 || rng.next_f64() < keep[w]),
                        );
                    } else {
                        sent.extend_from_slice(s);
                    }
                    for (pos, &center) in sent.iter().enumerate() {
                        let lr = (lr0 * (1.0 - step / total_steps)).max(lr0 * 1e-4);
                        step += (s.len() as f32 / sent.len() as f32).max(1.0);
                        let win = 1 + rng.gen_range(window);
                        let crow = &vecs[center * d..(center + 1) * d];
                        for cpos in pos.saturating_sub(win)..(pos + win + 1).min(sent.len()) {
                            if cpos == pos {
                                continue;
                            }
                            let target = sent[cpos];
                            for (c, a) in center_v.iter_mut().zip(crow) {
                                *c = f32::from_bits(a.load(Relaxed));
                            }
                            grad.iter_mut().for_each(|g| *g = 0.0);
                            for k in 0..=negative {
                                let (t, label) = if k == 0 {
                                    (target, 1.0)
                                } else {
                                    let t = table[rng.gen_range(table.len())];
                                    if t == target {
                                        continue;
                                    }
                                    (t, 0.0)
                                };
                                let trow = &ctx[t * d..(t + 1) * d];
                                for (c, a) in cv.iter_mut().zip(trow) {
                                    *c = f32::from_bits(a.load(Relaxed));
                                }
                                let g = lr * (label - sigmoid(dot8(&center_v, &cv)));
                                for j in 0..d {
                                    grad[j] += g * cv[j];
                                    trow[j].store((cv[j] + g * center_v[j]).to_bits(), Relaxed);
                                }
                            }
                            for (a, g) in crow.iter().zip(&grad) {
                                a.store((f32::from_bits(a.load(Relaxed)) + g).to_bits(), Relaxed);
                            }
                        }
                    }
                }
            }
        };
        if workers <= 1 {
            train(&ids, rng);
        } else {
            let chunk = ids.len().div_ceil(workers);
            std::thread::scope(|sc| {
                for (w, part) in ids.chunks(chunk).enumerate() {
                    let train = &train;
                    let r = Rng::new(self.seed.wrapping_add(1 + w as u64));
                    sc.spawn(move || train(part, r));
                }
            });
        }
        let from_atomic = |x: Vec<AtomicU32>| {
            x.into_iter()
                .map(|a| f32::from_bits(a.into_inner()))
                .collect()
        };
        self.vectors = from_atomic(vecs);
        self.ctx = from_atomic(ctx);
        Ok(())
    }
    pub fn vector(&self, w: &str) -> Option<&[f32]> {
        self.vocab
            .get(w)
            .map(|&i| &self.vectors[i * self.dim..(i + 1) * self.dim])
    }
    pub fn similarity(&self, a: &str, b: &str) -> Option<f32> {
        Some(cosine(self.vector(a)?, self.vector(b)?))
    }
    /// Top-k nearest words by cosine similarity.
    pub fn most_similar(&self, w: &str, k: usize) -> Vec<(String, f32)> {
        let q = match self.vector(w) {
            Some(q) => q.to_vec(),
            None => return vec![],
        };
        let mut sims: Vec<(String, f32)> = self
            .words
            .iter()
            .filter(|o| *o != w)
            .map(|o| (o.clone(), cosine(&q, self.vector(o).expect("in vocab"))))
            .collect();
        sims.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        sims.truncate(k);
        sims
    }
    /// Mean word vector of a document (zeros if no known words).
    pub fn doc_vector(&self, doc: &str) -> Vec<f32> {
        let mut v = vec![0.0; self.dim];
        let mut n = 0.0;
        for w in words(doc) {
            if let Some(x) = self.vector(&w) {
                v.iter_mut().zip(x).for_each(|(a, b)| *a += b);
                n += 1.0;
            }
        }
        if n > 0.0 {
            v.iter_mut().for_each(|a| *a /= n);
        }
        v
    }
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let d: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let n =
        a.iter().map(|x| x * x).sum::<f32>().sqrt() * b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n > 0.0 {
        d / n
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn related_words_cluster() {
        for (workers, sample) in [(0, 0.0), (4, 1e-2)] {
            related_words_cluster_with(workers, sample);
        }
    }
    fn related_words_cluster_with(workers: usize, sample: f64) {
        let mut rng = Rng::new(0);
        let animals = ["cat", "dog", "mouse", "horse"];
        let fruits = ["apple", "banana", "mango", "pear"];
        let corpus: Vec<String> = (0..400)
            .map(|i| {
                if i % 2 == 0 {
                    format!("the {} runs and eats and sleeps", animals[rng.gen_range(4)])
                } else {
                    format!("a ripe {} is sweet juicy fruit", fruits[rng.gen_range(4)])
                }
            })
            .collect();
        let mut w2v = Word2Vec {
            dim: 20,
            epochs: 5,
            workers,
            sample,
            ..Default::default()
        };
        w2v.fit(&corpus).unwrap();
        assert!(w2v.similarity("cat", "dog").unwrap() > w2v.similarity("cat", "banana").unwrap());
        let top: Vec<String> = w2v
            .most_similar("apple", 3)
            .into_iter()
            .map(|x| x.0)
            .collect();
        assert!(
            top.iter()
                .filter(|w| fruits.contains(&w.as_str())
                    || ["ripe", "sweet", "juicy", "fruit", "a", "is"].contains(&w.as_str()))
                .count()
                >= 2,
            "{top:?}"
        );
    }
}
