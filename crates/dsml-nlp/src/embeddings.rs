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
        }
    }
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
        let total_steps = (self.epochs * ids.iter().map(|s| s.len()).sum::<usize>()).max(1) as f32;
        let mut step = 0.0;
        let mut grad = vec![0.0f32; d];
        for _ in 0..self.epochs {
            for s in &ids {
                for (pos, &center) in s.iter().enumerate() {
                    let lr = (self.lr * (1.0 - step / total_steps)).max(self.lr * 1e-4);
                    step += 1.0;
                    let win = 1 + rng.gen_range(self.window);
                    for cpos in pos.saturating_sub(win)..(pos + win + 1).min(s.len()) {
                        if cpos == pos {
                            continue;
                        }
                        let target = s[cpos];
                        grad.iter_mut().for_each(|g| *g = 0.0);
                        for k in 0..=self.negative {
                            let (t, label) = if k == 0 {
                                (target, 1.0)
                            } else {
                                let t = table[rng.gen_range(table.len())];
                                if t == target {
                                    continue;
                                }
                                (t, 0.0)
                            };
                            let (vi, ci) = (center * d, t * d);
                            let dot: f32 = (0..d)
                                .map(|j| self.vectors[vi + j] * self.ctx[ci + j])
                                .sum();
                            let g = lr * (label - sigmoid(dot));
                            for j in 0..d {
                                grad[j] += g * self.ctx[ci + j];
                                self.ctx[ci + j] += g * self.vectors[vi + j];
                            }
                        }
                        for j in 0..d {
                            self.vectors[center * d + j] += grad[j];
                        }
                    }
                }
            }
        }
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
