//! Latent Dirichlet Allocation with collapsed Gibbs sampling (Griffiths & Steyvers 2004).

use crate::text::{remove_stopwords, words};
use dsml_core::Rng;
use std::collections::HashMap;

#[derive(Clone, Debug, dsml_derive::State)]
pub struct Lda {
    pub n_topics: usize,
    pub alpha: f64,
    pub beta: f64,
    pub iterations: usize,
    pub seed: u64,
    pub vocab: Vec<String>,
    /// topic × word counts
    nkw: Vec<Vec<f64>>,
    nk: Vec<f64>,
    /// document × topic distribution of the training corpus
    pub doc_topics_: Vec<Vec<f64>>,
}
impl Lda {
    pub fn new(n_topics: usize) -> Self {
        Lda {
            n_topics,
            alpha: 0.1,
            beta: 0.01,
            iterations: 200,
            seed: 0,
            vocab: vec![],
            nkw: vec![],
            nk: vec![],
            doc_topics_: vec![],
        }
    }
    pub fn fit(&mut self, corpus: &[String]) {
        let docs_w: Vec<Vec<String>> = corpus.iter().map(|d| remove_stopwords(&words(d))).collect();
        let mut index: HashMap<String, usize> = HashMap::new();
        for d in &docs_w {
            for w in d {
                let n = index.len();
                index.entry(w.clone()).or_insert(n);
            }
        }
        self.vocab = vec![String::new(); index.len()];
        for (w, i) in &index {
            self.vocab[*i] = w.clone();
        }
        let docs: Vec<Vec<usize>> = docs_w
            .iter()
            .map(|d| d.iter().map(|w| index[w]).collect())
            .collect();
        let (k, v) = (self.n_topics, self.vocab.len());
        let mut rng = Rng::new(self.seed);
        let mut z: Vec<Vec<usize>> = docs
            .iter()
            .map(|d| d.iter().map(|_| rng.gen_range(k)).collect())
            .collect();
        let mut ndk = vec![vec![0.0; k]; docs.len()];
        self.nkw = vec![vec![0.0; v]; k];
        self.nk = vec![0.0; k];
        for (di, d) in docs.iter().enumerate() {
            for (i, &w) in d.iter().enumerate() {
                let t = z[di][i];
                ndk[di][t] += 1.0;
                self.nkw[t][w] += 1.0;
                self.nk[t] += 1.0;
            }
        }
        let mut p = vec![0.0; k];
        for _ in 0..self.iterations {
            for (di, d) in docs.iter().enumerate() {
                for (i, &w) in d.iter().enumerate() {
                    let t = z[di][i];
                    ndk[di][t] -= 1.0;
                    self.nkw[t][w] -= 1.0;
                    self.nk[t] -= 1.0;
                    for (kk, pk) in p.iter_mut().enumerate() {
                        *pk = (ndk[di][kk] + self.alpha) * (self.nkw[kk][w] + self.beta)
                            / (self.nk[kk] + v as f64 * self.beta);
                    }
                    let nt = rng.weighted_index(&p);
                    z[di][i] = nt;
                    ndk[di][nt] += 1.0;
                    self.nkw[nt][w] += 1.0;
                    self.nk[nt] += 1.0;
                }
            }
        }
        self.doc_topics_ = ndk
            .iter()
            .map(|r| {
                let s: f64 = r.iter().sum::<f64>() + k as f64 * self.alpha;
                r.iter().map(|c| (c + self.alpha) / s).collect()
            })
            .collect();
    }
    /// Topic-word distribution `φ[k][w]`.
    pub fn topic_word(&self, k: usize) -> Vec<f64> {
        let v = self.vocab.len() as f64;
        self.nkw[k]
            .iter()
            .map(|c| (c + self.beta) / (self.nk[k] + v * self.beta))
            .collect()
    }
    pub fn top_words(&self, k: usize, n: usize) -> Vec<String> {
        let phi = self.topic_word(k);
        let mut idx: Vec<usize> = (0..phi.len()).collect();
        idx.sort_by(|a, b| phi[*b].partial_cmp(&phi[*a]).expect("finite"));
        idx.into_iter()
            .take(n)
            .map(|i| self.vocab[i].clone())
            .collect()
    }
    /// Topic mixture of a new document (folding-in by iterated responsibilities).
    pub fn transform(&self, doc: &str) -> Vec<f64> {
        let k = self.n_topics;
        let ws: Vec<usize> = remove_stopwords(&words(doc))
            .iter()
            .filter_map(|w| self.vocab.iter().position(|v| v == w))
            .collect();
        let phis: Vec<Vec<f64>> = (0..k).map(|t| self.topic_word(t)).collect();
        let mut theta = vec![1.0 / k as f64; k];
        for _ in 0..50 {
            let mut acc = vec![self.alpha; k];
            for &w in &ws {
                let r: Vec<f64> = (0..k).map(|t| theta[t] * phis[t][w]).collect();
                let s: f64 = r.iter().sum();
                for t in 0..k {
                    acc[t] += r[t] / s.max(1e-300);
                }
            }
            let s: f64 = acc.iter().sum();
            theta = acc.iter().map(|a| a / s).collect();
        }
        theta
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separates_two_themes() {
        let mut rng = Rng::new(0);
        let sport = ["goal", "match", "team", "score", "player"];
        let food = ["pizza", "pasta", "cheese", "sauce", "oven"];
        let corpus: Vec<String> = (0..60)
            .map(|i| {
                let src = if i % 2 == 0 { &sport } else { &food };
                (0..12)
                    .map(|_| src[rng.gen_range(5)])
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let mut lda = Lda::new(2);
        lda.iterations = 100;
        lda.fit(&corpus);
        let t0 = lda.top_words(0, 5);
        let pure = t0.iter().all(|w| sport.contains(&w.as_str()))
            || t0.iter().all(|w| food.contains(&w.as_str()));
        assert!(pure, "{t0:?}");
        let th = lda.transform("pizza cheese oven sauce");
        assert!(th.iter().cloned().fold(0.0, f64::max) > 0.8);
    }
}
