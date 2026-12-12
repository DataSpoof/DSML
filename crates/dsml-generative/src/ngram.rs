//! Interpolated absolute-discounting n-gram language model (Kneser–Ney continuation counts for the unigram base).

use dsml_core::{DsmlError, Result, Rng};
use std::collections::{HashMap, HashSet};

pub const BOS: &str = "<s>";
pub const EOS: &str = "</s>";

#[derive(Clone, Debug, dsml_derive::State)]
pub struct NGramLm {
    pub n: usize,
    pub discount: f64,
    counts: Vec<HashMap<Vec<String>, HashMap<String, f64>>>,
    continuation: HashMap<String, f64>,
    total_continuation: f64,
    vocab: Vec<String>,
}

impl NGramLm {
    pub fn new(n: usize) -> Self {
        NGramLm {
            n: n.max(1),
            discount: 0.75,
            counts: vec![HashMap::new(); n.max(1)],
            continuation: HashMap::new(),
            total_continuation: 0.0,
            vocab: vec![],
        }
    }
    fn pad(&self, sent: &[String]) -> Vec<String> {
        let mut s = vec![BOS.to_string(); self.n - 1];
        s.extend_from_slice(sent);
        s.push(EOS.to_string());
        s
    }
    /// Fit on tokenised sentences.
    pub fn fit(&mut self, sentences: &[Vec<String>]) {
        let mut vocab = HashSet::new();
        let mut left_ctx: HashMap<String, HashSet<String>> = HashMap::new();
        for sent in sentences {
            let s = self.pad(sent);
            for i in self.n - 1..s.len() {
                vocab.insert(s[i].clone());
                for order in 0..self.n {
                    let ctx = s[i - order..i].to_vec();
                    *self.counts[order]
                        .entry(ctx)
                        .or_default()
                        .entry(s[i].clone())
                        .or_default() += 1.0;
                }
                left_ctx
                    .entry(s[i].clone())
                    .or_default()
                    .insert(s[i - 1.min(i)].clone());
            }
        }
        self.continuation = left_ctx
            .into_iter()
            .map(|(w, c)| (w, c.len() as f64))
            .collect();
        self.total_continuation = self.continuation.values().sum();
        let mut v: Vec<String> = vocab.into_iter().collect();
        v.sort();
        self.vocab = v;
    }
    /// P(word | context) with interpolation down to the continuation unigram and a uniform floor.
    pub fn prob(&self, context: &[String], word: &str) -> f64 {
        let v = self.vocab.len().max(1) as f64;
        let mut p = 0.1 / v
            + 0.9 * self.continuation.get(word).copied().unwrap_or(0.0)
                / self.total_continuation.max(1.0);
        let start = context.len().saturating_sub(self.n - 1);
        let ctx = &context[start..];
        for order in 1..self.n {
            if ctx.len() < order {
                break;
            }
            let c = ctx[ctx.len() - order..].to_vec();
            if let Some(m) = self.counts[order].get(&c) {
                let total: f64 = m.values().sum();
                let types = m.len() as f64;
                let cw = m.get(word).copied().unwrap_or(0.0);
                p = (cw - self.discount).max(0.0) / total + self.discount * types / total * p;
            }
        }
        p
    }
    /// Per-token perplexity on held-out sentences.
    pub fn perplexity(&self, sentences: &[Vec<String>]) -> f64 {
        let (mut ll, mut n) = (0.0, 0usize);
        for sent in sentences {
            let s = self.pad(sent);
            for i in self.n - 1..s.len() {
                ll += self.prob(&s[..i], &s[i]).ln();
                n += 1;
            }
        }
        (-ll / n.max(1) as f64).exp()
    }
    /// Sample a sentence (stops at `</s>` or `max_len`), with temperature.
    pub fn generate(
        &self,
        prompt: &[String],
        max_len: usize,
        temperature: f64,
        seed: u64,
    ) -> Result<Vec<String>> {
        if self.vocab.is_empty() {
            return Err(DsmlError::not_fitted("NGramLm"));
        }
        let mut rng = Rng::new(seed);
        let mut ctx: Vec<String> = vec![BOS.to_string(); self.n - 1];
        ctx.extend_from_slice(prompt);
        let mut out = prompt.to_vec();
        for _ in 0..max_len {
            let w: Vec<f64> = self
                .vocab
                .iter()
                .map(|v| self.prob(&ctx, v).powf(1.0 / temperature.max(1e-3)))
                .collect();
            let tok = self.vocab[rng.weighted_index(&w)].clone();
            if tok == EOS {
                break;
            }
            ctx.push(tok.clone());
            out.push(tok);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn toks(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }
    #[test]
    fn trigram_lm() {
        let corpus: Vec<Vec<String>> = [
            "the cat sat on the mat",
            "the dog sat on the rug",
            "a cat sat on a mat",
            "the cat ate the fish",
        ]
        .iter()
        .map(|s| toks(s))
        .collect();
        let mut lm = NGramLm::new(3);
        lm.fit(&corpus);
        let total: f64 = lm.vocab.iter().map(|w| lm.prob(&toks("the cat"), w)).sum();
        assert!((total - 1.0).abs() < 0.05, "{total}");
        assert!(lm.prob(&toks("cat sat"), "on") > 0.5);
        let ppl_in = lm.perplexity(&corpus);
        let ppl_out = lm.perplexity(&[toks("mat the on sat cat")]);
        assert!(ppl_in < ppl_out);
        let g = lm.generate(&toks("the"), 10, 0.5, 1).unwrap();
        assert_eq!(g[0], "the");
        let mut uni = NGramLm::new(1);
        uni.fit(&corpus);
        assert!(uni.perplexity(&corpus) > ppl_in);
    }
}
