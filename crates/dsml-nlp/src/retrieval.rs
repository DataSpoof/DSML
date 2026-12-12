//! Lexical retrieval and string similarity: Okapi BM25, cosine / Jaccard similarity,
//! Levenshtein distance.

use crate::stem::porter_stem;
use crate::text::{remove_stopwords, words};
use std::collections::HashMap;

/// Analyzer used by BM25: lowercase words, stop-word removal, Porter stemming.
pub fn analyze(doc: &str) -> Vec<String> {
    remove_stopwords(&words(doc))
        .iter()
        .map(|w| porter_stem(w))
        .collect()
}

/// Okapi BM25 index.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Bm25 {
    pub k1: f64,
    pub b: f64,
    docs: Vec<HashMap<String, f64>>,
    lens: Vec<f64>,
    avgdl: f64,
    df: HashMap<String, f64>,
}
impl Bm25 {
    pub fn new(corpus: &[String]) -> Self {
        let docs: Vec<HashMap<String, f64>> = corpus
            .iter()
            .map(|d| {
                let mut m = HashMap::new();
                for t in analyze(d) {
                    *m.entry(t).or_insert(0.0) += 1.0;
                }
                m
            })
            .collect();
        let lens: Vec<f64> = docs.iter().map(|m| m.values().sum()).collect();
        let avgdl = lens.iter().sum::<f64>() / lens.len().max(1) as f64;
        let mut df = HashMap::new();
        for m in &docs {
            for t in m.keys() {
                *df.entry(t.clone()).or_insert(0.0) += 1.0;
            }
        }
        Bm25 {
            k1: 1.5,
            b: 0.75,
            docs,
            lens,
            avgdl,
            df,
        }
    }
    pub fn score(&self, query: &str, doc: usize) -> f64 {
        let n = self.docs.len() as f64;
        analyze(query)
            .iter()
            .map(|t| {
                let f = *self.docs[doc].get(t).unwrap_or(&0.0);
                if f == 0.0 {
                    return 0.0;
                }
                let df = self.df[t];
                let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
                idf * f * (self.k1 + 1.0)
                    / (f + self.k1 * (1.0 - self.b + self.b * self.lens[doc] / self.avgdl))
            })
            .sum()
    }
    /// Top-k (doc index, score), best first.
    pub fn search(&self, query: &str, k: usize) -> Vec<(usize, f64)> {
        let mut s: Vec<(usize, f64)> = (0..self.docs.len())
            .map(|i| (i, self.score(query, i)))
            .filter(|x| x.1 > 0.0)
            .collect();
        s.sort_by(|a, b| b.1.partial_cmp(&a.1).expect("finite"));
        s.truncate(k);
        s
    }
}

pub fn jaccard(a: &str, b: &str) -> f64 {
    let sa: std::collections::HashSet<String> = words(a).into_iter().collect();
    let sb: std::collections::HashSet<String> = words(b).into_iter().collect();
    let u = sa.union(&sb).count();
    if u == 0 {
        1.0
    } else {
        sa.intersection(&sb).count() as f64 / u as f64
    }
}

/// Cosine similarity of bag-of-words term-frequency vectors.
pub fn cosine_text(a: &str, b: &str) -> f64 {
    let tf = |s: &str| {
        let mut m: HashMap<String, f64> = HashMap::new();
        for w in words(s) {
            *m.entry(w).or_default() += 1.0;
        }
        m
    };
    let (ma, mb) = (tf(a), tf(b));
    let dot: f64 = ma.iter().map(|(k, v)| v * mb.get(k).unwrap_or(&0.0)).sum();
    let n = ma.values().map(|v| v * v).sum::<f64>().sqrt()
        * mb.values().map(|v| v * v).sum::<f64>().sqrt();
    if n > 0.0 {
        dot / n
    } else {
        0.0
    }
}

/// Levenshtein edit distance (unit costs) over Unicode scalar values.
pub fn levenshtein(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            cur[j] = (prev[j] + 1)
                .min(cur[j - 1] + 1)
                .min(prev[j - 1] + usize::from(a[i - 1] != b[j - 1]));
        }
        prev = cur;
    }
    prev[b.len()]
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bm25_and_similarity() {
        let corpus: Vec<String> = [
            "Rust is a systems programming language",
            "Python is popular for machine learning",
            "Machine learning models learn from data",
            "The cat sat on the mat",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let idx = Bm25::new(&corpus);
        let r = idx.search("learning machines", 2);
        assert_eq!(r.len(), 2);
        assert!(r.iter().all(|(i, _)| *i == 1 || *i == 2));
        assert!(idx.search("rust programs", 1)[0].0 == 0);
        assert_eq!(levenshtein("kitten", "sitting"), 3);
        assert!((jaccard("a b c", "b c d") - 0.5).abs() < 1e-12);
        assert!(cosine_text("red apple", "red apple") > 0.999);
    }
}
