//! Keyword extraction (RAKE, TextRank) and TextRank extractive summarisation.

use crate::retrieval::analyze;
use crate::text::{sentences, words, ENGLISH_STOP_WORDS};
use std::collections::HashMap;

/// RAKE (Rose et al. 2010): candidate phrases split by stop words / punctuation,
/// scored by summed word degree/frequency.
pub fn rake(text: &str, top_k: usize) -> Vec<(String, f64)> {
    let mut phrases: Vec<Vec<String>> = vec![];
    for s in sentences(text) {
        let mut cur = vec![];
        for tok in crate::text::word_tokenize(&crate::text::normalize(&s)) {
            let is_word = tok.chars().any(|c| c.is_alphanumeric());
            if !is_word || ENGLISH_STOP_WORDS.contains(&tok.as_str()) {
                if !cur.is_empty() {
                    phrases.push(std::mem::take(&mut cur));
                }
            } else {
                cur.push(tok);
            }
        }
        if !cur.is_empty() {
            phrases.push(cur);
        }
    }
    let mut freq: HashMap<&str, f64> = HashMap::new();
    let mut deg: HashMap<&str, f64> = HashMap::new();
    for p in &phrases {
        for w in p {
            *freq.entry(w).or_default() += 1.0;
            *deg.entry(w).or_default() += p.len() as f64;
        }
    }
    let mut scored: HashMap<String, f64> = HashMap::new();
    for p in &phrases {
        let s: f64 = p.iter().map(|w| deg[w.as_str()] / freq[w.as_str()]).sum();
        scored.insert(p.join(" "), s);
    }
    let mut v: Vec<(String, f64)> = scored.into_iter().collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).expect("finite").then(a.0.cmp(&b.0)));
    v.truncate(top_k);
    v
}

/// PageRank on a weighted, undirected graph given as adjacency matrix.
pub fn pagerank(adj: &[Vec<f64>], damping: f64, iters: usize) -> Vec<f64> {
    let n = adj.len();
    if n == 0 {
        return vec![];
    }
    let out: Vec<f64> = adj.iter().map(|r| r.iter().sum()).collect();
    let mut r = vec![1.0 / n as f64; n];
    for _ in 0..iters {
        let mut nr = vec![(1.0 - damping) / n as f64; n];
        for j in 0..n {
            if out[j] == 0.0 {
                for v in nr.iter_mut() {
                    *v += damping * r[j] / n as f64;
                }
                continue;
            }
            for i in 0..n {
                if adj[j][i] > 0.0 {
                    nr[i] += damping * r[j] * adj[j][i] / out[j];
                }
            }
        }
        r = nr;
    }
    r
}

/// TextRank keywords (Mihalcea & Tarau 2004): co-occurrence graph over content words.
pub fn textrank_keywords(text: &str, window: usize, top_k: usize) -> Vec<(String, f64)> {
    let toks: Vec<String> = words(text)
        .into_iter()
        .filter(|w| !ENGLISH_STOP_WORDS.contains(&w.as_str()) && w.len() > 2)
        .collect();
    let mut index: HashMap<String, usize> = HashMap::new();
    for t in &toks {
        let n = index.len();
        index.entry(t.clone()).or_insert(n);
    }
    let n = index.len();
    let mut adj = vec![vec![0.0; n]; n];
    for i in 0..toks.len() {
        for j in i + 1..(i + window).min(toks.len()) {
            let (a, b) = (index[&toks[i]], index[&toks[j]]);
            if a != b {
                adj[a][b] += 1.0;
                adj[b][a] += 1.0;
            }
        }
    }
    let r = pagerank(&adj, 0.85, 50);
    let mut v: Vec<(String, f64)> = index.into_iter().map(|(w, i)| (w, r[i])).collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).expect("finite").then(a.0.cmp(&b.0)));
    v.truncate(top_k);
    v
}

/// Extractive summary: the `n` most central sentences (TextRank), in original order.
pub fn summarize(text: &str, n: usize) -> Vec<String> {
    let sents = sentences(text);
    if sents.len() <= n {
        return sents;
    }
    let bags: Vec<Vec<String>> = sents.iter().map(|s| analyze(s)).collect();
    let m = sents.len();
    let mut adj = vec![vec![0.0; m]; m];
    for i in 0..m {
        for j in i + 1..m {
            let common = bags[i].iter().filter(|w| bags[j].contains(w)).count() as f64;
            let denom =
                ((bags[i].len().max(1) as f64).ln() + (bags[j].len().max(1) as f64).ln()).max(1e-9);
            let s = common / denom;
            adj[i][j] = s;
            adj[j][i] = s;
        }
    }
    let r = pagerank(&adj, 0.85, 50);
    let mut idx: Vec<usize> = (0..m).collect();
    idx.sort_by(|a, b| r[*b].partial_cmp(&r[*a]).expect("finite"));
    let mut keep: Vec<usize> = idx.into_iter().take(n).collect();
    keep.sort_unstable();
    keep.into_iter().map(|i| sents[i].clone()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    const TEXT: &str = "Machine learning is a field of artificial intelligence. Machine learning systems learn patterns from data. Deep learning is a subfield of machine learning based on neural networks. The weather today is sunny. Neural networks power modern machine learning.";
    #[test]
    fn keywords_and_summary() {
        let r = rake(TEXT, 3);
        assert!(
            r.iter().any(|(p, _)| p.contains("machine learning")),
            "{r:?}"
        );
        let tr = textrank_keywords(TEXT, 3, 3);
        assert!(
            tr.iter().any(|(w, _)| w == "learning" || w == "machine"),
            "{tr:?}"
        );
        let s = summarize(TEXT, 2);
        assert_eq!(s.len(), 2);
        assert!(!s.iter().any(|x| x.contains("weather")));
    }
}
