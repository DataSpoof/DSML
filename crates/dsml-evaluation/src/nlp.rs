//! NLP / speech metrics: BLEU, ROUGE-N, ROUGE-L, METEOR (exact-match variant),
//! BERTScore (from supplied token embeddings), perplexity, WER, CER.

use std::collections::HashMap;

fn ngrams(tokens: &[&str], n: usize) -> HashMap<Vec<String>, usize> {
    let mut m = HashMap::new();
    if tokens.len() >= n {
        for w in tokens.windows(n) {
            *m.entry(w.iter().map(|s| s.to_string()).collect())
                .or_insert(0) += 1;
        }
    }
    m
}

fn tok(s: &str) -> Vec<&str> {
    s.split_whitespace().collect()
}

/// Corpus BLEU (up to 4-grams, uniform weights, brevity penalty). Each hypothesis may
/// have several references. Uses add-one smoothing for higher-order n-grams with zero matches.
pub fn bleu(hypotheses: &[&str], references: &[Vec<&str>], max_n: usize) -> f64 {
    let mut matches = vec![0.0; max_n];
    let mut totals = vec![0.0; max_n];
    let (mut hyp_len, mut ref_len) = (0.0, 0.0);
    for (h, refs) in hypotheses.iter().zip(references) {
        let ht = tok(h);
        hyp_len += ht.len() as f64;
        let closest = refs
            .iter()
            .map(|r| tok(r).len())
            .min_by_key(|l| (*l as i64 - ht.len() as i64).abs())
            .unwrap_or(0);
        ref_len += closest as f64;
        for n in 1..=max_n {
            let hc = ngrams(&ht, n);
            let mut max_ref: HashMap<Vec<String>, usize> = HashMap::new();
            for r in refs {
                for (g, c) in ngrams(&tok(r), n) {
                    let e = max_ref.entry(g).or_insert(0);
                    *e = (*e).max(c);
                }
            }
            for (g, c) in &hc {
                matches[n - 1] += (*c).min(*max_ref.get(g).unwrap_or(&0)) as f64;
            }
            totals[n - 1] += ht.len().saturating_sub(n - 1) as f64;
        }
    }
    if hyp_len == 0.0 {
        return 0.0;
    }
    let mut log_p = 0.0;
    for n in 0..max_n {
        let (m, t) = if n > 0 && matches[n] == 0.0 {
            (matches[n] + 1.0, totals[n] + 1.0)
        } else {
            (matches[n], totals[n])
        };
        if m == 0.0 || t == 0.0 {
            return 0.0;
        }
        log_p += (m / t).ln() / max_n as f64;
    }
    let bp = if hyp_len > ref_len {
        1.0
    } else {
        (1.0 - ref_len / hyp_len).exp()
    };
    bp * log_p.exp()
}

/// ROUGE-N (precision, recall, F1).
pub fn rouge_n(hypothesis: &str, reference: &str, n: usize) -> (f64, f64, f64) {
    let (h, r) = (ngrams(&tok(hypothesis), n), ngrams(&tok(reference), n));
    let overlap: usize = h
        .iter()
        .map(|(g, c)| (*c).min(*r.get(g).unwrap_or(&0)))
        .sum();
    let (hs, rs) = (
        h.values().sum::<usize>() as f64,
        r.values().sum::<usize>() as f64,
    );
    prf(overlap as f64, hs, rs)
}

fn prf(overlap: f64, hyp: f64, refr: f64) -> (f64, f64, f64) {
    let p = if hyp == 0.0 { 0.0 } else { overlap / hyp };
    let r = if refr == 0.0 { 0.0 } else { overlap / refr };
    let f = if p + r == 0.0 {
        0.0
    } else {
        2.0 * p * r / (p + r)
    };
    (p, r, f)
}

fn lcs(a: &[&str], b: &[&str]) -> usize {
    let mut dp = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            dp[i][j] = if a[i - 1] == b[j - 1] {
                dp[i - 1][j - 1] + 1
            } else {
                dp[i - 1][j].max(dp[i][j - 1])
            };
        }
    }
    dp[a.len()][b.len()]
}

/// ROUGE-L (precision, recall, F1) via longest common subsequence.
pub fn rouge_l(hypothesis: &str, reference: &str) -> (f64, f64, f64) {
    let (h, r) = (tok(hypothesis), tok(reference));
    prf(lcs(&h, &r) as f64, h.len() as f64, r.len() as f64)
}

/// METEOR with exact unigram matching (no stemming/synonyms): harmonic mean weighted
/// towards recall, with a fragmentation penalty based on matched chunks.
pub fn meteor(hypothesis: &str, reference: &str) -> f64 {
    let h = tok(hypothesis);
    let r = tok(reference);
    let mut used = vec![false; r.len()];
    let mut alignment: Vec<(usize, usize)> = Vec::new();
    for (i, w) in h.iter().enumerate() {
        if let Some(j) = (0..r.len()).find(|&j| !used[j] && r[j] == *w) {
            used[j] = true;
            alignment.push((i, j));
        }
    }
    let m = alignment.len() as f64;
    if m == 0.0 {
        return 0.0;
    }
    let p = m / h.len() as f64;
    let rc = m / r.len() as f64;
    let fmean = 10.0 * p * rc / (rc + 9.0 * p);
    let mut chunks = 1.0;
    for w in alignment.windows(2) {
        if !(w[1].0 == w[0].0 + 1 && w[1].1 == w[0].1 + 1) {
            chunks += 1.0;
        }
    }
    let penalty = 0.5 * (chunks / m).powi(3);
    fmean * (1.0 - penalty)
}

/// BERTScore-style F1 from contextual token embeddings (greedy cosine matching).
pub fn bertscore_f1(hyp_embeddings: &[Vec<f64>], ref_embeddings: &[Vec<f64>]) -> f64 {
    if hyp_embeddings.is_empty() || ref_embeddings.is_empty() {
        return 0.0;
    }
    let best = |a: &[Vec<f64>], b: &[Vec<f64>]| {
        a.iter()
            .map(|x| {
                b.iter()
                    .map(|y| dsml_core::matrix::cosine_similarity(x, y))
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .sum::<f64>()
            / a.len() as f64
    };
    let p = best(hyp_embeddings, ref_embeddings);
    let r = best(ref_embeddings, hyp_embeddings);
    if p + r == 0.0 {
        0.0
    } else {
        2.0 * p * r / (p + r)
    }
}

/// Perplexity from per-token natural-log probabilities.
pub fn perplexity(token_log_probs: &[f64]) -> f64 {
    if token_log_probs.is_empty() {
        return f64::INFINITY;
    }
    (-token_log_probs.iter().sum::<f64>() / token_log_probs.len() as f64).exp()
}

fn edit_distance<T: PartialEq>(a: &[T], b: &[T]) -> usize {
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

/// Word error rate.
pub fn word_error_rate(hypothesis: &str, reference: &str) -> f64 {
    let r = tok(reference);
    if r.is_empty() {
        return if tok(hypothesis).is_empty() { 0.0 } else { 1.0 };
    }
    edit_distance(&tok(hypothesis), &r) as f64 / r.len() as f64
}

/// Character error rate.
pub fn char_error_rate(hypothesis: &str, reference: &str) -> f64 {
    let r: Vec<char> = reference.chars().collect();
    if r.is_empty() {
        return 0.0;
    }
    edit_distance(&hypothesis.chars().collect::<Vec<_>>(), &r) as f64 / r.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn values() {
        let b = bleu(
            &["the cat sat on the mat"],
            &[vec!["the cat sat on the mat"]],
            4,
        );
        assert!((b - 1.0).abs() < 1e-12);
        assert!(bleu(&["the cat"], &[vec!["the cat sat on the mat"]], 4) < 0.5);
        let (_, r, f) = rouge_n(
            "the cat was found under the bed",
            "the cat was under the bed",
            1,
        );
        assert!((r - 1.0).abs() < 1e-12 && f > 0.9);
        let (_, _, fl) = rouge_l("police killed the gunman", "police kill the gunman");
        assert!((fl - 0.75).abs() < 1e-12);
        assert!((word_error_rate("the cat sat", "the cat sat down") - 0.25).abs() < 1e-12);
        assert!((char_error_rate("kitten", "sitting") - 3.0 / 7.0).abs() < 1e-12);
        assert!((perplexity(&[(0.25f64).ln(); 4]) - 4.0).abs() < 1e-9);
        assert!(meteor("the cat sat on the mat", "the cat sat on the mat") > 0.99);
        assert!((bertscore_f1(&[vec![1.0, 0.0]], &[vec![1.0, 0.0]]) - 1.0).abs() < 1e-12);
    }
}
