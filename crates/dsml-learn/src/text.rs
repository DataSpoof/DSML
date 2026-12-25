//! Text feature extraction: CountVectorizer, TfidfVectorizer, HashingVectorizer.
//!
//! Documents are `&[String]`; output is a dense [`Matrix`] (documents × vocabulary).
//! Tokenisation: lowercase, split on non-alphanumeric, optional stop words, word
//! n-grams or character n-grams. Vocabulary size is capped (`max_features`) so
//! untrusted corpora cannot exhaust memory.

use dsml_core::{DsmlError, Matrix, Result};
use std::collections::{BTreeMap, HashMap};

/// A small English stop-word list.
pub const ENGLISH_STOP_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have", "he",
    "her", "his", "i", "in", "is", "it", "its", "of", "on", "or", "our", "she", "so", "that",
    "the", "their", "them", "there", "they", "this", "to", "was", "we", "were", "will", "with",
    "you", "your",
];

/// Lowercased alphanumeric tokens.
pub fn tokenize(doc: &str) -> Vec<String> {
    doc.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_lowercase())
        .collect()
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct CountVectorizer {
    /// (min_n, max_n) n-gram range.
    pub ngram_range: (usize, usize),
    /// "word" or "char" (character n-grams within the whole lowercased doc).
    pub analyzer: String,
    pub stop_words: bool,
    pub min_df: usize,
    /// Drop terms appearing in more than this fraction of documents.
    pub max_df: f64,
    pub max_features: Option<usize>,
    pub binary: bool,
    pub vocabulary_: BTreeMap<String, usize>,
}
impl Default for CountVectorizer {
    fn default() -> Self {
        CountVectorizer {
            ngram_range: (1, 1),
            analyzer: "word".into(),
            stop_words: false,
            min_df: 1,
            max_df: 1.0,
            max_features: Some(100_000),
            binary: false,
            vocabulary_: BTreeMap::new(),
        }
    }
}
impl CountVectorizer {
    pub fn new() -> Self {
        Self::default()
    }
    /// Terms of a single document (with n-grams).
    pub fn analyze(&self, doc: &str) -> Vec<String> {
        let (lo, hi) = (
            self.ngram_range.0.max(1),
            self.ngram_range.1.max(self.ngram_range.0.max(1)),
        );
        if self.analyzer == "char" {
            let chars: Vec<char> = doc.to_lowercase().chars().collect();
            let mut out = vec![];
            for n in lo..=hi {
                for w in chars.windows(n) {
                    out.push(w.iter().collect());
                }
            }
            return out;
        }
        let mut toks = tokenize(doc);
        if self.stop_words {
            toks.retain(|t| !ENGLISH_STOP_WORDS.contains(&t.as_str()));
        }
        let mut out = vec![];
        for n in lo..=hi {
            for w in toks.windows(n) {
                out.push(w.join(" "));
            }
        }
        out
    }
    /// Terms of every document, analysed in parallel (input order is kept).
    fn analyze_all(&self, docs: &[String]) -> Vec<Vec<String>> {
        let threads = if docs.len() >= 256 {
            dsml_core::parallel::default_threads()
        } else {
            1
        };
        dsml_core::parallel::par_map(docs, threads, |d| self.analyze(d))
    }
    pub fn fit(&mut self, docs: &[String]) -> Result<()> {
        let terms = self.analyze_all(docs);
        self.fit_analyzed(&terms)
    }
    fn fit_analyzed(&mut self, docs: &[Vec<String>]) -> Result<()> {
        let mut df: HashMap<&str, usize> = HashMap::new();
        let mut tf: HashMap<&str, usize> = HashMap::new();
        for terms in docs {
            let mut seen = std::collections::HashSet::new();
            for t in terms {
                *tf.entry(t).or_default() += 1;
                if seen.insert(t.as_str()) {
                    *df.entry(t).or_default() += 1;
                }
            }
        }
        let n = docs.len().max(1) as f64;
        let mut terms: Vec<(String, usize)> = df
            .into_iter()
            .filter(|(_, c)| *c >= self.min_df && (*c as f64) / n <= self.max_df)
            .map(|(t, _)| (t.to_string(), tf[t]))
            .collect();
        if terms.is_empty() {
            return Err(DsmlError::invalid(
                "CountVectorizer: empty vocabulary; documents may contain only stop words",
            ));
        }
        if let Some(m) = self.max_features {
            terms.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            terms.truncate(m);
        }
        let mut names: Vec<String> = terms.into_iter().map(|t| t.0).collect();
        names.sort();
        self.vocabulary_ = names.into_iter().enumerate().map(|(i, t)| (t, i)).collect();
        Ok(())
    }
    pub fn transform(&self, docs: &[String]) -> Result<Matrix> {
        if self.vocabulary_.is_empty() {
            return Err(DsmlError::not_fitted("CountVectorizer"));
        }
        Ok(self.transform_analyzed(&self.analyze_all(docs)))
    }
    fn transform_analyzed(&self, docs: &[Vec<String>]) -> Matrix {
        let cols = self.vocabulary_.len();
        let index: HashMap<&str, usize> = self
            .vocabulary_
            .iter()
            .map(|(t, &i)| (t.as_str(), i))
            .collect();
        let mut m = Matrix::zeros(docs.len(), cols);
        if cols == 0 {
            return m;
        }
        let rows_per = docs
            .len()
            .div_ceil(dsml_core::parallel::default_threads() * 4)
            .max(64);
        dsml_core::parallel::par_chunks_mut(m.as_mut_slice(), rows_per * cols, |b, block| {
            for (r, row) in block.chunks_mut(cols).enumerate() {
                for t in &docs[b * rows_per + r] {
                    if let Some(&c) = index.get(t.as_str()) {
                        row[c] = if self.binary { 1.0 } else { row[c] + 1.0 };
                    }
                }
            }
        });
        m
    }
    pub fn fit_transform(&mut self, docs: &[String]) -> Result<Matrix> {
        let terms = self.analyze_all(docs);
        self.fit_analyzed(&terms)?;
        Ok(self.transform_analyzed(&terms))
    }
    pub fn feature_names_out(&self) -> Vec<String> {
        self.vocabulary_.keys().cloned().collect()
    }
}

/// TF-IDF: counts × smoothed idf, optional sublinear tf, L2 row normalisation.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct TfidfVectorizer {
    pub counter: CountVectorizer,
    pub sublinear_tf: bool,
    pub smooth_idf: bool,
    pub norm_l2: bool,
    pub idf_: Vec<f64>,
}
impl Default for TfidfVectorizer {
    fn default() -> Self {
        TfidfVectorizer {
            counter: CountVectorizer::default(),
            sublinear_tf: false,
            smooth_idf: true,
            norm_l2: true,
            idf_: vec![],
        }
    }
}
impl TfidfVectorizer {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn fit(&mut self, docs: &[String]) -> Result<()> {
        let terms = self.counter.analyze_all(docs);
        self.fit_analyzed(&terms)
    }
    fn fit_analyzed(&mut self, docs: &[Vec<String>]) -> Result<()> {
        self.counter.fit_analyzed(docs)?;
        // document frequency of each vocabulary term (a term counts once per document)
        let voc = &self.counter.vocabulary_;
        let mut df = vec![0usize; voc.len()];
        let mut seen = vec![usize::MAX; voc.len()];
        for (d, terms) in docs.iter().enumerate() {
            for t in terms {
                if let Some(&j) = voc.get(t) {
                    if seen[j] != d {
                        seen[j] = d;
                        df[j] += 1;
                    }
                }
            }
        }
        let smooth = f64::from(u8::from(self.smooth_idf));
        let n = docs.len() as f64 + smooth;
        self.idf_ = df
            .iter()
            .map(|&c| (n / (c as f64 + smooth)).ln() + 1.0)
            .collect();
        Ok(())
    }
    pub fn transform(&self, docs: &[String]) -> Result<Matrix> {
        let mut m = self.counter.transform(docs)?;
        self.weight(&mut m);
        Ok(m)
    }
    /// Counts → tf-idf (optionally sublinear tf and L2-normalised rows), rows in parallel.
    fn weight(&self, m: &mut Matrix) {
        let cols = m.ncols();
        if cols == 0 {
            return;
        }
        let rows_per = m
            .nrows()
            .div_ceil(dsml_core::parallel::default_threads() * 4)
            .max(64);
        dsml_core::parallel::par_chunks_mut(m.as_mut_slice(), rows_per * cols, |_, block| {
            for row in block.chunks_mut(cols) {
                for (j, v) in row.iter_mut().enumerate() {
                    if *v > 0.0 {
                        let tf = if self.sublinear_tf { 1.0 + v.ln() } else { *v };
                        *v = tf * self.idf_[j];
                    }
                }
                if self.norm_l2 {
                    let n = row.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if n > 0.0 {
                        row.iter_mut().for_each(|v| *v /= n);
                    }
                }
            }
        });
    }
    pub fn fit_transform(&mut self, docs: &[String]) -> Result<Matrix> {
        let terms = self.counter.analyze_all(docs);
        self.fit_analyzed(&terms)?;
        let mut m = self.counter.transform_analyzed(&terms);
        self.weight(&mut m);
        Ok(m)
    }
    pub fn feature_names_out(&self) -> Vec<String> {
        self.counter.feature_names_out()
    }
}

/// Stateless hashing trick (FNV-1a), signed to reduce collision bias.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct HashingVectorizer {
    pub n_features: usize,
    pub analyzer: CountVectorizer,
    pub alternate_sign: bool,
}
impl HashingVectorizer {
    pub fn new(n_features: usize) -> Self {
        HashingVectorizer {
            n_features: n_features.max(1),
            analyzer: CountVectorizer::default(),
            alternate_sign: true,
        }
    }
    fn fnv(s: &str) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in s.bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }
    pub fn transform(&self, docs: &[String]) -> Matrix {
        let mut m = Matrix::zeros(docs.len(), self.n_features);
        for (r, d) in docs.iter().enumerate() {
            for t in self.analyzer.analyze(d) {
                let h = Self::fnv(&t);
                let c = (h % self.n_features as u64) as usize;
                let s = if self.alternate_sign && (h >> 63) == 1 {
                    -1.0
                } else {
                    1.0
                };
                m.set(r, c, m.get(r, c) + s);
            }
        }
        m
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vectorizers() {
        let docs: Vec<String> = ["the cat sat", "the dog sat", "cats and dogs"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let mut cv = CountVectorizer {
            stop_words: true,
            ..Default::default()
        };
        let m = cv.fit_transform(&docs).unwrap();
        assert_eq!(
            cv.feature_names_out(),
            vec!["cat", "cats", "dog", "dogs", "sat"]
        );
        assert_eq!(m.row(0), &[1.0, 0.0, 0.0, 0.0, 1.0]);
        let mut bi = CountVectorizer {
            ngram_range: (1, 2),
            ..Default::default()
        };
        bi.fit(&docs).unwrap();
        assert!(bi.vocabulary_.contains_key("cat sat"));
        let mut tf = TfidfVectorizer::new();
        let t = tf.fit_transform(&docs).unwrap();
        assert!((t.row(0).iter().map(|v| v * v).sum::<f64>() - 1.0).abs() < 1e-12);
        let the = tf.counter.vocabulary_["the"];
        let cat = tf.counter.vocabulary_["cat"];
        assert!(t.get(0, cat) > t.get(0, the));
        let h = HashingVectorizer::new(16).transform(&docs);
        assert_eq!(h.shape(), (3, 16));
        let mut ch = CountVectorizer {
            analyzer: "char".into(),
            ngram_range: (2, 2),
            ..Default::default()
        };
        ch.fit(&docs).unwrap();
        assert!(ch.vocabulary_.contains_key("ca"));
    }
}
