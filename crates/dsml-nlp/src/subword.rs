//! Subword tokenisers: byte-pair encoding (Sennrich et al. 2016) and WordPiece.

use crate::text::words;
use dsml_core::{DsmlError, Result};
use std::collections::{BTreeMap, HashMap};

const EOW: &str = "</w>";

/// Special tokens shared by the tokenisers.
pub const PAD: &str = "<pad>";
pub const UNK: &str = "<unk>";
pub const BOS: &str = "<bos>";
pub const EOS: &str = "<eos>";

/// Character-level BPE with an end-of-word marker.
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct Bpe {
    /// Merge rules in priority order.
    pub merges: Vec<(String, String)>,
    ranks: HashMap<(String, String), usize>,
    pub vocab: BTreeMap<String, usize>,
    pub id_to_token: Vec<String>,
}

impl Bpe {
    /// Learn up to `vocab_size` tokens from a corpus.
    pub fn train(corpus: &[String], vocab_size: usize) -> Bpe {
        let mut freq: HashMap<String, usize> = HashMap::new();
        for d in corpus {
            for w in words(d) {
                *freq.entry(w).or_default() += 1;
            }
        }
        let mut seqs: Vec<(Vec<String>, usize)> = freq
            .into_iter()
            .map(|(w, f)| {
                let mut s: Vec<String> = w.chars().map(|c| c.to_string()).collect();
                s.push(EOW.into());
                (s, f)
            })
            .collect();
        seqs.sort();
        let mut symbols: std::collections::BTreeSet<String> =
            seqs.iter().flat_map(|(s, _)| s.iter().cloned()).collect();
        let base = 4 + symbols.len();
        let mut merges = vec![];
        while base + merges.len() < vocab_size {
            let mut pairs: HashMap<(String, String), usize> = HashMap::new();
            for (s, f) in &seqs {
                for w in s.windows(2) {
                    *pairs.entry((w[0].clone(), w[1].clone())).or_default() += f;
                }
            }
            // deterministic: highest count, then lexicographic
            let best = pairs
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
            let ((a, b), c) = match best {
                Some(p) if p.1 >= 2 => p,
                _ => break,
            };
            let _ = c;
            let joined = format!("{a}{b}");
            for (s, _) in seqs.iter_mut() {
                let mut i = 0;
                let mut out = Vec::with_capacity(s.len());
                while i < s.len() {
                    if i + 1 < s.len() && s[i] == a && s[i + 1] == b {
                        out.push(joined.clone());
                        i += 2;
                    } else {
                        out.push(s[i].clone());
                        i += 1;
                    }
                }
                *s = out;
            }
            symbols.insert(joined);
            merges.push((a, b));
        }
        let mut bpe = Bpe {
            merges,
            ..Default::default()
        };
        let mut toks: Vec<String> = vec![PAD.into(), UNK.into(), BOS.into(), EOS.into()];
        toks.extend(symbols);
        bpe.id_to_token = toks;
        bpe.rebuild();
        bpe
    }
    fn rebuild(&mut self) {
        self.ranks = self
            .merges
            .iter()
            .enumerate()
            .map(|(i, m)| (m.clone(), i))
            .collect();
        self.vocab = self
            .id_to_token
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i))
            .collect();
    }
    /// Subword pieces of one word.
    pub fn tokenize_word(&self, word: &str) -> Vec<String> {
        let mut s: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        s.push(EOW.into());
        loop {
            let best = s
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| {
                    self.ranks
                        .get(&(w[0].clone(), w[1].clone()))
                        .map(|r| (*r, i))
                })
                .min();
            match best {
                Some((_, i)) => {
                    let j = format!("{}{}", s[i], s[i + 1]);
                    s.splice(i..i + 2, [j]);
                }
                None => return s,
            }
        }
    }
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        words(text)
            .iter()
            .flat_map(|w| self.tokenize_word(w))
            .collect()
    }
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let unk = self.vocab[UNK];
        self.tokenize(text)
            .iter()
            .map(|t| *self.vocab.get(t).unwrap_or(&unk))
            .collect()
    }
    pub fn decode(&self, ids: &[usize]) -> String {
        let s: String = ids
            .iter()
            .filter_map(|&i| self.id_to_token.get(i))
            .filter(|t| ![PAD, BOS, EOS].contains(&t.as_str()))
            .cloned()
            .collect();
        s.replace(EOW, " ").trim_end().to_string()
    }
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }
    /// Serialise as "a b" merge lines + token list (JSON-free, line based).
    pub fn to_text(&self) -> String {
        let mut s = String::from("#merges\n");
        for (a, b) in &self.merges {
            s.push_str(&format!("{a} {b}\n"));
        }
        s.push_str("#vocab\n");
        for t in &self.id_to_token {
            s.push_str(t);
            s.push('\n');
        }
        s
    }
    pub fn from_text(s: &str) -> Result<Bpe> {
        let mut bpe = Bpe::default();
        let mut section = "";
        for line in s.lines() {
            match line {
                "#merges" | "#vocab" => section = line,
                l if section == "#merges" => {
                    let (a, b) = l
                        .split_once(' ')
                        .ok_or_else(|| DsmlError::invalid(format!("bad merge line '{l}'")))?;
                    bpe.merges.push((a.into(), b.into()));
                }
                l if section == "#vocab" => bpe.id_to_token.push(l.into()),
                _ => return Err(DsmlError::invalid("BPE file must start with #merges")),
            }
        }
        if !bpe.id_to_token.iter().any(|t| t == UNK) {
            return Err(DsmlError::invalid("BPE vocab lacks <unk>"));
        }
        bpe.rebuild();
        Ok(bpe)
    }
}

/// WordPiece (greedy longest-match-first, continuation pieces prefixed with `##`).
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct WordPiece {
    pub vocab: BTreeMap<String, usize>,
    pub max_chars_per_word: usize,
}
impl WordPiece {
    pub fn from_vocab(tokens: &[String]) -> Self {
        WordPiece {
            vocab: tokens
                .iter()
                .enumerate()
                .map(|(i, t)| (t.clone(), i))
                .collect(),
            max_chars_per_word: 100,
        }
    }
    /// Derive a WordPiece vocabulary from BPE merges learned on the corpus.
    pub fn train(corpus: &[String], vocab_size: usize) -> Self {
        let bpe = Bpe::train(corpus, vocab_size);
        let mut toks: Vec<String> = vec![
            PAD.into(),
            UNK.into(),
            "[CLS]".into(),
            "[SEP]".into(),
            "[MASK]".into(),
        ];
        let mut set = std::collections::BTreeSet::new();
        for d in corpus {
            for w in words(d) {
                let pieces = bpe.tokenize_word(&w);
                for (i, p) in pieces.iter().enumerate() {
                    let p = p.trim_end_matches(EOW);
                    if p.is_empty() {
                        continue;
                    }
                    set.insert(if i == 0 {
                        p.to_string()
                    } else {
                        format!("##{p}")
                    });
                }
            }
        }
        for c in corpus
            .iter()
            .flat_map(|d| words(d))
            .flat_map(|w| w.chars().collect::<Vec<_>>())
        {
            set.insert(c.to_string());
            set.insert(format!("##{c}"));
        }
        toks.extend(set);
        Self::from_vocab(&toks)
    }
    pub fn tokenize_word(&self, w: &str) -> Vec<String> {
        let chars: Vec<char> = w.chars().collect();
        if chars.len() > self.max_chars_per_word {
            return vec![UNK.into()];
        }
        let mut out = vec![];
        let mut start = 0;
        while start < chars.len() {
            let mut end = chars.len();
            let mut found = None;
            while start < end {
                let sub: String = chars[start..end].iter().collect();
                let cand = if start > 0 { format!("##{sub}") } else { sub };
                if self.vocab.contains_key(&cand) {
                    found = Some(cand);
                    break;
                }
                end -= 1;
            }
            match found {
                Some(t) => {
                    out.push(t);
                    start = end;
                }
                None => return vec![UNK.into()],
            }
        }
        out
    }
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        words(text)
            .iter()
            .flat_map(|w| self.tokenize_word(w))
            .collect()
    }
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let unk = self.vocab.get(UNK).copied().unwrap_or(0);
        self.tokenize(text)
            .iter()
            .map(|t| *self.vocab.get(t).unwrap_or(&unk))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bpe_and_wordpiece() {
        let corpus: Vec<String> = [
            "low lower lowest",
            "newer newest wider",
            "low low lower newest",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let bpe = Bpe::train(&corpus, 40);
        assert!(!bpe.merges.is_empty());
        let ids = bpe.encode("lower newest");
        assert_eq!(bpe.decode(&ids), "lower newest");
        assert!(bpe.tokenize_word("lowest").len() < "lowest".len() + 1);
        let unseen = bpe.encode("zzz");
        assert!(unseen.contains(&bpe.vocab[UNK]));
        let back = Bpe::from_text(&bpe.to_text()).unwrap();
        assert_eq!(back.encode("lower newest"), ids);
        let wp = WordPiece::train(&corpus, 40);
        let t = wp.tokenize("lowest");
        assert!(!t.is_empty() && !t.contains(&UNK.to_string()));
        assert_eq!(t.concat().replace("##", ""), "lowest");
        assert_eq!(wp.tokenize("lowq"), vec![UNK.to_string()]);
    }
}
