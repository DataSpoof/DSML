//! Tokenizers for language models.

use dsml_core::{DsmlError, Result};

pub trait Tokenizer {
    fn encode(&self, text: &str) -> Vec<usize>;
    fn decode(&self, ids: &[usize]) -> String;
    fn vocab_size(&self) -> usize;
}

/// Character-level tokenizer; id 0 is `<unk>`.
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct CharTokenizer {
    pub chars: Vec<char>,
}
impl CharTokenizer {
    pub fn fit(corpus: &str) -> Self {
        let mut c: Vec<char> = corpus.chars().collect();
        c.sort_unstable();
        c.dedup();
        CharTokenizer { chars: c }
    }
    pub fn to_text(&self) -> String {
        self.chars.iter().collect()
    }
    pub fn from_text(s: &str) -> Result<Self> {
        let t = CharTokenizer {
            chars: s.chars().collect(),
        };
        if t.chars.windows(2).any(|w| w[0] >= w[1]) {
            return Err(DsmlError::invalid(
                "char vocabulary must be sorted and unique",
            ));
        }
        Ok(t)
    }
}
impl Tokenizer for CharTokenizer {
    fn encode(&self, text: &str) -> Vec<usize> {
        text.chars()
            .map(|c| self.chars.binary_search(&c).map(|i| i + 1).unwrap_or(0))
            .collect()
    }
    fn decode(&self, ids: &[usize]) -> String {
        ids.iter()
            .map(|&i| {
                if i == 0 {
                    '\u{fffd}'
                } else {
                    self.chars.get(i - 1).copied().unwrap_or('\u{fffd}')
                }
            })
            .collect()
    }
    fn vocab_size(&self) -> usize {
        self.chars.len() + 1
    }
}

impl Tokenizer for dsml_nlp::subword::Bpe {
    fn encode(&self, text: &str) -> Vec<usize> {
        dsml_nlp::subword::Bpe::encode(self, text)
    }
    fn decode(&self, ids: &[usize]) -> String {
        dsml_nlp::subword::Bpe::decode(self, ids)
    }
    fn vocab_size(&self) -> usize {
        dsml_nlp::subword::Bpe::vocab_size(self)
    }
}
