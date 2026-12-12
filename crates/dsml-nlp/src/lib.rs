//! # dsml-nlp
//!
//! Classical and subword NLP in pure Rust:
//!
//! * [`text`] — Unicode-aware normalisation, word/sentence tokenisation, n-grams, stop words
//! * [`stem`] — Porter stemmer (Porter 1980)
//! * [`subword`] — byte-pair encoding (train / encode / decode) and WordPiece
//! * [`embeddings`] — word2vec skip-gram with negative sampling
//! * [`tagging`] — averaged-perceptron sequence tagger (POS / NER style)
//! * [`topics`] — LDA with collapsed Gibbs sampling
//! * [`retrieval`] — BM25, cosine / Jaccard similarity, Levenshtein distance
//! * [`extract`] — RAKE and TextRank keywords, TextRank extractive summarisation
//! * [`sentiment`] — lexicon-based sentiment with negation and intensifiers
//! * [`classify`] — TF-IDF + linear model text classifier

pub mod classify;
pub mod embeddings;
pub mod extract;
pub mod hf_tokenizer;
pub mod retrieval;
pub mod sentiment;
pub mod stem;
pub mod subword;
pub mod tagging;
pub mod text;
pub mod topics;
