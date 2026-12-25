//! # dsml-llm
//!
//! Small-scale, fully transparent language-model tooling in pure Rust:
//!
//! * [`model`] — GPT-style decoder (training, KV-cached inference, LoRA, int8, low-bit weights, QAT, checkpoints)
//! * [`quant`] — RTN, GPTQ and AWQ weight quantisation with grouped scales
//! * [`attention`] — tiled online-softmax ("flash-style") attention used by cached decoding
//! * [`hf`] — GPT-2 checkpoints in Hugging Face safetensors layout
//! * [`mod@generate`] — greedy / temperature / top-k / top-p / repetition-penalty sampling and beam search
//! * [`tokenizer`] — `Tokenizer` trait, character tokenizer, BPE adapter
//! * [`rag`] — chunking, embeddings, vector store, hybrid (BM25 + vector) retrieval, grounded prompts
//! * [`guard`] — prompt-injection heuristics, PII / secret redaction, input limits
//! * [`tools`] — permission checks for tool calls, with confirmation and untrusted-text tracking
//! * [`leak`] — answers checked for system-prompt leaks, secrets and personal data
//! * [`redteam`] — repeatable attack suite for language-model applications
//! * [`chat`] — chat message templates
//!
//! These models are meant for education, research, on-device and domain-specific use
//! at small scale (CPU). DSML does not ship pretrained foundation-model weights and does not
//! claim parity with hosted LLMs. GPT-2 checkpoints can be imported with [`hf`]; see ROADMAP.md for GPU plans.

pub mod attention;
pub mod chat;
pub mod generate;
pub mod guard;
pub mod hf;
pub mod leak;
pub mod model;
pub mod quant;
pub mod rag;
pub mod redteam;
pub mod tokenizer;
pub mod tools;

pub use generate::{beam_search, generate, SamplerConfig};
pub use model::{Gpt, GptConfig, QuantMethod, QuantizedWeights, TrainConfig};
pub use quant::{QWeight, QuantConfig};
pub use tokenizer::{CharTokenizer, Tokenizer};
