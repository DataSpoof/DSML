//! # dsml-multimodal
//!
//! * [`contrastive`] — CLIP-style dual encoder trained with symmetric InfoNCE; zero-shot classification
//! * [`retrieval`] — cross-modal recall@k and mean reciprocal rank
//! * [`fusion`] — early fusion (feature concatenation) and late fusion (weighted probability averaging)
//! * [`text`] — hashed bag-of-n-grams text featuriser used by the text tower

pub mod contrastive;
pub mod fusion;
pub mod retrieval;
pub mod text;
