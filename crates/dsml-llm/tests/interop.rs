//! GPT-2 checkpoint import checked against an independent implementation.
//!
//! `python scripts/interop.py write-gpt2 DIR` writes a random GPT-2 in Hugging Face
//! safetensors layout plus its logits (from `transformers` when installed, otherwise from
//! a NumPy forward pass). Run with `DSML_INTEROP_REF_DIR=DIR`.

use dsml_llm::Gpt;
use std::path::Path;

#[test]
fn gpt2_logits_match_reference() {
    let Ok(dir) = std::env::var("DSML_INTEROP_REF_DIR") else {
        return;
    };
    let dir = Path::new(&dir);
    let meta = std::fs::read_to_string(dir.join("ref_gpt2.txt")).unwrap();
    let mut lines = meta.lines();
    let heads: usize = lines.next().unwrap().trim().parse().unwrap();
    let ids: Vec<usize> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|t| t.parse().unwrap())
        .collect();
    let source = lines.next().unwrap_or("?").trim().to_string();
    let bytes = std::fs::read(dir.join("ref_gpt2.safetensors")).unwrap();
    let m = Gpt::from_gpt2_safetensors(&bytes, heads).unwrap();
    let want: Vec<f32> = std::fs::read(dir.join("ref_gpt2.logits"))
        .unwrap()
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let got = m.logits_all(&ids).unwrap();
    assert_eq!(got.data.len(), want.len());
    let err = got
        .data
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    println!("GPT-2 logits vs {source}: max abs err {err:.2e}");
    assert!(err < 1e-3, "max abs err {err}");
    // exporting and re-importing is lossless
    let back = Gpt::from_gpt2_safetensors(&m.to_gpt2_safetensors().unwrap(), heads).unwrap();
    assert!(back.logits_all(&ids).unwrap().approx_eq(&got, 1e-5));
}
