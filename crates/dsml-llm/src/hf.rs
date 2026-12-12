//! Hugging Face GPT-2 checkpoints (`model.safetensors`) to and from [`Gpt`].
//!
//! The GPT-2 architecture is the one [`Gpt`] implements: learned positions, pre-LayerNorm
//! blocks (ε = 1e-5), tanh-approximated GELU, a 4× MLP and a final LayerNorm. GPT-2 stores
//! projections as `Conv1D` weights with shape `[in, out]`, the same layout as DSML's
//! `Linear`, and fuses Q, K and V into `attn.c_attn`. The LM head is tied to `wte` unless
//! the file has an explicit `lm_head.weight`.
//!
//! Tensor names are accepted with or without the `transformer.` prefix that
//! `GPT2LMHeadModel` adds. F32, F16 and BF16 files are read. The number of heads is not
//! stored in the weights, so it must be given (12 for `gpt2`, 16 for `gpt2-medium`,
//! 20 for `gpt2-large`, 25 for `gpt2-xl`).
//!
//! Tokenisation: load the matching `tokenizer.json` with
//! `dsml_nlp::hf_tokenizer::HfTokenizer`.

use crate::model::{Gpt, GptConfig};
use dsml_core::{DsmlError, Result};
use dsml_serialization::safetensors::{self, SafeTensors, Tensor as StTensor};
use dsml_tensor::Tensor;
use std::collections::BTreeMap;

fn get<'a>(st: &'a SafeTensors, name: &str) -> Result<&'a StTensor> {
    st.tensors
        .get(name)
        .or_else(|| st.tensors.get(&format!("transformer.{name}")))
        .ok_or_else(|| DsmlError::invalid(format!("GPT-2 checkpoint is missing `{name}`")))
}
fn expect_shape(name: &str, t: &StTensor, shape: &[usize]) -> Result<()> {
    if t.shape != shape {
        return Err(DsmlError::shape(
            name.to_string(),
            format!("{shape:?}"),
            format!("{:?}", t.shape),
        ));
    }
    Ok(())
}
/// Columns `c0..c0+n` of a row-major `[rows, cols]` matrix.
fn cols(data: &[f32], rows: usize, ncols: usize, c0: usize, n: usize) -> Vec<f32> {
    (0..rows)
        .flat_map(|r| data[r * ncols + c0..r * ncols + c0 + n].iter().copied())
        .collect()
}
fn transpose(data: &[f32], rows: usize, ncols: usize) -> Vec<f32> {
    let mut out = vec![0.0; data.len()];
    for r in 0..rows {
        for c in 0..ncols {
            out[c * rows + r] = data[r * ncols + c];
        }
    }
    out
}

impl Gpt {
    /// Load a GPT-2 `model.safetensors` (Hugging Face layout) with `n_head` attention heads.
    pub fn from_gpt2_safetensors(bytes: &[u8], n_head: usize) -> Result<Gpt> {
        let st = safetensors::load(bytes)?;
        let wte = get(&st, "wte.weight")?;
        let wpe = get(&st, "wpe.weight")?;
        if wte.shape.len() != 2 || wpe.shape.len() != 2 || wte.shape[1] != wpe.shape[1] {
            return Err(DsmlError::invalid("wte/wpe must be [n, d] with the same d"));
        }
        let (vocab, d, n_ctx) = (wte.shape[0], wte.shape[1], wpe.shape[0]);
        if n_head == 0 || d % n_head != 0 {
            return Err(DsmlError::invalid(format!(
                "d_model {d} is not divisible by n_head {n_head}"
            )));
        }
        let mut n_layer = 0;
        while get(&st, &format!("h.{n_layer}.ln_1.weight")).is_ok() {
            n_layer += 1;
        }
        if n_layer == 0 {
            return Err(DsmlError::invalid("GPT-2 checkpoint has no blocks (h.0.*)"));
        }
        let fc = get(&st, "h.0.mlp.c_fc.weight")?;
        if fc.shape.len() != 2 || fc.shape[0] != d || fc.shape[1] % d != 0 {
            return Err(DsmlError::invalid("h.0.mlp.c_fc.weight must be [d, k·d]"));
        }
        let cfg = GptConfig {
            vocab_size: vocab,
            n_ctx,
            d_model: d,
            n_layer,
            n_head,
            ff_mult: fc.shape[1] / d,
            dropout: 0.0,
        };
        let ff = cfg.ff_mult * d;
        let mut m = Gpt::new(cfg, 0);
        let ps = &mut m.ps;
        let mut set = |id: usize, shape: &[usize], data: Vec<f32>| -> Result<()> {
            ps.tensors[id] = Tensor::new(shape, data)?;
            Ok(())
        };
        set(m.tok.w, &[vocab, d], wte.data.clone())?;
        set(m.pos.w, &[n_ctx, d], wpe.data.clone())?;
        for (i, b) in m.blocks.iter().enumerate() {
            let t = |n: &str| get(&st, &format!("h.{i}.{n}"));
            let vec_d = |n: &str| -> Result<Vec<f32>> {
                let x = t(n)?;
                expect_shape(n, x, &[d])?;
                Ok(x.data.clone())
            };
            set(b.ln1.gamma, &[d], vec_d("ln_1.weight")?)?;
            set(b.ln1.beta, &[d], vec_d("ln_1.bias")?)?;
            set(b.ln2.gamma, &[d], vec_d("ln_2.weight")?)?;
            set(b.ln2.beta, &[d], vec_d("ln_2.bias")?)?;
            let w = t("attn.c_attn.weight")?;
            expect_shape("attn.c_attn.weight", w, &[d, 3 * d])?;
            let bias = t("attn.c_attn.bias")?;
            expect_shape("attn.c_attn.bias", bias, &[3 * d])?;
            for (j, lin) in [&b.attn.q, &b.attn.k, &b.attn.v].into_iter().enumerate() {
                set(lin.w, &[d, d], cols(&w.data, d, 3 * d, j * d, d))?;
                let bid = lin.b.expect("attention projections have bias");
                set(bid, &[d], bias.data[j * d..(j + 1) * d].to_vec())?;
            }
            for (lin, wn, bn, i_, o_) in [
                (&b.attn.o, "attn.c_proj.weight", "attn.c_proj.bias", d, d),
                (&b.ff1, "mlp.c_fc.weight", "mlp.c_fc.bias", d, ff),
                (&b.ff2, "mlp.c_proj.weight", "mlp.c_proj.bias", ff, d),
            ] {
                let w = t(wn)?;
                expect_shape(wn, w, &[i_, o_])?;
                let bb = t(bn)?;
                expect_shape(bn, bb, &[o_])?;
                set(lin.w, &[i_, o_], w.data.clone())?;
                set(lin.b.expect("bias"), &[o_], bb.data.clone())?;
            }
        }
        let lnf_w = get(&st, "ln_f.weight")?;
        expect_shape("ln_f.weight", lnf_w, &[d])?;
        let lnf_b = get(&st, "ln_f.bias")?;
        expect_shape("ln_f.bias", lnf_b, &[d])?;
        set(m.ln_f.gamma, &[d], lnf_w.data.clone())?;
        set(m.ln_f.beta, &[d], lnf_b.data.clone())?;
        let head = match st.tensors.get("lm_head.weight") {
            Some(h) => {
                expect_shape("lm_head.weight", h, &[vocab, d])?;
                transpose(&h.data, vocab, d)
            }
            None => transpose(&wte.data, vocab, d),
        };
        set(m.head.w, &[d, vocab], head)?;
        if !m.ps.all_finite() {
            return Err(DsmlError::numerical(
                "GPT-2 checkpoint has non-finite weights",
            ));
        }
        Ok(m)
    }

    /// Write the model in GPT-2 (Hugging Face) safetensors layout, including an explicit
    /// `lm_head.weight` (DSML does not tie the head to the embedding). LoRA adapters are
    /// merged into the exported weights.
    pub fn to_gpt2_safetensors(&self) -> Result<Vec<u8>> {
        let mut m = self.clone();
        if !m.lora.is_empty() {
            m.merge_lora()?;
        }
        let (d, v) = (m.cfg.d_model, m.cfg.vocab_size);
        let ff = m.cfg.ff_mult * d;
        let ps = &m.ps;
        let mut out = BTreeMap::new();
        type Out = BTreeMap<String, (Vec<usize>, Vec<f32>)>;
        let put = |out: &mut Out, n: String, shape: Vec<usize>, id: usize| {
            out.insert(n, (shape, ps.tensors[id].data.clone()));
        };
        put(&mut out, "wte.weight".into(), vec![v, d], m.tok.w);
        put(&mut out, "wpe.weight".into(), vec![m.cfg.n_ctx, d], m.pos.w);
        put(&mut out, "ln_f.weight".into(), vec![d], m.ln_f.gamma);
        put(&mut out, "ln_f.bias".into(), vec![d], m.ln_f.beta);
        for (i, b) in m.blocks.iter().enumerate() {
            let h = |n: &str| format!("h.{i}.{n}");
            put(&mut out, h("ln_1.weight"), vec![d], b.ln1.gamma);
            put(&mut out, h("ln_1.bias"), vec![d], b.ln1.beta);
            put(&mut out, h("ln_2.weight"), vec![d], b.ln2.gamma);
            put(&mut out, h("ln_2.bias"), vec![d], b.ln2.beta);
            put(&mut out, h("attn.c_proj.weight"), vec![d, d], b.attn.o.w);
            put(
                &mut out,
                h("attn.c_proj.bias"),
                vec![d],
                b.attn.o.b.expect("bias"),
            );
            put(&mut out, h("mlp.c_fc.weight"), vec![d, ff], b.ff1.w);
            put(
                &mut out,
                h("mlp.c_fc.bias"),
                vec![ff],
                b.ff1.b.expect("bias"),
            );
            put(&mut out, h("mlp.c_proj.weight"), vec![ff, d], b.ff2.w);
            put(
                &mut out,
                h("mlp.c_proj.bias"),
                vec![d],
                b.ff2.b.expect("bias"),
            );
            let (q, k, vv) = (&b.attn.q, &b.attn.k, &b.attn.v);
            let mut w = vec![0.0f32; d * 3 * d];
            let mut bias = vec![0.0f32; 3 * d];
            for (j, lin) in [q, k, vv].into_iter().enumerate() {
                let src = &ps.tensors[lin.w].data;
                for r in 0..d {
                    w[r * 3 * d + j * d..r * 3 * d + (j + 1) * d]
                        .copy_from_slice(&src[r * d..(r + 1) * d]);
                }
                bias[j * d..(j + 1) * d].copy_from_slice(&ps.tensors[lin.b.expect("bias")].data);
            }
            out.insert(h("attn.c_attn.weight"), (vec![d, 3 * d], w));
            out.insert(h("attn.c_attn.bias"), (vec![3 * d], bias));
        }
        out.insert(
            "lm_head.weight".into(),
            (vec![v, d], transpose(&ps.tensors[m.head.w].data, d, v)),
        );
        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "pt".to_string());
        Ok(safetensors::save(&out, &meta))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_roundtrip_preserves_logits() {
        let cfg = GptConfig {
            vocab_size: 23,
            n_ctx: 16,
            d_model: 12,
            n_layer: 2,
            n_head: 3,
            ff_mult: 4,
            dropout: 0.0,
        };
        let mut m = Gpt::new(cfg, 5);
        // non-trivial LayerNorm parameters and biases
        for (i, t) in m.ps.tensors.iter_mut().enumerate() {
            if t.shape.len() == 1 {
                for (j, x) in t.data.iter_mut().enumerate() {
                    *x += 0.05 * ((i * 7 + j) % 5) as f32 - 0.1;
                }
            }
        }
        let bytes = m.to_gpt2_safetensors().unwrap();
        let st = safetensors::load(&bytes).unwrap();
        assert_eq!(st.tensors["h.1.attn.c_attn.weight"].shape, vec![12, 36]);
        let m2 = Gpt::from_gpt2_safetensors(&bytes, 3).unwrap();
        assert_eq!(m2.cfg.n_layer, 2);
        assert_eq!(m2.cfg.ff_mult, 4);
        let ids = [1, 5, 9, 22, 0, 3];
        let a = m.logits_all(&ids).unwrap();
        let b = m2.logits_all(&ids).unwrap();
        assert!(a.approx_eq(&b, 1e-5));
        // tied head: drop lm_head and the model must use wte
        let mut tensors: BTreeMap<String, (Vec<usize>, Vec<f32>)> = st
            .tensors
            .iter()
            .filter(|(k, _)| *k != "lm_head.weight")
            .map(|(k, t)| {
                (
                    format!("transformer.{k}"),
                    (t.shape.clone(), t.data.clone()),
                )
            })
            .collect();
        let tied =
            Gpt::from_gpt2_safetensors(&safetensors::save(&tensors, &BTreeMap::new()), 3).unwrap();
        let wte = &tied.ps.tensors[tied.tok.w];
        let head = &tied.ps.tensors[tied.head.w];
        assert_eq!(head.data[1], wte.data[12]); // head[0][1] == wte[1][0], d = 12
                                                // wrong head count and missing tensors are errors
        assert!(Gpt::from_gpt2_safetensors(&bytes, 5).is_err());
        tensors.remove("transformer.h.1.mlp.c_proj.bias");
        assert!(
            Gpt::from_gpt2_safetensors(&safetensors::save(&tensors, &BTreeMap::new()), 3).is_err()
        );
    }
}
