//! GPT-style decoder-only Transformer: training graph, KV-cached inference,
//! LoRA adapters, int8 weight inference and safetensors checkpoints.

use crate::attention::{tiled_attention_head, HeadLayout, DEFAULT_BLOCK};
use crate::quant::{output_error, quantize_awq, quantize_gptq, quantize_rtn, QWeight, QuantConfig};
use dsml_core::{DsmlError, Result, Rng};
use dsml_deep::layers::{causal_mask, Embedding, LayerNorm, Linear, TransformerBlock};
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::{Bound, ParamId};
use dsml_deep::schedule::Schedule;
use dsml_deep::ParamStore;
use dsml_optimization::quant::{quantize_i8, QTensorI8};
use dsml_tensor::{Tape, Tensor, Var};
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Debug, PartialEq, dsml_derive::State)]
pub struct GptConfig {
    pub vocab_size: usize,
    pub n_ctx: usize,
    pub d_model: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub ff_mult: usize,
    pub dropout: f32,
}
impl GptConfig {
    pub fn tiny(vocab_size: usize) -> Self {
        GptConfig {
            vocab_size,
            n_ctx: 64,
            d_model: 64,
            n_layer: 2,
            n_head: 4,
            ff_mult: 4,
            dropout: 0.0,
        }
    }
    fn to_meta(&self) -> BTreeMap<String, String> {
        [
            ("vocab_size", self.vocab_size),
            ("n_ctx", self.n_ctx),
            ("d_model", self.d_model),
            ("n_layer", self.n_layer),
            ("n_head", self.n_head),
            ("ff_mult", self.ff_mult),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .chain([
            ("dropout".to_string(), self.dropout.to_string()),
            ("format".to_string(), "dsml-gpt-v1".to_string()),
        ])
        .collect()
    }
    fn from_meta(m: &BTreeMap<String, String>) -> Result<Self> {
        let g = |k: &str| -> Result<usize> {
            m.get(k)
                .and_then(|v| v.parse().ok())
                .ok_or_else(|| DsmlError::invalid(format!("checkpoint metadata lacks '{k}'")))
        };
        let cfg = GptConfig {
            vocab_size: g("vocab_size")?,
            n_ctx: g("n_ctx")?,
            d_model: g("d_model")?,
            n_layer: g("n_layer")?,
            n_head: g("n_head")?,
            ff_mult: g("ff_mult")?,
            dropout: m.get("dropout").and_then(|v| v.parse().ok()).unwrap_or(0.0),
        };
        // refuse absurd configs from untrusted files before allocating
        if cfg.d_model % cfg.n_head.max(1) != 0
            || cfg.d_model * cfg.vocab_size > 2_000_000_000
            || cfg.n_layer > 1000
            || cfg.n_head == 0
        {
            return Err(DsmlError::invalid(
                "implausible model configuration in checkpoint",
            ));
        }
        Ok(cfg)
    }
}

/// Low-rank adapters on the query and value projections of one block.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct LoraPair {
    pub qa: ParamId,
    pub qb: ParamId,
    pub va: ParamId,
    pub vb: ParamId,
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct Gpt {
    pub cfg: GptConfig,
    pub ps: ParamStore,
    pub(crate) tok: Embedding,
    pub(crate) pos: Embedding,
    pub(crate) blocks: Vec<TransformerBlock>,
    pub(crate) ln_f: LayerNorm,
    pub(crate) head: Linear,
    pub lora: Vec<LoraPair>,
    pub lora_scale: f32,
    quantized: HashMap<ParamId, QTensorI8>,
    /// Quantisation-aware training: when set, the training graph uses fake-quantised
    /// projection weights (straight-through estimator). Not saved in checkpoints.
    #[state(skip)]
    pub qat: Option<QuantConfig>,
}

/// Weight quantisation algorithm for [`Gpt::quantize_weights`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum QuantMethod {
    /// Round to nearest.
    Rtn,
    /// GPTQ with relative Hessian dampening `damp` (0.01 is typical).
    Gptq { damp: f32 },
    /// Activation-aware weight quantisation.
    Awq,
}

/// Result of [`Gpt::quantize_weights`]: packed weights by parameter name and the relative
/// output error of each layer on the calibration inputs.
#[derive(Clone, Debug)]
pub struct QuantizedWeights {
    pub weights: BTreeMap<String, QWeight>,
    pub rel_error: BTreeMap<String, f32>,
}
impl QuantizedWeights {
    /// Packed size in bytes of all quantised weights.
    pub fn size_bytes(&self) -> usize {
        self.weights.values().map(|w| w.size_bytes()).sum()
    }
}

/// Training-loop configuration.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub lr: f32,
    pub warmup: usize,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub seed: u64,
}
impl Default for TrainConfig {
    fn default() -> Self {
        TrainConfig {
            steps: 200,
            batch_size: 8,
            seq_len: 32,
            lr: 3e-3,
            warmup: 20,
            weight_decay: 0.01,
            grad_clip: 1.0,
            seed: 0,
        }
    }
}

/// Per-layer key/value cache for incremental decoding.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pub len: usize,
}

impl Gpt {
    pub fn new(cfg: GptConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut ps = ParamStore::new();
        let tok = Embedding::new(&mut ps, "wte", cfg.vocab_size, cfg.d_model, &mut rng);
        let pos = Embedding::new(&mut ps, "wpe", cfg.n_ctx, cfg.d_model, &mut rng);
        let blocks = (0..cfg.n_layer)
            .map(|i| {
                let mut b = TransformerBlock::new(
                    &mut ps,
                    &format!("h{i}"),
                    cfg.d_model,
                    cfg.n_head,
                    cfg.ff_mult,
                    &mut rng,
                );
                b.dropout = cfg.dropout;
                b
            })
            .collect();
        let ln_f = LayerNorm::new(&mut ps, "ln_f", cfg.d_model);
        let head = Linear::no_bias(&mut ps, "lm_head", cfg.d_model, cfg.vocab_size, &mut rng);
        Gpt {
            cfg,
            ps,
            tok,
            pos,
            blocks,
            ln_f,
            head,
            lora: vec![],
            lora_scale: 1.0,
            quantized: HashMap::new(),
            qat: None,
        }
    }
    pub fn num_parameters(&self) -> usize {
        self.ps.num_parameters()
    }

    // ------------------------------------------------------------ training graph
    /// Linear layer in the training graph; with [`Gpt::qat`] set, the weight is replaced by
    /// its fake-quantised value in the forward pass while the gradient flows to the f32
    /// weight unchanged (straight-through estimator).
    fn qlin<'t>(&self, p: &Bound<'t>, lin: &Linear, x: Var<'t>) -> Var<'t> {
        let mut w = p.v(lin.w);
        if let Some(cfg) = &self.qat {
            let wv = w.value();
            if let Ok(q) = quantize_rtn(&wv, cfg) {
                let delta = q.dequantize().zip(&wv, |a, b| a - b).expect("same shape");
                w = w.add(x.tape().constant(delta));
            }
        }
        let y = x.matmul(w);
        match lin.b {
            Some(b) => y.add(p.v(b)),
            None => y,
        }
    }
    fn proj<'t>(
        &self,
        p: &Bound<'t>,
        lin: &Linear,
        x: Var<'t>,
        ad: Option<(ParamId, ParamId)>,
    ) -> Var<'t> {
        let y = self.qlin(p, lin, x);
        match ad {
            Some((a, b)) => y.add(x.matmul(p.v(a)).matmul(p.v(b)).mul_scalar(self.lora_scale)),
            None => y,
        }
    }
    fn block<'t>(
        &self,
        p: &Bound<'t>,
        li: usize,
        x: Var<'t>,
        mask: &Tensor,
        mut rng: Option<&mut Rng>,
    ) -> Var<'t> {
        let blk = &self.blocks[li];
        let lo = self.lora.get(li);
        let (h_, d) = (self.cfg.n_head, self.cfg.d_model);
        let dh = d / h_;
        let s = x.shape();
        let (b, t) = (s[0], s[1]);
        let h = blk.ln1.forward(p, x);
        let split = |v: Var<'t>| v.reshape(&[b, t, h_, dh]).permute(&[0, 2, 1, 3]);
        let q = split(self.proj(p, &blk.attn.q, h, lo.map(|l| (l.qa, l.qb))));
        let k = split(self.qlin(p, &blk.attn.k, h));
        let v = split(self.proj(p, &blk.attn.v, h, lo.map(|l| (l.va, l.vb))));
        let att = q
            .matmul(k.t())
            .mul_scalar(1.0 / (dh as f32).sqrt())
            .add(x.tape().constant(mask.clone()))
            .softmax();
        let mut a = self.qlin(
            p,
            &blk.attn.o,
            att.matmul(v).permute(&[0, 2, 1, 3]).reshape(&[b, t, d]),
        );
        if let Some(r) = rng.as_deref_mut() {
            a = a.dropout(self.cfg.dropout, r);
        }
        let x = x.add(a);
        let h2 = blk.ln2.forward(p, x);
        let mut f = self.qlin(p, &blk.ff2, self.qlin(p, &blk.ff1, h2).gelu());
        if let Some(r) = rng {
            f = f.dropout(self.cfg.dropout, r);
        }
        x.add(f)
    }
    /// Logits `[B·T, V]` for token ids laid out as `B` rows of length `T`.
    pub fn forward<'t>(
        &self,
        p: &Bound<'t>,
        ids: &[usize],
        b: usize,
        t: usize,
        mut rng: Option<&mut Rng>,
    ) -> Var<'t> {
        assert!(t <= self.cfg.n_ctx, "sequence longer than n_ctx");
        let d = self.cfg.d_model;
        let pos_ids: Vec<usize> = (0..b * t).map(|i| i % t).collect();
        let mut x = self
            .tok
            .forward(p, ids)
            .add(self.pos.forward(p, &pos_ids))
            .reshape(&[b, t, d]);
        let mask = causal_mask(t);
        for li in 0..self.blocks.len() {
            x = self.block(p, li, x, &mask, rng.as_deref_mut());
        }
        self.qlin(p, &self.head, self.ln_f.forward(p, x))
            .reshape(&[b * t, self.cfg.vocab_size])
    }
    /// Mean next-token cross-entropy over `B` windows of length `T+1`.
    pub fn loss<'t>(
        &self,
        p: &Bound<'t>,
        windows: &[Vec<usize>],
        rng: Option<&mut Rng>,
    ) -> Var<'t> {
        let t = windows[0].len() - 1;
        let inp: Vec<usize> = windows.iter().flat_map(|w| w[..t].to_vec()).collect();
        let tgt: Vec<usize> = windows.iter().flat_map(|w| w[1..].to_vec()).collect();
        self.forward(p, &inp, windows.len(), t, rng)
            .cross_entropy(&tgt, None)
    }
    /// Train on a token stream with AdamW, warm-up + cosine LR and gradient clipping.
    pub fn train(&mut self, data: &[usize], tc: &TrainConfig) -> Result<Vec<f32>> {
        let t = tc.seq_len.min(self.cfg.n_ctx);
        if data.len() < t + 2 {
            return Err(DsmlError::invalid("training data shorter than one window"));
        }
        if let Some(bad) = data.iter().find(|&&i| i >= self.cfg.vocab_size) {
            return Err(DsmlError::invalid(format!(
                "token id {bad} >= vocab_size {}",
                self.cfg.vocab_size
            )));
        }
        let mut rng = Rng::new(tc.seed);
        let mut opt = Adam::adamw(tc.lr, tc.weight_decay);
        let sched = Schedule::WarmupCosine {
            warmup: tc.warmup,
            total: tc.steps,
            min_lr: tc.lr * 0.1,
        };
        let mut losses = Vec::with_capacity(tc.steps);
        for step in 0..tc.steps {
            let windows: Vec<Vec<usize>> = (0..tc.batch_size)
                .map(|_| {
                    let s = rng.gen_range(data.len() - t - 1);
                    data[s..s + t + 1].to_vec()
                })
                .collect();
            let tape = Tape::new();
            let p = self.ps.bind(&tape);
            let drop_rng = if self.cfg.dropout > 0.0 {
                Some(&mut rng)
            } else {
                None
            };
            let loss = self.loss(&p, &windows, drop_rng);
            losses.push(loss.item());
            let mut g = p.grads(&tape.backward(loss));
            clip_grad_norm(&mut g, tc.grad_clip);
            opt.set_lr(sched.lr(tc.lr, step));
            opt.step(&mut self.ps, &g);
            if !self.ps.all_finite() {
                return Err(DsmlError::numerical(format!(
                    "training diverged at step {step}; lower the learning rate"
                )));
            }
        }
        self.quantized.clear();
        Ok(losses)
    }
    /// Perplexity on held-out tokens (non-overlapping windows).
    pub fn perplexity(&self, data: &[usize], seq_len: usize) -> f32 {
        let t = seq_len.min(self.cfg.n_ctx);
        let windows: Vec<Vec<usize>> = data.windows(t + 1).step_by(t).map(|w| w.to_vec()).collect();
        if windows.is_empty() {
            return f32::NAN;
        }
        let tape = Tape::new();
        let p = self.ps.bind(&tape);
        self.loss(&p, &windows, None).item().exp()
    }

    /// Quantisation-aware training: [`Gpt::train`] with fake-quantised projection weights,
    /// so the model learns weights that survive [`QuantMethod::Rtn`] at `cfg`'s bit width.
    /// Call [`Gpt::quantize_weights`] afterwards to quantise for real.
    pub fn train_qat(
        &mut self,
        data: &[usize],
        tc: &TrainConfig,
        cfg: &QuantConfig,
    ) -> Result<Vec<f32>> {
        quantize_rtn(&Tensor::zeros(&[1, 1]), cfg)?; // validate the config up front
        self.qat = Some(cfg.clone());
        let r = self.train(data, tc);
        self.qat = None;
        r
    }

    // ------------------------------------------------------------ low-bit weights
    fn projection_ids(&self) -> Vec<ParamId> {
        let mut ids = vec![];
        for b in &self.blocks {
            ids.extend([
                b.attn.q.w, b.attn.k.w, b.attn.v.w, b.attn.o.w, b.ff1.w, b.ff2.w,
            ]);
        }
        ids.push(self.head.w);
        ids
    }
    /// Inputs seen by every projection weight while running `data` through the model in
    /// non-overlapping windows of `seq_len` tokens (at most `max_rows` rows per layer).
    pub fn calibration_inputs(
        &self,
        data: &[usize],
        seq_len: usize,
        max_rows: usize,
    ) -> Result<HashMap<ParamId, Tensor>> {
        let t = seq_len.clamp(1, self.cfg.n_ctx);
        if data.len() < t {
            return Err(DsmlError::invalid(
                "calibration data shorter than one window",
            ));
        }
        let mut rec: HashMap<ParamId, Vec<f32>> = HashMap::new();
        for w in data.chunks_exact(t) {
            let mut cache = self.new_cache();
            self.step_impl(&mut cache, w, Some(&mut rec), true)?;
            if rec.values().map(|v| v.len()).min().unwrap_or(0) >= max_rows * self.cfg.d_model {
                break;
            }
        }
        rec.into_iter()
            .map(|(id, v)| {
                let cols = self.ps.tensors[id].shape[0];
                let rows = (v.len() / cols).min(max_rows.max(1));
                Ok((id, Tensor::new(&[rows, cols], v[..rows * cols].to_vec())?))
            })
            .collect()
    }
    /// Quantise every projection (attention, MLP and LM head) to `cfg.bits` with `method`,
    /// using `calib` tokens for GPTQ/AWQ. The model's weights are replaced by their
    /// dequantised values, so inference and checkpoints use exactly the quantised weights;
    /// the packed weights are returned for export. LoRA adapters are merged first.
    ///
    /// Calibration inputs are collected from the unquantised model in one pass. See
    /// [`Gpt::quantize_weights_sequential`] for layer-by-layer recalibration.
    pub fn quantize_weights(
        &mut self,
        method: QuantMethod,
        cfg: &QuantConfig,
        calib: &[usize],
    ) -> Result<QuantizedWeights> {
        let ids = self.projection_ids();
        self.quantize_groups(method, cfg, calib, vec![ids])
    }

    /// Like [`Gpt::quantize_weights`], but sequential, as in the GPTQ paper: the projections
    /// are quantised stage by stage in forward order (each block's Q/K/V, then its output
    /// projection, then each MLP matrix, then the LM head). Before each stage the calibration
    /// inputs are recollected from the partially quantised model, so later layers are fitted to
    /// the activations they will actually receive. This needs `4 · n_layer + 1` calibration
    /// passes instead of one.
    pub fn quantize_weights_sequential(
        &mut self,
        method: QuantMethod,
        cfg: &QuantConfig,
        calib: &[usize],
    ) -> Result<QuantizedWeights> {
        let mut groups = vec![];
        for b in &self.blocks {
            groups.push(vec![b.attn.q.w, b.attn.k.w, b.attn.v.w]);
            groups.push(vec![b.attn.o.w]);
            groups.push(vec![b.ff1.w]);
            groups.push(vec![b.ff2.w]);
        }
        groups.push(vec![self.head.w]);
        self.quantize_groups(method, cfg, calib, groups)
    }

    fn quantize_groups(
        &mut self,
        method: QuantMethod,
        cfg: &QuantConfig,
        calib: &[usize],
        groups: Vec<Vec<ParamId>>,
    ) -> Result<QuantizedWeights> {
        if !self.lora.is_empty() {
            self.merge_lora()?;
        }
        self.quantized.clear();
        let mut out = QuantizedWeights {
            weights: BTreeMap::new(),
            rel_error: BTreeMap::new(),
        };
        for ids in groups {
            // inputs as produced by the model quantised so far
            let xs = self.calibration_inputs(calib, self.cfg.n_ctx, 4096)?;
            self.quantize_ids(method, cfg, &ids, &xs, &mut out)?;
        }
        Ok(out)
    }

    fn quantize_ids(
        &mut self,
        method: QuantMethod,
        cfg: &QuantConfig,
        ids: &[ParamId],
        xs: &HashMap<ParamId, Tensor>,
        out: &mut QuantizedWeights,
    ) -> Result<()> {
        for &id in ids {
            let w = self.ps.tensors[id].clone();
            let x = xs
                .get(&id)
                .ok_or_else(|| DsmlError::invalid("no calibration inputs for a layer"))?;
            let q = match method {
                QuantMethod::Rtn => quantize_rtn(&w, cfg)?,
                QuantMethod::Gptq { damp } => quantize_gptq(&w, x, cfg, damp)?,
                QuantMethod::Awq => quantize_awq(&w, x, cfg)?.0,
            };
            let wq = q.dequantize();
            let name = self.ps.names[id].clone();
            out.rel_error
                .insert(name.clone(), output_error(x, &w, &wq)?);
            out.weights.insert(name, q);
            self.ps.tensors[id] = wq;
        }
        Ok(())
    }

    // ------------------------------------------------------------ LoRA
    /// Add rank-`r` adapters to every block's Q and V projections and freeze the base.
    pub fn add_lora(&mut self, r: usize, alpha: f32, seed: u64) {
        let mut rng = Rng::new(seed);
        let d = self.cfg.d_model;
        self.ps.freeze("", true);
        let first_new = self.ps.len();
        self.lora = (0..self.cfg.n_layer)
            .map(|i| LoraPair {
                qa: self.ps.add(
                    &format!("lora.h{i}.q.a"),
                    Tensor::randn(&[d, r], 1.0 / (d as f32).sqrt(), &mut rng),
                ),
                qb: self
                    .ps
                    .add(&format!("lora.h{i}.q.b"), Tensor::zeros(&[r, d])),
                va: self.ps.add(
                    &format!("lora.h{i}.v.a"),
                    Tensor::randn(&[d, r], 1.0 / (d as f32).sqrt(), &mut rng),
                ),
                vb: self
                    .ps
                    .add(&format!("lora.h{i}.v.b"), Tensor::zeros(&[r, d])),
            })
            .collect();
        for i in first_new..self.ps.len() {
            self.ps.frozen[i] = false;
            self.ps.no_decay[i] = true;
        }
        self.lora_scale = alpha / r as f32;
    }
    /// Fold adapters into the base weights (W += s·A·B), remove them and unfreeze.
    pub fn merge_lora(&mut self) -> Result<()> {
        for (i, l) in self.lora.clone().iter().enumerate() {
            for (a, b, w) in [
                (l.qa, l.qb, self.blocks[i].attn.q.w),
                (l.va, l.vb, self.blocks[i].attn.v.w),
            ] {
                let delta = self.ps.tensors[a]
                    .matmul(&self.ps.tensors[b])?
                    .scale(self.lora_scale);
                self.ps.tensors[w] = self.ps.tensors[w].add(&delta)?;
            }
        }
        let keep: Vec<usize> = (0..self.ps.len())
            .filter(|&i| !self.ps.names[i].starts_with("lora."))
            .collect();
        if keep.len() != self.ps.len() {
            // lora params were appended last, so truncation keeps ids stable
            let n = keep.len();
            self.ps.tensors.truncate(n);
            self.ps.names.truncate(n);
            self.ps.no_decay.truncate(n);
            self.ps.frozen.truncate(n);
        }
        self.ps.freeze("", false);
        self.lora.clear();
        self.quantized.clear();
        Ok(())
    }

    // ------------------------------------------------------------ int8
    /// Quantise all 2-D projection weights to int8 for inference (merges LoRA first).
    pub fn quantize_int8(&mut self) -> Result<()> {
        if !self.lora.is_empty() {
            self.merge_lora()?;
        }
        let mut ids = vec![self.head.w];
        for b in &self.blocks {
            ids.extend([
                b.attn.q.w, b.attn.k.w, b.attn.v.w, b.attn.o.w, b.ff1.w, b.ff2.w,
            ]);
        }
        self.quantized = ids
            .into_iter()
            .map(|i| Ok((i, quantize_i8(&self.ps.tensors[i])?)))
            .collect::<Result<_>>()?;
        Ok(())
    }
    pub fn is_quantized(&self) -> bool {
        !self.quantized.is_empty()
    }

    // ------------------------------------------------------------ inference (no tape)
    fn lin(&self, x: &Tensor, l: &Linear, ad: Option<(ParamId, ParamId)>) -> Tensor {
        let mut y = match self.quantized.get(&l.w) {
            Some(q) => q.matmul_left(x).expect("shapes"),
            None => x.matmul(&self.ps.tensors[l.w]).expect("shapes"),
        };
        if let Some(b) = l.b {
            y = y.add(&self.ps.tensors[b]).expect("bias");
        }
        if let Some((a, b)) = ad {
            let d = x
                .matmul(&self.ps.tensors[a])
                .expect("lora")
                .matmul(&self.ps.tensors[b])
                .expect("lora")
                .scale(self.lora_scale);
            y = y.add(&d).expect("lora");
        }
        y
    }
    fn ln(&self, x: &Tensor, n: &LayerNorm) -> Tensor {
        let d = *x.shape.last().expect("dim");
        let (g, b) = (
            &self.ps.tensors[n.gamma].data,
            &self.ps.tensors[n.beta].data,
        );
        let mut out = x.clone();
        for row in out.data.chunks_mut(d) {
            let m = row.iter().sum::<f32>() / d as f32;
            let v = row.iter().map(|a| (a - m).powi(2)).sum::<f32>() / d as f32;
            let s = 1.0 / (v + n.eps).sqrt();
            for k in 0..d {
                row[k] = (row[k] - m) * s * g[k] + b[k];
            }
        }
        out
    }
    pub fn new_cache(&self) -> KvCache {
        KvCache {
            k: vec![vec![]; self.cfg.n_layer],
            v: vec![vec![]; self.cfg.n_layer],
            len: 0,
        }
    }
    /// Feed `ids` after the cached prefix; returns logits of the last position.
    ///
    /// Attention runs tiled with online softmax ([`crate::attention`]), so no score row
    /// longer than [`crate::attention::DEFAULT_BLOCK`] is allocated.
    pub fn step(&self, cache: &mut KvCache, ids: &[usize]) -> Result<Vec<f32>> {
        self.step_impl(cache, ids, None, false)
    }
    fn step_impl(
        &self,
        cache: &mut KvCache,
        ids: &[usize],
        mut rec: Option<&mut HashMap<ParamId, Vec<f32>>>,
        all_rows_to_head: bool,
    ) -> Result<Vec<f32>> {
        let mut record = |id: ParamId, x: &Tensor| {
            if let Some(r) = rec.as_deref_mut() {
                r.entry(id).or_default().extend_from_slice(&x.data);
            }
        };
        let (d, nh) = (self.cfg.d_model, self.cfg.n_head);
        let dh = d / nh;
        let n = ids.len();
        if cache.len + n > self.cfg.n_ctx {
            return Err(DsmlError::invalid("context window exceeded"));
        }
        if let Some(bad) = ids.iter().find(|&&i| i >= self.cfg.vocab_size) {
            return Err(DsmlError::invalid(format!(
                "token id {bad} out of vocabulary"
            )));
        }
        let (wte, wpe) = (&self.ps.tensors[self.tok.w], &self.ps.tensors[self.pos.w]);
        let mut x = Tensor::zeros(&[n, d]);
        for (r, &id) in ids.iter().enumerate() {
            for k in 0..d {
                x.data[r * d + k] = wte.data[id * d + k] + wpe.data[(cache.len + r) * d + k];
            }
        }
        for (li, blk) in self.blocks.iter().enumerate() {
            let lo = self.lora.get(li);
            let h = self.ln(&x, &blk.ln1);
            for id in [blk.attn.q.w, blk.attn.k.w, blk.attn.v.w] {
                record(id, &h);
            }
            let q = self.lin(&h, &blk.attn.q, lo.map(|l| (l.qa, l.qb)));
            let k = self.lin(&h, &blk.attn.k, None);
            let v = self.lin(&h, &blk.attn.v, lo.map(|l| (l.va, l.vb)));
            cache.k[li].extend_from_slice(&k.data);
            cache.v[li].extend_from_slice(&v.data);
            let total = cache.len + n;
            let mut att_out = Tensor::zeros(&[n, d]);
            for hh in 0..nh {
                let lay = HeadLayout {
                    row_stride: d,
                    offset: hh * dh,
                    dim: dh,
                };
                tiled_attention_head(
                    &q.data,
                    &cache.k[li],
                    &cache.v[li],
                    lay,
                    n,
                    total,
                    cache.len,
                    true,
                    DEFAULT_BLOCK,
                    &mut att_out.data,
                );
            }
            record(blk.attn.o.w, &att_out);
            x = x.add(&self.lin(&att_out, &blk.attn.o, None))?;
            let h2 = self.ln(&x, &blk.ln2);
            record(blk.ff1.w, &h2);
            const C: f32 = 0.797_884_6;
            let f1 = self
                .lin(&h2, &blk.ff1, None)
                .map(|a| 0.5 * a * (1.0 + (C * (a + 0.044715 * a * a * a)).tanh()));
            record(blk.ff2.w, &f1);
            x = x.add(&self.lin(&f1, &blk.ff2, None))?;
        }
        cache.len += n;
        let (start, rows) = if all_rows_to_head { (0, n) } else { (n - 1, 1) };
        let hf = self.ln(&x.narrow(0, start, rows)?, &self.ln_f);
        record(self.head.w, &hf);
        Ok(self.lin(&hf, &self.head, None).data)
    }

    /// Logits `[n, vocab]` for every position of `ids` (fresh context, no cache reuse).
    pub fn logits_all(&self, ids: &[usize]) -> Result<Tensor> {
        let mut cache = self.new_cache();
        let data = self.step_impl(&mut cache, ids, None, true)?;
        Tensor::new(&[ids.len(), self.cfg.vocab_size], data)
    }

    // ------------------------------------------------------------ checkpoints
    pub fn to_safetensors(&self) -> Vec<u8> {
        let mut meta = self.cfg.to_meta();
        meta.insert("lora_layers".into(), self.lora.len().to_string());
        meta.insert("lora_scale".into(), self.lora_scale.to_string());
        self.ps.to_safetensors(&meta)
    }
    pub fn from_safetensors(bytes: &[u8]) -> Result<Self> {
        let st = dsml_serialization_load_meta(bytes)?;
        let cfg = GptConfig::from_meta(&st)?;
        let mut m = Gpt::new(cfg, 0);
        let lora_layers: usize = st
            .get("lora_layers")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        if lora_layers > 0 {
            let r = dsml_lora_rank(bytes)?;
            m.add_lora(r, 1.0, 0);
            m.lora_scale = st
                .get("lora_scale")
                .and_then(|v| v.parse().ok())
                .unwrap_or(1.0);
        }
        m.ps.load_safetensors(bytes)?;
        Ok(m)
    }
}

fn dsml_serialization_load_meta(bytes: &[u8]) -> Result<BTreeMap<String, String>> {
    Ok(dsml_serialization::safetensors::load(bytes)?.metadata)
}
fn dsml_lora_rank(bytes: &[u8]) -> Result<usize> {
    let st = dsml_serialization::safetensors::load(bytes)?;
    st.tensors
        .get("lora.h0.q.a")
        .map(|t| t.shape[1])
        .ok_or_else(|| DsmlError::invalid("checkpoint declares LoRA but has no adapters"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generate::{beam_search, generate, SamplerConfig};
    use crate::tokenizer::{CharTokenizer, Tokenizer};

    fn small(vocab: usize) -> GptConfig {
        GptConfig {
            vocab_size: vocab,
            n_ctx: 32,
            d_model: 32,
            n_layer: 2,
            n_head: 4,
            ff_mult: 2,
            dropout: 0.0,
        }
    }

    #[test]
    fn low_bit_quantization_and_qat() {
        let text = "the quick brown fox jumps over the lazy dog. ".repeat(40);
        let tok = CharTokenizer::fit(&text);
        let data = tok.encode(&text);
        let tc = TrainConfig {
            steps: 250,
            batch_size: 8,
            seq_len: 24,
            lr: 5e-3,
            warmup: 20,
            ..Default::default()
        };
        let mut base = Gpt::new(small(tok.vocab_size()), 0);
        base.train(&data, &tc).unwrap();
        let ppl = base.perplexity(&data[..300], 24);
        let calib = &data[..400];
        let cfg4 = QuantConfig {
            bits: 4,
            group_size: 16,
        };
        let mut res = vec![];
        for method in [
            QuantMethod::Rtn,
            QuantMethod::Gptq { damp: 0.01 },
            QuantMethod::Awq,
        ] {
            let mut m = base.clone();
            let q = m.quantize_weights(method, &cfg4, calib).unwrap();
            assert_eq!(q.weights.len(), 2 * 6 + 1);
            let n: usize = q.weights.values().map(|w| w.rows * w.cols).sum();
            assert!(q.size_bytes() * 3 < n * 4); // ≥3× smaller than f32
            let err = q.rel_error.values().sum::<f32>() / q.rel_error.len() as f32;
            res.push((err, m.perplexity(&data[..300], 24)));
        }
        assert!(res[1].0 < res[0].0, "gptq {:?} rtn {:?}", res[1], res[0]);
        assert!(
            res[2].0 <= res[0].0 + 1e-6,
            "awq {:?} rtn {:?}",
            res[2],
            res[0]
        );
        for r in &res {
            assert!(r.1 < ppl * 1.5 + 0.5, "4-bit ppl {} vs {ppl}", r.1);
        }
        // sequential (layer-by-layer) GPTQ at 3 bits: same packed format, and the final model is
        // at least as good as one-shot calibration (usually better)
        let cfg3 = QuantConfig {
            bits: 3,
            group_size: 16,
        };
        let mut one = base.clone();
        one.quantize_weights(QuantMethod::Gptq { damp: 0.01 }, &cfg3, calib)
            .unwrap();
        let mut seq = base.clone();
        let qs = seq
            .quantize_weights_sequential(QuantMethod::Gptq { damp: 0.01 }, &cfg3, calib)
            .unwrap();
        assert_eq!(qs.weights.len(), 2 * 6 + 1);
        let (p_one, p_seq) = (
            one.perplexity(&data[..300], 24),
            seq.perplexity(&data[..300], 24),
        );
        assert!(
            p_seq <= p_one * 1.02,
            "sequential {p_seq} vs one-shot {p_one} (fp {ppl})"
        );
        // quantisation-aware fine-tuning makes the 2-bit model much better than plain RTN
        let cfg2 = QuantConfig {
            bits: 2,
            group_size: 16,
        };
        let mut plain = base.clone();
        plain
            .quantize_weights(QuantMethod::Rtn, &cfg2, calib)
            .unwrap();
        let mut qat = base.clone();
        let ft = TrainConfig {
            steps: 150,
            lr: 2e-3,
            warmup: 10,
            ..tc.clone()
        };
        qat.train_qat(&data, &ft, &cfg2).unwrap();
        assert!(qat.qat.is_none());
        qat.quantize_weights(QuantMethod::Rtn, &cfg2, calib)
            .unwrap();
        let (pp, pq) = (
            plain.perplexity(&data[..300], 24),
            qat.perplexity(&data[..300], 24),
        );
        assert!(pq < pp, "qat {pq} plain {pp} base {ppl}");
        assert!(base
            .clone()
            .train_qat(
                &data,
                &ft,
                &QuantConfig {
                    bits: 1,
                    group_size: 8
                }
            )
            .is_err());
    }

    #[test]
    fn learns_and_generates_with_consistent_cache() {
        let text = "the quick brown fox jumps over the lazy dog. ".repeat(40);
        let tok = CharTokenizer::fit(&text);
        let data = tok.encode(&text);
        let mut m = Gpt::new(small(tok.vocab_size()), 0);
        let tc = TrainConfig {
            steps: 300,
            batch_size: 8,
            seq_len: 24,
            lr: 5e-3,
            warmup: 20,
            ..Default::default()
        };
        let losses = m.train(&data, &tc).unwrap();
        let first = losses[..10].iter().sum::<f32>() / 10.0;
        let last = losses[losses.len() - 10..].iter().sum::<f32>() / 10.0;
        assert!(last < first * 0.3, "{first} -> {last}");
        assert!(m.perplexity(&data[..200], 24) < 2.0);
        // KV-cached incremental logits == full training-graph logits
        let prompt = tok.encode("the quick brown");
        let tape = Tape::new();
        let p = m.ps.bind(&tape);
        let full = m.forward(&p, &prompt, 1, prompt.len(), None).value();
        let v = m.cfg.vocab_size;
        let mut cache = m.new_cache();
        let mut inc = m.step(&mut cache, &prompt[..5]).unwrap();
        for &t in &prompt[5..] {
            inc = m.step(&mut cache, &[t]).unwrap();
        }
        let last_full = &full.data[(prompt.len() - 1) * v..];
        assert!(inc.iter().zip(last_full).all(|(a, b)| (a - b).abs() < 1e-3));
        let out = generate(&m, &prompt, &SamplerConfig::greedy(12), &mut Rng::new(0)).unwrap();
        assert!(
            tok.decode(&out).starts_with(" fox jumps"),
            "{}",
            tok.decode(&out)
        );
        let sampled = generate(
            &m,
            &prompt,
            &SamplerConfig {
                max_new_tokens: 40,
                ..Default::default()
            },
            &mut Rng::new(1),
        )
        .unwrap();
        assert_eq!(sampled.len(), 40); // window sliding beyond n_ctx works
        let beam = beam_search(&m, &prompt, 3, 6, 0.7).unwrap();
        assert!(
            tok.decode(&beam).starts_with(" fox"),
            "{}",
            tok.decode(&beam)
        );
        // checkpoint round-trip
        let back = Gpt::from_safetensors(&m.to_safetensors()).unwrap();
        assert_eq!(back.ps.tensors, m.ps.tensors);
        // int8 inference stays close
        let mut q = m.clone();
        q.quantize_int8().unwrap();
        let qout = generate(&q, &prompt, &SamplerConfig::greedy(12), &mut Rng::new(0)).unwrap();
        let agree = qout.iter().zip(&out).filter(|(a, b)| a == b).count();
        assert!(agree >= 10, "{agree}");
    }

    #[test]
    fn lora_finetune_and_merge() {
        let base_text = "abcdefgh".repeat(60);
        let new_text = "hgfedcba".repeat(60);
        let tok = CharTokenizer::fit("abcdefgh");
        let mut m = Gpt::new(small(tok.vocab_size()), 1);
        m.train(
            &tok.encode(&base_text),
            &TrainConfig {
                steps: 150,
                seq_len: 16,
                lr: 5e-3,
                ..Default::default()
            },
        )
        .unwrap();
        let before: Vec<Tensor> = m.ps.tensors.clone();
        let new_data = tok.encode(&new_text);
        let ppl0 = m.perplexity(&new_data[..160], 16);
        m.add_lora(4, 8.0, 0);
        m.train(
            &new_data,
            &TrainConfig {
                steps: 150,
                seq_len: 16,
                lr: 1e-2,
                weight_decay: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        // base weights untouched, adapters learned
        assert!(before.iter().zip(&m.ps.tensors).all(|(a, b)| a == b));
        let ppl1 = m.perplexity(&new_data[..160], 16);
        assert!(ppl1 < ppl0 * 0.5, "{ppl0} -> {ppl1}");
        let ckpt = Gpt::from_safetensors(&m.to_safetensors()).unwrap();
        assert!((ckpt.perplexity(&new_data[..160], 16) - ppl1).abs() < 1e-3);
        let mut merged = m.clone();
        merged.merge_lora().unwrap();
        assert!((merged.perplexity(&new_data[..160], 16) - ppl1).abs() < 1e-2);
        assert_eq!(merged.ps.len(), before.len());
    }
}
