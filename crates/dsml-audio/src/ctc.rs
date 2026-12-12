//! Connectionist Temporal Classification (Graves et al., 2006) and a small CTC speech recogniser.
//!
//! * [`ctc_loss`] — negative log-likelihood of a label sequence by the forward–backward
//!   algorithm in log space, plus its exact gradient with respect to the pre-softmax logits
//!   (`softmax − posterior occupancy`).
//! * [`ctc_greedy_decode`] — best path: per-frame argmax, merge repeats, drop blanks.
//! * [`ctc_prefix_beam_search`] — prefix beam search that sums over alignments.
//! * [`ctc_prefix_beam_search_lm`] — the same with shallow fusion of a label language model
//!   (`log P_ac + α · log P_lm + β · length`, Hannun et al. 2014). [`NgramLm`] is an
//!   interpolated absolute-discounting n-gram model trained on label sequences; any model can
//!   implement [`LabelLm`].
//! * [`CtcRecognizer`] — log-mel frames → linear + ReLU → GRU → linear → CTC, trained with
//!   Adam. Blank is class 0, and user labels `0..n_labels` map to classes `1..=n_labels`.
//! * [`edit_distance`] and [`label_error_rate`] for evaluation.
//!
//! The recogniser is a compact acoustic model for keyword- or symbol-level recognition at
//! small scale. It ships no pretrained weights.

use crate::features::{cmvn, log_mel_spectrogram, MelConfig};
use dsml_core::{DsmlError, Result, Rng};
use dsml_deep::layers::{Gru, Linear};
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::{Bound, ParamStore};
use dsml_deep::train::batches;
use dsml_tensor::{Tape, Tensor, Var};
use std::collections::HashMap;

const NEG_INF: f64 = f64::NEG_INFINITY;

fn lse(a: f64, b: f64) -> f64 {
    if a == NEG_INF {
        return b;
    }
    if b == NEG_INF {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn check_lp(log_probs: &[f32], k: usize, blank: usize) -> Result<usize> {
    if k == 0 || log_probs.is_empty() || log_probs.len() % k != 0 {
        return Err(DsmlError::invalid(
            "log_probs must be a non-empty [T, K] buffer",
        ));
    }
    if blank >= k {
        return Err(DsmlError::invalid("blank index out of range"));
    }
    Ok(log_probs.len() / k)
}

/// CTC negative log-likelihood of `target` given per-frame log-probabilities
/// (`log_probs`, row-major `[T, k]`, rows are log-softmax outputs).
///
/// Returns `(loss, grad)` where `grad` (`[T, k]`) is the gradient of the loss with respect
/// to the logits that produced `log_probs` through log-softmax.
pub fn ctc_loss(
    log_probs: &[f32],
    k: usize,
    target: &[usize],
    blank: usize,
) -> Result<(f32, Vec<f32>)> {
    let t = check_lp(log_probs, k, blank)?;
    if target.iter().any(|&c| c >= k || c == blank) {
        return Err(DsmlError::invalid(
            "target labels must be < k and differ from blank",
        ));
    }
    let l = target.len();
    let repeats = target.windows(2).filter(|w| w[0] == w[1]).count();
    if t < l + repeats {
        return Err(DsmlError::invalid(format!(
            "{t} frames cannot emit {l} labels with {repeats} repeats"
        )));
    }
    let s_len = 2 * l + 1;
    let ext: Vec<usize> = (0..s_len)
        .map(|s| if s % 2 == 0 { blank } else { target[s / 2] })
        .collect();
    let lp = |ti: usize, c: usize| log_probs[ti * k + c] as f64;
    let mut alpha = vec![NEG_INF; t * s_len];
    alpha[0] = lp(0, blank);
    if s_len > 1 {
        alpha[1] = lp(0, ext[1]);
    }
    for ti in 1..t {
        let (prev, cur) = ((ti - 1) * s_len, ti * s_len);
        for s in 0..s_len {
            let mut a = alpha[prev + s];
            if s >= 1 {
                a = lse(a, alpha[prev + s - 1]);
            }
            if s >= 2 && ext[s] != blank && ext[s] != ext[s - 2] {
                a = lse(a, alpha[prev + s - 2]);
            }
            alpha[cur + s] = if a == NEG_INF {
                NEG_INF
            } else {
                a + lp(ti, ext[s])
            };
        }
    }
    let mut beta = vec![NEG_INF; t * s_len];
    let last = (t - 1) * s_len;
    beta[last + s_len - 1] = lp(t - 1, ext[s_len - 1]);
    if s_len > 1 {
        beta[last + s_len - 2] = lp(t - 1, ext[s_len - 2]);
    }
    for ti in (0..t - 1).rev() {
        let (nxt, cur) = ((ti + 1) * s_len, ti * s_len);
        for s in 0..s_len {
            let mut b = beta[nxt + s];
            if s + 1 < s_len {
                b = lse(b, beta[nxt + s + 1]);
            }
            if s + 2 < s_len && ext[s] != blank && ext[s] != ext[s + 2] {
                b = lse(b, beta[nxt + s + 2]);
            }
            beta[cur + s] = if b == NEG_INF {
                NEG_INF
            } else {
                b + lp(ti, ext[s])
            };
        }
    }
    let mut logp = alpha[last + s_len - 1];
    if s_len > 1 {
        logp = lse(logp, alpha[last + s_len - 2]);
    }
    if !logp.is_finite() {
        return Err(DsmlError::numerical(
            "target has zero probability under log_probs",
        ));
    }
    let mut grad = vec![0.0f32; t * k];
    let mut post = vec![NEG_INF; k];
    for ti in 0..t {
        post.iter_mut().for_each(|p| *p = NEG_INF);
        for s in 0..s_len {
            let (a, b) = (alpha[ti * s_len + s], beta[ti * s_len + s]);
            if a != NEG_INF && b != NEG_INF {
                post[ext[s]] = lse(post[ext[s]], a + b - lp(ti, ext[s]));
            }
        }
        for c in 0..k {
            let occ = if post[c] == NEG_INF {
                0.0
            } else {
                (post[c] - logp).exp()
            };
            grad[ti * k + c] = (lp(ti, c).exp() - occ) as f32;
        }
    }
    Ok((-logp as f32, grad))
}

/// Best-path decoding: per-frame argmax, merge repeats, drop blanks.
pub fn ctc_greedy_decode(log_probs: &[f32], k: usize, blank: usize) -> Result<Vec<usize>> {
    check_lp(log_probs, k, blank)?;
    let mut out = vec![];
    let mut prev = blank;
    for row in log_probs.chunks(k) {
        let c = (0..k)
            .max_by(|&a, &b| row[a].total_cmp(&row[b]))
            .unwrap_or(blank);
        if c != blank && c != prev {
            out.push(c);
        }
        prev = c;
    }
    Ok(out)
}

/// Prefix beam search keeping the `beam` most probable prefixes per frame.
pub fn ctc_prefix_beam_search(
    log_probs: &[f32],
    k: usize,
    blank: usize,
    beam: usize,
) -> Result<Vec<usize>> {
    check_lp(log_probs, k, blank)?;
    let beam = beam.max(1);
    // prefix → (log P ending in blank, log P ending in non-blank)
    let mut beams: Vec<(Vec<usize>, (f64, f64))> = vec![(vec![], (0.0, NEG_INF))];
    for row in log_probs.chunks(k) {
        let mut next: HashMap<Vec<usize>, (f64, f64)> = HashMap::new();
        for (prefix, (pb, pnb)) in &beams {
            let total = lse(*pb, *pnb);
            for (c, &p) in row.iter().enumerate() {
                let p = p as f64;
                if c == blank {
                    let e = next.entry(prefix.clone()).or_insert((NEG_INF, NEG_INF));
                    e.0 = lse(e.0, total + p);
                    continue;
                }
                let mut np = prefix.clone();
                np.push(c);
                if prefix.last() == Some(&c) {
                    // a repeat needs a blank in between to start a new label
                    let e = next.entry(np).or_insert((NEG_INF, NEG_INF));
                    e.1 = lse(e.1, pb + p);
                    let same = next.entry(prefix.clone()).or_insert((NEG_INF, NEG_INF));
                    same.1 = lse(same.1, pnb + p);
                } else {
                    let e = next.entry(np).or_insert((NEG_INF, NEG_INF));
                    e.1 = lse(e.1, total + p);
                }
            }
        }
        let mut v: Vec<(Vec<usize>, (f64, f64))> = next.into_iter().collect();
        v.sort_by(|a, b| {
            lse(b.1 .0, b.1 .1)
                .total_cmp(&lse(a.1 .0, a.1 .1))
                .then_with(|| a.0.cmp(&b.0))
        });
        v.truncate(beam);
        beams = v;
    }
    Ok(beams.into_iter().next().map(|b| b.0).unwrap_or_default())
}

/// A language model over CTC classes (blank excluded).
pub trait LabelLm {
    /// `log P(next | history)`; `next = None` is the end of the sequence.
    fn log_prob(&self, history: &[usize], next: Option<usize>) -> f64;
}

/// Interpolated absolute-discounting n-gram model over labels `0..vocab` plus an end symbol.
///
/// `P(w | h) = max(c(h, w) − D, 0) / c(h) + D · N₁₊(h ·) / c(h) · P(w | h′)`, where `h′` drops the
/// oldest label, down to a uniform distribution. Sequences start with a padding context, so
/// the model also learns which labels begin a sequence.
#[derive(Clone, Debug)]
pub struct NgramLm {
    pub order: usize,
    pub vocab: usize,
    pub discount: f64,
    /// context → (next → count); `vocab` stands for the end symbol, `usize::MAX` pads the start.
    counts: HashMap<Vec<usize>, HashMap<usize, f64>>,
}

const LM_PAD: usize = usize::MAX;

impl NgramLm {
    /// Train on label sequences (labels must be `< vocab`).
    pub fn train(sequences: &[Vec<usize>], order: usize, vocab: usize) -> Result<NgramLm> {
        let order = order.max(1);
        let mut counts: HashMap<Vec<usize>, HashMap<usize, f64>> = HashMap::new();
        for seq in sequences {
            if let Some(&bad) = seq.iter().find(|&&l| l >= vocab) {
                return Err(DsmlError::invalid(format!(
                    "label {bad} outside the vocabulary of {vocab}"
                )));
            }
            let mut padded = vec![LM_PAD; order - 1];
            padded.extend_from_slice(seq);
            padded.push(vocab);
            for i in order - 1..padded.len() {
                let next = padded[i];
                for n in 0..order {
                    let ctx = padded[i - n..i].to_vec();
                    *counts.entry(ctx).or_default().entry(next).or_insert(0.0) += 1.0;
                }
            }
        }
        Ok(NgramLm {
            order,
            vocab,
            discount: 0.75,
            counts,
        })
    }

    fn prob(&self, ctx: &[usize], next: usize) -> f64 {
        let uniform = 1.0 / (self.vocab + 1) as f64;
        let lower = if ctx.is_empty() {
            uniform
        } else {
            self.prob(&ctx[1..], next)
        };
        match self.counts.get(ctx) {
            None => lower,
            Some(m) => {
                let total: f64 = m.values().sum();
                let c = m.get(&next).copied().unwrap_or(0.0);
                let types = m.len() as f64;
                (c - self.discount).max(0.0) / total + self.discount * types / total * lower
            }
        }
    }
}

impl LabelLm for NgramLm {
    fn log_prob(&self, history: &[usize], next: Option<usize>) -> f64 {
        let n = self.order - 1;
        let mut ctx = vec![LM_PAD; n.saturating_sub(history.len())];
        ctx.extend_from_slice(&history[history.len().saturating_sub(n)..]);
        self.prob(&ctx, next.unwrap_or(self.vocab)).max(1e-300).ln()
    }
}

/// Prefix beam search with shallow LM fusion. Labels passed to `lm` are class indices with
/// the blank removed (class `c` becomes `c − 1` when `blank == 0`; generally, the index among
/// the non-blank classes). `alpha` weights the LM and `beta` rewards each emitted label.
pub fn ctc_prefix_beam_search_lm(
    log_probs: &[f32],
    k: usize,
    blank: usize,
    beam: usize,
    lm: &dyn LabelLm,
    alpha: f64,
    beta: f64,
) -> Result<Vec<usize>> {
    check_lp(log_probs, k, blank)?;
    let beam = beam.max(1);
    let to_lm = |c: usize| if c > blank { c - 1 } else { c };
    let lm_hist = |p: &[usize]| p.iter().map(|&c| to_lm(c)).collect::<Vec<_>>();
    let mut beams: Vec<(Vec<usize>, (f64, f64))> = vec![(vec![], (0.0, NEG_INF))];
    for row in log_probs.chunks(k) {
        let mut next: HashMap<Vec<usize>, (f64, f64)> = HashMap::new();
        for (prefix, (pb, pnb)) in &beams {
            let total = lse(*pb, *pnb);
            let hist = lm_hist(prefix);
            for (c, &p) in row.iter().enumerate() {
                let p = p as f64;
                if c == blank {
                    let e = next.entry(prefix.clone()).or_insert((NEG_INF, NEG_INF));
                    e.0 = lse(e.0, total + p);
                    continue;
                }
                let bonus = alpha * lm.log_prob(&hist, Some(to_lm(c))) + beta;
                let mut np = prefix.clone();
                np.push(c);
                if prefix.last() == Some(&c) {
                    let e = next.entry(np).or_insert((NEG_INF, NEG_INF));
                    e.1 = lse(e.1, pb + p + bonus);
                    let same = next.entry(prefix.clone()).or_insert((NEG_INF, NEG_INF));
                    same.1 = lse(same.1, pnb + p);
                } else {
                    let e = next.entry(np).or_insert((NEG_INF, NEG_INF));
                    e.1 = lse(e.1, total + p + bonus);
                }
            }
        }
        let mut v: Vec<(Vec<usize>, (f64, f64))> = next.into_iter().collect();
        v.sort_by(|a, b| {
            lse(b.1 .0, b.1 .1)
                .total_cmp(&lse(a.1 .0, a.1 .1))
                .then_with(|| a.0.cmp(&b.0))
        });
        v.truncate(beam);
        beams = v;
    }
    // finish with the end-of-sequence probability
    let best = beams
        .into_iter()
        .map(|(p, (b, nb))| {
            let s = lse(b, nb) + alpha * lm.log_prob(&lm_hist(&p), None);
            (p, s)
        })
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
    Ok(best.map(|b| b.0).unwrap_or_default())
}

/// Levenshtein distance between two label sequences.
pub fn edit_distance(a: &[usize], b: &[usize]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, y) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(x != y))
                .min(prev[j + 1] + 1)
                .min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Total edit distance divided by total reference length.
pub fn label_error_rate(pred: &[Vec<usize>], truth: &[Vec<usize>]) -> f32 {
    let errs: usize = pred
        .iter()
        .zip(truth)
        .map(|(p, t)| edit_distance(p, t))
        .sum();
    let n: usize = truth.iter().map(|t| t.len()).sum();
    errs as f32 / n.max(1) as f32
}

/// Log-mel frames with per-utterance mean/variance normalisation.
pub fn recognizer_features(samples: &[f32], cfg: &MelConfig) -> Vec<Vec<f32>> {
    let mut f = log_mel_spectrogram(samples, cfg);
    cmvn(&mut f);
    f
}

fn log_softmax_rows(x: &Tensor, k: usize) -> Vec<f32> {
    let mut out = x.data.clone();
    for row in out.chunks_mut(k) {
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let z = row.iter().map(|v| (v - m).exp()).sum::<f32>().ln() + m;
        row.iter_mut().for_each(|v| *v -= z);
    }
    out
}

/// Frame-level acoustic model trained with CTC.
pub struct CtcRecognizer {
    pub ps: ParamStore,
    inp: Linear,
    gru: Gru,
    out: Linear,
    pub n_features: usize,
    pub n_labels: usize,
}

impl CtcRecognizer {
    pub fn new(n_features: usize, n_labels: usize, hidden: usize, seed: u64) -> Result<Self> {
        if n_features == 0 || n_labels == 0 || hidden == 0 {
            return Err(DsmlError::invalid(
                "features, labels and hidden size must be > 0",
            ));
        }
        let mut rng = Rng::new(seed);
        let mut ps = ParamStore::new();
        let inp = Linear::new(&mut ps, "inp", n_features, hidden, &mut rng);
        let gru = Gru::new(&mut ps, "gru", hidden, hidden, &mut rng);
        let out = Linear::new(&mut ps, "out", hidden, n_labels + 1, &mut rng);
        Ok(CtcRecognizer {
            ps,
            inp,
            gru,
            out,
            n_features,
            n_labels,
        })
    }
    fn check(&self, f: &[Vec<f32>]) -> Result<()> {
        if f.is_empty() || f.iter().any(|r| r.len() != self.n_features) {
            return Err(DsmlError::invalid(format!(
                "an utterance must have ≥ 1 frame of {} features",
                self.n_features
            )));
        }
        Ok(())
    }
    /// Logits `[T, n_labels + 1]` (class 0 = blank).
    fn logits<'t>(&self, tape: &'t Tape, p: &Bound<'t>, f: &[Vec<f32>]) -> Var<'t> {
        let t = f.len();
        let x = Tensor::new(&[1, t, self.n_features], f.concat()).expect("shape");
        let h = self.inp.forward(p, tape.constant(x)).relu();
        let (o, _) = self.gru.forward(p, h);
        self.out.forward(p, o).reshape(&[t, self.n_labels + 1])
    }
    /// Per-frame log-probabilities `[T, n_labels + 1]`.
    pub fn log_probs(&self, frames: &[Vec<f32>]) -> Result<Vec<f32>> {
        self.check(frames)?;
        let tape = Tape::new();
        let p = self.ps.bind(&tape);
        Ok(log_softmax_rows(
            &self.logits(&tape, &p, frames).value(),
            self.n_labels + 1,
        ))
    }
    /// Train on utterances (frames × features) and their label sequences (`< n_labels`).
    /// Returns the mean CTC loss per epoch.
    pub fn fit(
        &mut self,
        utterances: &[Vec<Vec<f32>>],
        labels: &[Vec<usize>],
        epochs: usize,
        batch_size: usize,
        lr: f32,
        seed: u64,
    ) -> Result<Vec<f32>> {
        if utterances.is_empty() || utterances.len() != labels.len() {
            return Err(DsmlError::invalid(
                "utterances and labels must be non-empty and equal length",
            ));
        }
        for (u, l) in utterances.iter().zip(labels) {
            self.check(u)?;
            if l.iter().any(|&c| c >= self.n_labels) {
                return Err(DsmlError::invalid("label out of range"));
            }
        }
        let k = self.n_labels + 1;
        let mut rng = Rng::new(seed);
        let mut opt = Adam::new(lr);
        let mut hist = vec![];
        for _ in 0..epochs {
            let (mut tot, mut n) = (0.0f32, 0usize);
            for b in batches(utterances.len(), batch_size, true, &mut rng) {
                let tape = Tape::new();
                let p = self.ps.bind(&tape);
                let mut surrogate: Option<Var> = None;
                for &i in &b {
                    let lg = self.logits(&tape, &p, &utterances[i]);
                    let lp = log_softmax_rows(&lg.value(), k);
                    let tgt: Vec<usize> = labels[i].iter().map(|&c| c + 1).collect();
                    let (loss, grad) = ctc_loss(&lp, k, &tgt, 0)?;
                    tot += loss;
                    n += 1;
                    // Σ logits·∂L/∂logits has exactly the CTC gradient w.r.t. the logits
                    let g = tape.constant(Tensor::new(&[lp.len() / k, k], grad)?);
                    let term = lg.mul(g).sum();
                    surrogate = Some(match surrogate {
                        Some(s) => s.add(term),
                        None => term,
                    });
                }
                let s = surrogate
                    .expect("non-empty batch")
                    .mul_scalar(1.0 / b.len() as f32);
                let mut g = p.grads(&tape.backward(s));
                clip_grad_norm(&mut g, 5.0);
                opt.step(&mut self.ps, &g);
            }
            hist.push(tot / n.max(1) as f32);
            if !self.ps.all_finite() {
                return Err(DsmlError::numerical("CTC training diverged"));
            }
        }
        Ok(hist)
    }
    /// Decode an utterance to labels (`beam ≤ 1` = greedy, otherwise prefix beam search).
    pub fn transcribe(&self, frames: &[Vec<f32>], beam: usize) -> Result<Vec<usize>> {
        let lp = self.log_probs(frames)?;
        let k = self.n_labels + 1;
        let ids = if beam <= 1 {
            ctc_greedy_decode(&lp, k, 0)?
        } else {
            ctc_prefix_beam_search(&lp, k, 0, beam)?
        };
        Ok(ids.into_iter().map(|c| c - 1).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_lp(t: usize, k: usize, rng: &mut Rng) -> (Vec<f32>, Tensor) {
        let x = Tensor::new(&[t, k], (0..t * k).map(|_| rng.normal() as f32).collect()).unwrap();
        (log_softmax_rows(&x, k), x)
    }

    /// Sum over every alignment of length `t` that collapses to `target`.
    fn brute_force(lp: &[f32], t: usize, k: usize, target: &[usize]) -> f64 {
        let mut total = 0.0;
        for code in 0..k.pow(t as u32) {
            let path: Vec<usize> = (0..t).map(|i| (code / k.pow(i as u32)) % k).collect();
            let mut out = vec![];
            let mut prev = 0;
            for &c in &path {
                if c != 0 && c != prev {
                    out.push(c);
                }
                prev = c;
            }
            if out == target {
                total += path
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| lp[i * k + c] as f64)
                    .sum::<f64>()
                    .exp();
            }
        }
        total
    }

    #[test]
    fn loss_matches_brute_force_and_gradient_matches_finite_differences() {
        let mut rng = Rng::new(2);
        let (t, k) = (5, 3);
        for target in [vec![1, 2], vec![1, 1], vec![2], vec![]] {
            let (lp, x) = rand_lp(t, k, &mut rng);
            let (loss, grad) = ctc_loss(&lp, k, &target, 0).unwrap();
            let want = -brute_force(&lp, t, k, &target).ln();
            assert!(
                (loss as f64 - want).abs() < 1e-4,
                "{target:?}: {loss} vs {want}"
            );
            for i in [0, 4, 7, 14] {
                let eps = 1e-3;
                let mut xp = x.clone();
                xp.data[i] += eps;
                let mut xm = x.clone();
                xm.data[i] -= eps;
                let lp_p = ctc_loss(&log_softmax_rows(&xp, k), k, &target, 0)
                    .unwrap()
                    .0;
                let lp_m = ctc_loss(&log_softmax_rows(&xm, k), k, &target, 0)
                    .unwrap()
                    .0;
                let fd = (lp_p - lp_m) / (2.0 * eps);
                assert!(
                    (fd - grad[i]).abs() < 2e-2,
                    "{target:?} [{i}] fd {fd} vs {}",
                    grad[i]
                );
            }
        }
        // infeasible: 2 frames cannot emit [1, 1] (needs a blank in between)
        assert!(ctc_loss(&rand_lp(2, 3, &mut rng).0, 3, &[1, 1], 0).is_err());
        assert!(ctc_loss(&rand_lp(2, 3, &mut rng).0, 3, &[0], 0).is_err());
    }

    #[test]
    fn language_model_fusion_fixes_acoustic_confusions() {
        // vocabulary of 4 labels (classes 1..=4, blank 0); the LM has only seen "0 1 2"
        let lm = NgramLm::train(&[vec![0, 1, 2], vec![0, 1, 2], vec![3, 0, 1, 2]], 3, 4).unwrap();
        // probabilities over labels + end sum to one in any context
        for h in [vec![], vec![0], vec![0, 1], vec![3, 3]] {
            let s: f64 = (0..4).map(|w| lm.log_prob(&h, Some(w)).exp()).sum::<f64>()
                + lm.log_prob(&h, None).exp();
            assert!((s - 1.0).abs() < 1e-9, "{h:?}: {s}");
        }
        assert!(lm.log_prob(&[0], Some(1)) > lm.log_prob(&[0], Some(3)));
        // acoustics: label 1 (class 1), then class 4 slightly ahead of class 2, then class 3
        let k = 5;
        let frame = |probs: &[(usize, f32)]| {
            let mut r = vec![1e-4f32; k];
            for &(c, p) in probs {
                r[c] = p;
            }
            let s: f32 = r.iter().sum();
            r.iter().map(|v| (v / s).ln()).collect::<Vec<f32>>()
        };
        let mut lp = vec![];
        lp.extend(frame(&[(1, 0.98)]));
        lp.extend(frame(&[(0, 0.98)]));
        lp.extend(frame(&[(4, 0.52), (2, 0.46)]));
        lp.extend(frame(&[(0, 0.98)]));
        lp.extend(frame(&[(3, 0.98)]));
        let plain = ctc_prefix_beam_search(&lp, k, 0, 8).unwrap();
        assert_eq!(plain, vec![1, 4, 3]);
        let fused = ctc_prefix_beam_search_lm(&lp, k, 0, 8, &lm, 0.8, 0.0).unwrap();
        assert_eq!(fused, vec![1, 2, 3]);
        // alpha = 0 reduces to the plain search
        assert_eq!(
            ctc_prefix_beam_search_lm(&lp, k, 0, 8, &lm, 0.0, 0.0).unwrap(),
            plain
        );
        assert!(NgramLm::train(&[vec![9]], 2, 4).is_err());
    }

    #[test]
    fn decoders() {
        // frames: a a _ b b _ b  (log-probs: confident one-hot)
        let k = 3;
        let seq = [1, 1, 0, 2, 2, 0, 2];
        let lp: Vec<f32> = seq
            .iter()
            .flat_map(|&c| (0..k).map(move |j| if j == c { -0.01 } else { -5.0 }))
            .collect();
        assert_eq!(ctc_greedy_decode(&lp, k, 0).unwrap(), vec![1, 2, 2]);
        assert_eq!(ctc_prefix_beam_search(&lp, k, 0, 8).unwrap(), vec![1, 2, 2]);
        assert_eq!(edit_distance(&[1, 2, 3], &[1, 3]), 1);
        assert_eq!(edit_distance(&[], &[4, 4]), 2);
        assert!((label_error_rate(&[vec![1, 2]], &[vec![1, 3]]) - 0.5).abs() < 1e-6);
        // beam search sums alignments: greedy picks the blank-heavy path, beam the label
        // frame 0: P(blank)=0.4, P(1)=0.35, P(2)=0.25 ; frame 1 the same
        let row = [0.4f32.ln(), 0.35f32.ln(), 0.25f32.ln()];
        let lp2: Vec<f32> = row.iter().chain(row.iter()).copied().collect();
        assert_eq!(ctc_greedy_decode(&lp2, 3, 0).unwrap(), Vec::<usize>::new());
        // P("") = 0.16 < P("1") = 0.35·0.35 + 0.35·0.4 + 0.4·0.35 = 0.4025
        assert_eq!(ctc_prefix_beam_search(&lp2, 3, 0, 4).unwrap(), vec![1]);
    }

    /// Utterances of 2–4 "phones", each a pure tone, separated by short pauses.
    fn utterance(rng: &mut Rng, cfg: &MelConfig) -> (Vec<Vec<f32>>, Vec<usize>) {
        let freqs = [500.0f32, 1200.0, 2600.0];
        let sr = cfg.sample_rate as f32;
        let n = 2 + rng.gen_range(3);
        let labels: Vec<usize> = (0..n).map(|_| rng.gen_range(3)).collect();
        let mut x = vec![];
        let pause = |x: &mut Vec<f32>, rng: &mut Rng| {
            let len = (0.02 + 0.03 * rng.next_f64() as f32) * sr;
            for _ in 0..len as usize {
                x.push(0.01 * rng.normal() as f32);
            }
        };
        pause(&mut x, rng);
        for &l in &labels {
            let len = ((0.06 + 0.05 * rng.next_f64() as f32) * sr) as usize;
            let f = freqs[l] * (1.0 + 0.03 * rng.normal() as f32);
            for i in 0..len {
                let s = (2.0 * std::f32::consts::PI * f * i as f32 / sr).sin();
                x.push(0.5 * s + 0.01 * rng.normal() as f32);
            }
            pause(&mut x, rng);
        }
        (recognizer_features(&x, cfg), labels)
    }

    #[test]
    fn recognises_tone_sequences() {
        let cfg = MelConfig {
            sample_rate: 8000,
            n_fft: 256,
            hop: 80,
            n_mels: 20,
            fmin: 50.0,
            fmax: 4000.0,
        };
        let mut rng = Rng::new(5);
        let (utts, labels): (Vec<_>, Vec<_>) = (0..180).map(|_| utterance(&mut rng, &cfg)).unzip();
        let mut rec = CtcRecognizer::new(20, 3, 32, 0).unwrap();
        let h = rec
            .fit(&utts[..150], &labels[..150], 12, 8, 1e-2, 1)
            .unwrap();
        assert!(h.last().unwrap() < &(h[0] * 0.3), "{h:?}");
        let greedy: Vec<Vec<usize>> = utts[150..]
            .iter()
            .map(|u| rec.transcribe(u, 1).unwrap())
            .collect();
        let beam: Vec<Vec<usize>> = utts[150..]
            .iter()
            .map(|u| rec.transcribe(u, 4).unwrap())
            .collect();
        let (eg, eb) = (
            label_error_rate(&greedy, &labels[150..]),
            label_error_rate(&beam, &labels[150..]),
        );
        assert!(eg < 0.15 && eb < 0.15, "greedy LER {eg}, beam LER {eb}");
        assert!(rec.transcribe(&[vec![0.0; 7]], 1).is_err());
    }
}
