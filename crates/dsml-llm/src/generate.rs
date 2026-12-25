//! Decoding strategies.

use crate::model::Gpt;
use dsml_core::{Result, Rng};

#[derive(Clone, Debug, dsml_derive::State)]
pub struct SamplerConfig {
    /// 0 → greedy.
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    /// Divides the score of every token already present in the text; 1 → off. Use 1 for
    /// character-level models, where repeating tokens is normal.
    pub repetition_penalty: f32,
    pub max_new_tokens: usize,
    pub stop_tokens: Vec<usize>,
}
impl Default for SamplerConfig {
    fn default() -> Self {
        SamplerConfig {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            repetition_penalty: 1.1,
            max_new_tokens: 64,
            stop_tokens: vec![],
        }
    }
}
impl SamplerConfig {
    pub fn greedy(max_new_tokens: usize) -> Self {
        SamplerConfig {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            max_new_tokens,
            stop_tokens: vec![],
        }
    }
}

/// Choose the next token from logits.
pub fn sample(logits: &[f32], history: &[usize], cfg: &SamplerConfig, rng: &mut Rng) -> usize {
    let mut l = logits.to_vec();
    if cfg.repetition_penalty != 1.0 {
        // once per distinct token, however often it occurred (Keskar et al. 2019)
        let mut seen = vec![false; l.len()];
        for &t in history {
            if seen.get(t).copied().unwrap_or(true) {
                continue;
            }
            seen[t] = true;
            if let Some(v) = l.get_mut(t) {
                *v = if *v > 0.0 {
                    *v / cfg.repetition_penalty
                } else {
                    *v * cfg.repetition_penalty
                };
            }
        }
    }
    let argmax = || {
        l.iter()
            .enumerate()
            .fold(
                (0, f32::NEG_INFINITY),
                |b, (i, v)| if *v > b.1 { (i, *v) } else { b },
            )
            .0
    };
    if cfg.temperature <= 0.0 {
        return argmax();
    }
    let mut idx: Vec<usize> = (0..l.len()).collect();
    idx.sort_by(|a, b| {
        l[*b]
            .partial_cmp(&l[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if cfg.top_k > 0 {
        idx.truncate(cfg.top_k);
    }
    let mx = l[idx[0]];
    let mut p: Vec<f32> = idx
        .iter()
        .map(|&i| ((l[i] - mx) / cfg.temperature).exp())
        .collect();
    let z: f32 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= z);
    if cfg.top_p < 1.0 {
        let mut cum = 0.0;
        let mut keep = p.len();
        for (i, v) in p.iter().enumerate() {
            cum += v;
            if cum >= cfg.top_p {
                keep = i + 1;
                break;
            }
        }
        p.truncate(keep);
        idx.truncate(keep);
    }
    let w: Vec<f64> = p.iter().map(|v| *v as f64).collect();
    idx[rng.weighted_index(&w)]
}

/// Autoregressive generation with a KV cache; slides the window when the context fills.
pub fn generate(
    model: &Gpt,
    prompt: &[usize],
    cfg: &SamplerConfig,
    rng: &mut Rng,
) -> Result<Vec<usize>> {
    let n_ctx = model.cfg.n_ctx;
    let mut tokens = prompt.to_vec();
    let start = tokens.len().saturating_sub(n_ctx - 1);
    let mut cache = model.new_cache();
    let mut logits = model.step(&mut cache, &tokens[start..])?;
    let mut out = vec![];
    for _ in 0..cfg.max_new_tokens {
        let next = sample(&logits, &tokens, cfg, rng);
        if cfg.stop_tokens.contains(&next) {
            break;
        }
        tokens.push(next);
        out.push(next);
        if cache.len + 1 > n_ctx {
            cache = model.new_cache();
            let keep = n_ctx / 2;
            logits = model.step(&mut cache, &tokens[tokens.len() - keep..])?;
        } else {
            logits = model.step(&mut cache, &[next])?;
        }
    }
    Ok(out)
}

fn log_softmax(l: &[f32]) -> Vec<f32> {
    let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = mx + l.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
    l.iter().map(|v| v - lse).collect()
}

/// Beam search with length normalisation `score / len^alpha`. Returns the best continuation.
pub fn beam_search(
    model: &Gpt,
    prompt: &[usize],
    beams: usize,
    max_new: usize,
    alpha: f32,
) -> Result<Vec<usize>> {
    let mut cache = model.new_cache();
    let logits = model.step(&mut cache, prompt)?;
    let mut live: Vec<(Vec<usize>, f32, crate::model::KvCache, Vec<f32>)> =
        vec![(vec![], 0.0, cache, logits)];
    for _ in 0..max_new.min(model.cfg.n_ctx.saturating_sub(prompt.len())) {
        let mut cands = vec![];
        for (seq, score, cache, logits) in &live {
            let lp = log_softmax(logits);
            let mut idx: Vec<usize> = (0..lp.len()).collect();
            idx.sort_by(|a, b| {
                lp[*b]
                    .partial_cmp(&lp[*a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for &t in idx.iter().take(beams) {
                cands.push((seq.clone(), *score + lp[t], cache.clone(), t));
            }
        }
        cands.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        cands.truncate(beams);
        live = cands
            .into_iter()
            .map(|(mut seq, s, mut c, t)| {
                seq.push(t);
                let l = model.step(&mut c, &[t]).unwrap_or_default();
                (seq, s, c, l)
            })
            .collect();
    }
    let best = live.into_iter().max_by(|a, b| {
        (a.1 / (a.0.len().max(1) as f32).powf(alpha))
            .partial_cmp(&(b.1 / (b.0.len().max(1) as f32).powf(alpha)))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(best.map(|b| b.0).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_penalty_counts_each_token_once() {
        let cfg = SamplerConfig {
            temperature: 0.0,
            repetition_penalty: 1.1,
            ..Default::default()
        };
        // 2.0 / 1.1 = 1.82 still beats 1.5, no matter how often token 0 was used
        assert_eq!(sample(&[2.0, 1.5], &[0; 50], &cfg, &mut Rng::new(0)), 0);
        // but the penalty does apply
        assert_eq!(sample(&[2.0, 1.9], &[0], &cfg, &mut Rng::new(0)), 1);
    }
}
