//! Decision Transformer (Chen et al. 2021): offline reinforcement learning as sequence
//! modelling. A causal transformer reads (return still to come, observation, action) and
//! predicts the next action; asking for a high return then produces good behaviour.

use crate::env::Env;
use crate::nets::{argmax, constant, one_hot, pick};
use crate::off_policy::Memory;
use crate::policy::indices;
use dsml_core::Rng;
use dsml_deep::layers::{causal_mask, LayerNorm, Linear, TransformerBlock};
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::{Bound, ParamId, ParamStore};
use dsml_tensor::{Tape, Tensor, Var};

#[derive(Clone, Debug, dsml_derive::State)]
pub struct DecisionTransformerConfig {
    pub width: usize,
    pub heads: usize,
    pub layers: usize,
    /// Steps of context.
    pub context: usize,
    pub lr: f32,
    pub batch: usize,
    /// Returns are divided by this.
    pub return_scale: f32,
}

impl Default for DecisionTransformerConfig {
    fn default() -> Self {
        DecisionTransformerConfig {
            width: 32,
            heads: 2,
            layers: 1,
            context: 8,
            lr: 3e-3,
            batch: 32,
            return_scale: 1.0,
        }
    }
}

/// One recorded episode.
#[derive(Clone, Debug, Default)]
struct Path {
    obs: Vec<f32>,
    actions: Vec<usize>,
    /// Sum of the rewards from each step to the end.
    to_go: Vec<f32>,
}

/// Decision Transformer for discrete actions.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct DecisionTransformer {
    pub cfg: DecisionTransformerConfig,
    ps: ParamStore,
    opt: Adam,
    ret: Linear,
    obs: Linear,
    action: Linear,
    position: ParamId,
    blocks: Vec<TransformerBlock>,
    norm: LayerNorm,
    head: Linear,
    obs_dim: usize,
    n_actions: usize,
}

impl DecisionTransformer {
    pub fn new(
        obs_dim: usize,
        n_actions: usize,
        cfg: DecisionTransformerConfig,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let mut ps = ParamStore::new();
        let w = cfg.width;
        let position: Vec<f32> = (0..cfg.context * w)
            .map(|_| 0.02 * rng.normal() as f32)
            .collect();
        DecisionTransformer {
            ret: Linear::new(&mut ps, "return", 1, w, &mut rng),
            obs: Linear::new(&mut ps, "observation", obs_dim, w, &mut rng),
            action: Linear::new(&mut ps, "action", n_actions, w, &mut rng),
            position: ps.add(
                "position",
                Tensor::new(&[1, cfg.context, w], position).expect("one row per step"),
            ),
            blocks: (0..cfg.layers)
                .map(|i| {
                    let name = format!("block{i}");
                    TransformerBlock::new(&mut ps, &name, w, cfg.heads, 4, &mut rng)
                })
                .collect(),
            norm: LayerNorm::new(&mut ps, "norm", w),
            head: Linear::new(&mut ps, "head", w, n_actions, &mut rng),
            opt: Adam::new(cfg.lr),
            ps,
            obs_dim,
            n_actions,
            cfg,
        }
    }
    /// Action scores `[n · t, actions]` for `n` sequences of `t` steps.
    fn forward<'t>(
        &self,
        p: &Bound<'t>,
        tape: &'t Tape,
        to_go: Vec<f32>,
        obs: Vec<f32>,
        actions: Vec<f32>,
        t: usize,
    ) -> Var<'t> {
        let (n, w) = (to_go.len() / t, self.cfg.width);
        let position = p.v(self.position).narrow(1, 0, t);
        let embed = |l: &Linear, x: Vec<f32>| {
            let x = constant(tape, &[n * t, l.in_features], x);
            let e = l.forward(p, x).reshape(&[n, t, w]).add(position);
            e.reshape(&[n, t, 1, w])
        };
        let tokens = [
            embed(&self.ret, to_go),
            embed(&self.obs, obs),
            embed(&self.action, actions),
        ];
        let mut x = Var::cat(&tokens, 2).reshape(&[n, 3 * t, w]);
        let mask = causal_mask(3 * t);
        for b in &self.blocks {
            x = b.forward(p, x, Some(&mask), None);
        }
        // the action is read off the observation's position, which cannot see it
        let at = self.norm.forward(p, x).reshape(&[n * t, 3, w]);
        let at = at.narrow(1, 1, 1).reshape(&[n * t, w]);
        self.head.forward(p, at)
    }
    fn paths(&self, data: &Memory) -> Vec<Path> {
        // steps belong together while each starts where the last one ended
        let mut paths: Vec<Path> = vec![];
        let mut rewards: Vec<Vec<f32>> = vec![];
        let mut last: Option<&[f32]> = None;
        for t in &data.data {
            if last != Some(&t.obs[..]) {
                paths.push(Path::default());
                rewards.push(vec![]);
            }
            let i = paths.len() - 1;
            paths[i].obs.extend_from_slice(&t.obs);
            paths[i].actions.extend(indices(&t.action));
            rewards[i].push(t.reward);
            last = if t.done { None } else { Some(&t.next_obs) };
        }
        for (p, r) in paths.iter_mut().zip(rewards) {
            let mut sum = 0.0;
            p.to_go = r
                .iter()
                .rev()
                .map(|r| {
                    sum += r / self.cfg.return_scale;
                    sum
                })
                .collect();
            p.to_go.reverse();
        }
        paths
    }
    /// Take `updates` gradient steps on recorded episodes, whose steps have to be in order.
    /// Returns the loss of the last step.
    pub fn fit(&mut self, data: &Memory, updates: usize, rng: &mut Rng) -> f32 {
        let paths = self.paths(data);
        let (d, k) = (self.obs_dim, self.n_actions);
        let weights: Vec<f64> = paths.iter().map(|p| p.actions.len() as f64).collect();
        let mut loss = 0.0;
        for _ in 0..updates {
            let n = self.cfg.batch;
            let t = self.cfg.context;
            let (mut g, mut o, mut a) = (vec![0.0; n * t], vec![0.0; n * t * d], vec![0; n * t]);
            let mut mask = vec![0.0; n * t];
            for i in 0..n {
                let p = &paths[rng.weighted_index(&weights)];
                let len = p.actions.len();
                let start = rng.gen_range(len);
                let m = t.min(len - start);
                let at = i * t;
                g[at..at + m].copy_from_slice(&p.to_go[start..start + m]);
                o[at * d..(at + m) * d].copy_from_slice(&p.obs[start * d..(start + m) * d]);
                a[at..at + m].copy_from_slice(&p.actions[start..start + m]);
                mask[at..at + m].fill(1.0);
            }
            let count = mask.iter().sum::<f32>();
            let tape = Tape::new();
            let p = self.ps.bind(&tape);
            let out = self.forward(&p, &tape, g, o, one_hot(&a, k), t);
            let l = pick(out.log_softmax(), &a)
                .mul(constant(&tape, &[n * t], mask))
                .sum()
                .mul_scalar(-1.0 / count);
            loss = l.item();
            let mut grads = p.grads(&tape.backward(l));
            clip_grad_norm(&mut grads, 1.0);
            self.opt.step(&mut self.ps, &grads);
        }
        loss
    }
    /// Play one episode while asking for the return `goal`. Returns the return achieved.
    pub fn play<E: Env>(&self, env: &mut E, goal: f32, rng: &mut Rng) -> f32 {
        let (d, k) = (self.obs_dim, self.n_actions);
        let (mut g, mut o, mut a) = (vec![goal / self.cfg.return_scale], env.reset(rng), vec![]);
        let mut total = 0.0;
        loop {
            let t = g.len();
            // the current action is not known yet; its token comes after the one that is read
            let mut tokens = a.clone();
            tokens.resize(t * k, 0.0);
            let tape = Tape::new();
            let p = self.ps.bind_frozen(&tape);
            let out = self.forward(&p, &tape, g.clone(), o.clone(), tokens, t);
            let out = out.value().data;
            let action = argmax(&out[(t - 1) * k..]);
            let st = env.step(action, rng);
            total += st.reward;
            if st.done {
                return total;
            }
            a.extend(one_hot(&[action], k));
            g.push(g[t - 1] - st.reward / self.cfg.return_scale);
            o.extend(st.obs);
            if g.len() > self.cfg.context {
                g.remove(0);
                o.drain(..d);
                a.drain(..k);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::GridWorld;
    use crate::offline::record;

    #[test]
    fn asking_for_more_gives_more() {
        let scores = dsml_core::parallel::pool_map(vec![0u64, 1, 2], |seed| {
            let mut rng = Rng::new(seed);
            let mut env = GridWorld::new(3, 3, vec![4]);
            // takes the shortest path (right, then down) but moves at random half of the time
            let player = |o: &[f32], rng: &mut Rng| match rng.bernoulli(0.5) {
                true => rng.gen_range(4),
                false => 1 + usize::from(argmax(o) % 3 == 2),
            };
            let data = record(&mut env, 6000, player, &mut rng);
            let cfg = DecisionTransformerConfig::default();
            let mut agent = DecisionTransformer::new(9, 4, cfg, seed);
            agent.fit(&data, 500, &mut rng);
            (
                agent.play(&mut env, 0.97, &mut Rng::new(0)),
                agent.play(&mut env, -1.0, &mut Rng::new(0)),
            )
        });
        // the best return is 0.97; a low request leads into the pit or nowhere
        assert!(scores.iter().all(|s| s.0 > 0.9 && s.1 < 0.0), "{scores:?}");
    }
}
