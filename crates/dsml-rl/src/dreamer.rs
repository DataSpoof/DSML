//! A compact Dreamer (Hafner et al. 2020): a recurrent state-space model learns to predict
//! observations and rewards in a small latent space, and an actor and a critic are trained
//! entirely on trajectories imagined in it, with gradients through the learned dynamics.

use crate::continuous::ContinuousEnv;
use crate::nets::{constant, Net, SquashedPolicy};
use dsml_core::Rng;
use dsml_deep::layers::{Linear, Mlp};
use dsml_deep::optim::{clip_grad_norm, Adam, Optimizer};
use dsml_deep::params::{Bound, ParamStore};
use dsml_tensor::{Tape, Tensor, Var};

#[derive(Clone, Debug, dsml_derive::State)]
pub struct DreamerConfig {
    pub hidden: usize,
    /// Sizes of the deterministic and the random part of the state.
    pub memory: usize,
    pub latent: usize,
    pub model_lr: f32,
    pub lr: f32,
    pub gamma: f32,
    pub lambda: f32,
    /// Sequences per update and steps per sequence.
    pub batch: usize,
    pub length: usize,
    /// Imagined steps.
    pub horizon: usize,
    /// Information that the latent state may carry for free, in nats.
    pub free_nats: f32,
    pub entropy: f32,
    /// Episodes of random play before learning starts.
    pub warmup: usize,
    /// Updates after every episode.
    pub updates: usize,
}

impl Default for DreamerConfig {
    fn default() -> Self {
        DreamerConfig {
            hidden: 64,
            memory: 32,
            latent: 8,
            model_lr: 3e-3,
            lr: 1e-3,
            gamma: 0.97,
            lambda: 0.95,
            batch: 16,
            length: 12,
            horizon: 10,
            free_nats: 1.0,
            entropy: 1e-3,
            warmup: 5,
            updates: 30,
        }
    }
}

/// The recurrent state-space model.
#[derive(Clone, Debug, dsml_derive::State)]
struct WorldModel {
    ps: ParamStore,
    opt: Adam,
    /// Latent and action → input of the recurrent cell.
    input: Linear,
    gates: Linear,
    candidate: Linear,
    /// Mean and spread of the latent before and after seeing the observation.
    prior: Mlp,
    posterior: Mlp,
    /// State → observation, reward, and whether the episode goes on.
    decoder: Mlp,
    memory: usize,
    latent: usize,
    obs_dim: usize,
}

impl WorldModel {
    fn new(obs_dim: usize, action_dim: usize, cfg: &DreamerConfig, rng: &mut Rng) -> Self {
        let mut ps = ParamStore::new();
        let (h, m, z) = (cfg.hidden, cfg.memory, cfg.latent);
        WorldModel {
            input: Linear::new(&mut ps, "input", z + action_dim, m, rng),
            gates: Linear::new(&mut ps, "gates", 2 * m, 2 * m, rng),
            candidate: Linear::new(&mut ps, "candidate", 2 * m, m, rng),
            prior: Mlp::new(&mut ps, "prior", &[m, h, 2 * z], "relu", rng),
            posterior: Mlp::new(&mut ps, "posterior", &[m + obs_dim, h, 2 * z], "relu", rng),
            decoder: Mlp::new(&mut ps, "decoder", &[m + z, h, obs_dim + 2], "relu", rng),
            opt: Adam::new(cfg.model_lr),
            ps,
            memory: m,
            latent: z,
            obs_dim,
        }
    }
    /// The next memory (a gated recurrent unit).
    fn advance<'t>(&self, p: &Bound<'t>, h: Var<'t>, z: Var<'t>, a: Var<'t>) -> Var<'t> {
        let x = self.input.forward(p, Var::cat(&[z, a], 1)).relu();
        let g = self.gates.forward(p, Var::cat(&[h, x], 1)).sigmoid();
        let reset = g.narrow(1, 0, self.memory);
        let update = g.narrow(1, self.memory, self.memory);
        let new = self
            .candidate
            .forward(p, Var::cat(&[reset.mul(h), x], 1))
            .tanh();
        h.add(update.mul(new.sub(h)))
    }
    fn gaussian<'t>(&self, out: Var<'t>) -> (Var<'t>, Var<'t>) {
        let mean = out.narrow(1, 0, self.latent);
        let std = out.narrow(1, self.latent, self.latent);
        (mean, std.sigmoid().add_scalar(0.1))
    }
    fn before<'t>(&self, p: &Bound<'t>, h: Var<'t>) -> (Var<'t>, Var<'t>) {
        self.gaussian(self.prior.forward(p, h, None))
    }
    fn after<'t>(&self, p: &Bound<'t>, h: Var<'t>, obs: Var<'t>) -> (Var<'t>, Var<'t>) {
        self.gaussian(self.posterior.forward(p, Var::cat(&[h, obs], 1), None))
    }
}

fn draw<'t>((mean, std): (Var<'t>, Var<'t>), rng: &mut Rng) -> Var<'t> {
    let shape = mean.shape();
    let n = shape.iter().product();
    let e = (0..n).map(|_| rng.normal() as f32).collect();
    mean.add(std.mul(constant(mean.tape(), &shape, e)))
}

/// `KL(a ‖ b)` of diagonal Gaussians, summed over the latent and averaged over rows.
fn divergence<'t>(a: (Var<'t>, Var<'t>), b: (Var<'t>, Var<'t>)) -> Var<'t> {
    let n = a.0.shape()[0] as f32;
    let d = a.0.sub(b.0);
    let spread = a.1.mul(a.1).add(d.mul(d)).div(b.1.mul(b.1));
    b.1.log()
        .sub(a.1.log())
        .add(spread.mul_scalar(0.5))
        .add_scalar(-0.5)
        .sum()
        .mul_scalar(1.0 / n)
}

#[derive(Clone, Debug, Default, dsml_derive::State)]
struct Episode {
    /// Observations, with one more entry than actions and rewards.
    obs: Vec<Vec<f32>>,
    actions: Vec<Vec<f32>>,
    rewards: Vec<f32>,
    terminal: bool,
}

/// What the agent remembers of the current episode.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Belief {
    memory: Vec<f32>,
    latent: Vec<f32>,
    action: Vec<f32>,
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct Dreamer {
    pub cfg: DreamerConfig,
    model: WorldModel,
    actor: SquashedPolicy,
    critic: Net,
    critic_target: Net,
    episodes: Vec<Episode>,
    action_dim: usize,
}

impl Dreamer {
    pub fn new(obs_dim: usize, action_dim: usize, cfg: DreamerConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let state = cfg.memory + cfg.latent;
        let critic = Net::new(&[state, cfg.hidden, 1], cfg.lr, &mut rng);
        Dreamer {
            model: WorldModel::new(obs_dim, action_dim, &cfg, &mut rng),
            actor: SquashedPolicy::new(state, action_dim, cfg.hidden, cfg.lr, &mut rng),
            critic_target: critic.clone(),
            critic,
            episodes: vec![],
            action_dim,
            cfg,
        }
    }
    /// The belief at the start of an episode.
    pub fn begin(&self) -> Belief {
        Belief {
            memory: vec![0.0; self.cfg.memory],
            latent: vec![0.0; self.cfg.latent],
            action: vec![0.0; self.action_dim],
        }
    }
    /// Update the belief with an observation and choose an action: a sample if `explore`, and
    /// the most likely one otherwise.
    pub fn act(&self, belief: &mut Belief, obs: &[f32], explore: bool, rng: &mut Rng) -> Vec<f32> {
        let tape = Tape::new();
        let p = self.model.ps.bind_frozen(&tape);
        let row = |v: &[f32]| constant(&tape, &[1, v.len()], v.to_vec());
        let (h, z) = (row(&belief.memory), row(&belief.latent));
        let h = self.model.advance(&p, h, z, row(&belief.action));
        let post = self.model.after(&p, h, row(obs));
        let z = if explore { draw(post, rng) } else { post.0 };
        belief.memory = h.value().data;
        belief.latent = z.value().data;
        let mut state = belief.memory.clone();
        state.extend_from_slice(&belief.latent);
        belief.action = if explore {
            self.actor.sample(&state, rng).0
        } else {
            self.actor.mean(&state)
        };
        belief.action.clone()
    }
    /// Train the model on recorded sequences. Returns the states it inferred, row by row.
    fn update_model(&mut self, rng: &mut Rng) -> Vec<f32> {
        let (n, d, ad) = (self.cfg.batch, self.model.obs_dim, self.action_dim);
        let picks: Vec<(usize, usize)> = (0..n)
            .map(|_| {
                let e = rng.gen_range(self.episodes.len());
                let len = self.episodes[e].obs.len();
                (e, rng.gen_range(len.saturating_sub(self.cfg.length) + 1))
            })
            .collect();
        let len = |e: usize| self.episodes[e].obs.len();
        let steps = picks.iter().map(|&(e, _)| len(e)).min().unwrap_or(1);
        let steps = steps.min(self.cfg.length);
        let tape = Tape::new();
        let p = self.model.ps.bind(&tape);
        let mut h = constant(&tape, &[n, self.cfg.memory], vec![0.0; n * self.cfg.memory]);
        let mut z = constant(&tape, &[n, self.cfg.latent], vec![0.0; n * self.cfg.latent]);
        let mut losses = vec![];
        let mut states = vec![];
        for t in 0..steps {
            // the action and reward before each observation; nothing before the first
            let (mut a, mut r) = (vec![0.0; n * ad], vec![0.0; n]);
            let (mut obs, mut go) = (vec![], vec![1.0; n]);
            for (i, &(e, start)) in picks.iter().enumerate() {
                let (e, at) = (&self.episodes[e], start + t);
                obs.extend_from_slice(&e.obs[at]);
                if at > 0 {
                    a[i * ad..(i + 1) * ad].copy_from_slice(&e.actions[at - 1]);
                    r[i] = e.rewards[at - 1];
                }
                if e.terminal && at + 1 == e.obs.len() {
                    go[i] = 0.0;
                }
            }
            let x = constant(&tape, &[n, d], obs.clone());
            h = self.model.advance(&p, h, z, constant(&tape, &[n, ad], a));
            let (prior, post) = (self.model.before(&p, h), self.model.after(&p, h, x));
            z = draw(post, rng);
            let state = Var::cat(&[h, z], 1);
            let out = self.model.decoder.forward(&p, state, None);
            let e = out.narrow(1, 0, d).sub(x);
            losses.push(e.mul(e).sum().mul_scalar(5.0 / n as f32));
            let e = out.narrow(1, d, 1).sub(constant(&tape, &[n, 1], r));
            losses.push(e.mul(e).sum().mul_scalar(5.0 / n as f32));
            let goal = Tensor::new(&[n, 1], go).expect("one flag per row");
            losses.push(out.narrow(1, d + 1, 1).bce_with_logits(&goal));
            let kl = divergence(post, prior);
            if kl.item() > self.cfg.free_nats {
                losses.push(kl);
            }
            states.extend(state.value().data);
        }
        let mut total = losses[0];
        losses[1..].iter().for_each(|l| total = total.add(*l));
        let mut g = p.grads(&tape.backward(total.mul_scalar(1.0 / steps as f32)));
        clip_grad_norm(&mut g, 10.0);
        self.model.opt.step(&mut self.model.ps, &g);
        states
    }
    /// Imagine trajectories from `states`; train the actor through the model, and the critic on
    /// the same trajectories.
    fn update_policy(&mut self, states: Vec<f32>, rng: &mut Rng) {
        let (m, s) = (self.cfg.memory, self.cfg.memory + self.cfg.latent);
        let n = states.len() / s;
        let d = self.model.obs_dim;
        let tape = Tape::new();
        let (pm, pc) = (
            self.model.ps.bind_frozen(&tape),
            self.critic_target.ps.bind_frozen(&tape),
        );
        let pa = self.actor.net.ps.bind(&tape);
        let mut state = constant(&tape, &[n, s], states.clone());
        let mut seen = vec![states];
        let (mut rewards, mut discounts, mut values) = (vec![], vec![], vec![]);
        let mut entropy = vec![];
        for _ in 0..self.cfg.horizon {
            let (a, logp) = self.actor.squash(self.actor.net.forward(&pa, state), rng);
            entropy.push(logp.mean());
            let (h, z) = (state.narrow(1, 0, m), state.narrow(1, m, s - m));
            let h = self.model.advance(&pm, h, z, a);
            state = Var::cat(&[h, draw(self.model.before(&pm, h), rng)], 1);
            let out = self.model.decoder.forward(&pm, state, None);
            rewards.push(out.narrow(1, d, 1));
            let go = out.narrow(1, d + 1, 1).sigmoid();
            discounts.push(go.mul_scalar(self.cfg.gamma));
            values.push(self.critic_target.forward(&pc, state));
            seen.push(state.value().data);
        }
        // λ-returns, backwards from the value of the last state
        let l = self.cfg.lambda;
        let mut g = values[values.len() - 1];
        let mut returns = vec![];
        for t in (0..self.cfg.horizon).rev() {
            let later = values[t].mul_scalar(1.0 - l).add(g.mul_scalar(l));
            g = rewards[t].add(discounts[t].mul(later));
            returns.push(g);
        }
        returns.reverse();
        let goals: Vec<Vec<f32>> = returns.iter().map(|r| r.value().data).collect();
        // how likely the episode still runs at every step weighs what is learned there
        let mut weight = vec![1.0f32; n];
        let mut weights = vec![];
        for g in &discounts {
            weights.push(weight.clone());
            let g = g.value().data;
            weight.iter_mut().zip(g).for_each(|(w, g)| *w *= g);
        }
        let mut loss = entropy[0].mul_scalar(self.cfg.entropy);
        for (t, r) in returns.iter().enumerate() {
            let w = constant(&tape, &[n, 1], weights[t].clone());
            loss = loss.sub(r.mul(w).mean());
            if t > 0 {
                loss = loss.add(entropy[t].mul_scalar(self.cfg.entropy));
            }
        }
        let scale = 1.0 / self.cfg.horizon as f32;
        let mut g = pa.grads(&tape.backward(loss.mul_scalar(scale)));
        self.actor.net.apply(&mut g);
        // the critic learns the returns of all imagined states but the last
        seen.pop();
        let rows = n * self.cfg.horizon;
        let (x, y) = (seen.concat(), goals.concat());
        let w: Vec<f32> = weights.concat();
        self.critic.train(|tape, p, net| {
            let v = net.forward(p, constant(tape, &[rows, s], x));
            let e = v.sub(constant(tape, &[rows, 1], y));
            e.mul(e).mul(constant(tape, &[rows, 1], w)).mean()
        });
        self.critic_target.track(&self.critic, 0.02);
    }
    /// Play `episodes` episodes and train after each. Returns the episodes' returns.
    pub fn learn<E: ContinuousEnv>(
        &mut self,
        env: &mut E,
        episodes: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let mut returns = vec![];
        for _ in 0..episodes {
            let random = self.episodes.len() < self.cfg.warmup.max(1);
            let mut belief = self.begin();
            let mut e = Episode::default();
            e.obs.push(env.reset(rng));
            loop {
                let a = if random {
                    (0..self.action_dim)
                        .map(|_| rng.uniform(-1.0, 1.0) as f32)
                        .collect()
                } else {
                    self.act(&mut belief, &e.obs[e.obs.len() - 1], true, rng)
                };
                let st = env.step(&a, rng);
                e.obs.push(st.obs);
                e.actions.push(a);
                e.rewards.push(st.reward);
                if st.done {
                    e.terminal = !env.truncated();
                    break;
                }
            }
            returns.push(e.rewards.iter().sum());
            self.episodes.push(e);
            if self.episodes.len() >= self.cfg.warmup.max(1) {
                for _ in 0..self.cfg.updates {
                    let states = self.update_model(rng);
                    self.update_policy(states, rng);
                }
            }
        }
        returns
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::continuous::{rollout_continuous, PointMass};

    #[test]
    fn dreamer_learns_in_imagination() {
        let scores = dsml_core::parallel::pool_map(vec![0u64, 1, 2], |seed| {
            let cfg = DreamerConfig {
                hidden: 32,
                memory: 16,
                latent: 4,
                ..Default::default()
            };
            let mut agent = Dreamer::new(1, 1, cfg, seed);
            agent.learn(&mut PointMass::default(), 40, &mut Rng::new(seed));
            let mut rng = Rng::new(9);
            let mut total = 0.0;
            for _ in 0..20 {
                let (mut belief, mut inner) = (agent.begin(), Rng::new(0));
                let act = |o: &[f32]| agent.act(&mut belief, o, false, &mut inner);
                total += rollout_continuous(&mut PointMass::default(), act, &mut rng);
            }
            total / 20.0
        });
        // random play earns about −13, and the best possible is about −1.2
        assert!(scores.iter().all(|&s| s > -4.0), "{scores:?}");
    }
}
