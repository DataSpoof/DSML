//! Learning when rewards are rare: hindsight experience replay (HER, Andrychowicz et al. 2017)
//! for tasks with a goal, and curiosity bonuses from random network distillation (RND, Burda et
//! al. 2019) and the intrinsic curiosity module (ICM, Pathak et al. 2017).

use crate::deep_q::DeepQ;
use crate::env::{Env, Step};
use crate::nets::{constant, one_hot, pick, Net};
use dsml_core::Rng;
use dsml_deep::params::Bound;
use dsml_tensor::{Tape, Var};

/// An environment whose task is given by a goal that changes from episode to episode.
pub trait GoalEnv {
    /// Start an episode: the observation and the goal.
    fn reset(&mut self, rng: &mut Rng) -> (Vec<f32>, Vec<f32>);
    /// Act and return the next observation.
    fn step(&mut self, action: usize, rng: &mut Rng) -> Vec<f32>;
    /// The goal that an observation fulfils.
    fn achieved(&self, obs: &[f32]) -> Vec<f32>;
    fn reached(&self, achieved: &[f32], goal: &[f32]) -> bool {
        achieved.iter().zip(goal).all(|(a, g)| (a - g).abs() < 1e-3)
    }
    fn n_actions(&self) -> usize;
    /// Steps per episode.
    fn horizon(&self) -> usize;
}

/// `bits` switches that have to match a random pattern; every action flips one of them. The
/// reward says only whether everything matches, so plain Q-learning sees no reward from about a
/// dozen bits on.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct BitFlip {
    state: Vec<f32>,
}

impl BitFlip {
    pub fn new(bits: usize) -> Self {
        BitFlip {
            state: vec![0.0; bits.max(1)],
        }
    }
}

impl GoalEnv for BitFlip {
    fn reset(&mut self, rng: &mut Rng) -> (Vec<f32>, Vec<f32>) {
        let n = self.state.len();
        let mut draw = || -> Vec<f32> { (0..n).map(|_| rng.gen_range(2) as f32).collect() };
        self.state = draw();
        (self.state.clone(), draw())
    }
    fn step(&mut self, action: usize, _rng: &mut Rng) -> Vec<f32> {
        self.state[action] = 1.0 - self.state[action];
        self.state.clone()
    }
    fn achieved(&self, obs: &[f32]) -> Vec<f32> {
        obs.to_vec()
    }
    fn n_actions(&self) -> usize {
        self.state.len()
    }
    fn horizon(&self) -> usize {
        self.state.len()
    }
}

/// Play one episode towards a goal; the policy sees the observation followed by the goal.
/// Returns whether the goal was reached.
pub fn try_goal<E: GoalEnv>(
    env: &mut E,
    mut policy: impl FnMut(&[f32]) -> usize,
    rng: &mut Rng,
) -> bool {
    let (mut obs, goal) = env.reset(rng);
    for _ in 0..env.horizon() {
        if env.reached(&env.achieved(&obs), &goal) {
            return true;
        }
        obs = env.step(policy(&[&obs[..], &goal[..]].concat()), rng);
    }
    env.reached(&env.achieved(&obs), &goal)
}

/// Train a deep Q agent (with `n_step` 1 and observations followed by goals as input) with
/// hindsight: besides the real goal, every step is stored for `relabels` goals that the episode
/// reached later, so that failures teach something too. The reward is 0 at the goal and −1
/// elsewhere. Returns whether each episode reached its goal.
pub fn learn_with_hindsight<E: GoalEnv>(
    agent: &mut DeepQ,
    env: &mut E,
    episodes: usize,
    relabels: usize,
    rng: &mut Rng,
) -> Vec<bool> {
    let mut won = vec![];
    for _ in 0..episodes {
        let (mut obs, goal) = env.reset(rng);
        let mut path = vec![];
        let mut success = env.reached(&env.achieved(&obs), &goal);
        while path.len() < env.horizon() && !success {
            let a = agent.act(&[&obs[..], &goal[..]].concat(), rng);
            let next = env.step(a, rng);
            success = env.reached(&env.achieved(&next), &goal);
            path.push((std::mem::replace(&mut obs, next.clone()), a, next));
        }
        for t in 0..path.len() {
            let mut goals = vec![goal.clone()];
            for _ in 0..relabels {
                let later = t + rng.gen_range(path.len() - t);
                goals.push(env.achieved(&path[later].2));
            }
            let (o, a, next) = &path[t];
            for g in &goals {
                let hit = env.reached(&env.achieved(next), g);
                let reward = if hit { 0.0 } else { -1.0 };
                let (x, y) = ([&o[..], &g[..]].concat(), [&next[..], &g[..]].concat());
                agent.store(&x, *a, reward, &y, hit, true);
            }
        }
        (0..path.len()).for_each(|_| agent.update(rng));
        won.push(success);
    }
    won
}

/// Where the bonus for new experience comes from.
#[derive(Clone, Debug, dsml_derive::State)]
#[allow(clippy::large_enum_variant)] // there is one per environment
pub enum Bonus {
    /// Random network distillation: the error of a network that learns to copy a fixed random
    /// one, which stays large where it was rarely trained. (fixed, learner)
    Rnd(Net, Net),
    /// Intrinsic curiosity: the error in predicting the features of the next observation, with
    /// features trained to tell which action was taken. (features, action guess, prediction)
    Icm(Net, Net, Net),
}

/// An environment that adds a curiosity bonus to the rewards. Train any agent on it, and
/// evaluate the agent on the inner environment.
#[derive(Clone, Debug)]
pub struct Curious<E> {
    pub env: E,
    bonus: Bonus,
    /// Size of a typical bonus.
    pub scale: f32,
    /// Steps between updates of the bonus networks.
    pub update_every: usize,
    obs: Vec<f32>,
    /// Recorded steps: observation, action, next observation.
    recent: (Vec<f32>, Vec<usize>, Vec<f32>),
    /// Mean of the squared raw bonus over all steps so far, and their number.
    size: (f32, f32),
    /// Sum of the inner environment's rewards.
    pub collected: f32,
}

const FEATURES: usize = 16;

impl<E: Env> Curious<E> {
    fn new(env: E, bonus: Bonus, scale: f32) -> Self {
        Curious {
            env,
            bonus,
            scale,
            update_every: 64,
            obs: vec![],
            recent: Default::default(),
            size: (0.0, 0.0),
            collected: 0.0,
        }
    }
    /// With a bonus from random network distillation.
    pub fn rnd(env: E, hidden: usize, lr: f32, scale: f32, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let sizes = [env.obs_dim(), hidden, FEATURES];
        let fixed = Net::new(&sizes, 0.0, &mut rng);
        let learner = Net::new(&sizes, lr, &mut rng);
        Self::new(env, Bonus::Rnd(fixed, learner), scale)
    }
    /// With a bonus from the intrinsic curiosity module.
    pub fn icm(env: E, hidden: usize, lr: f32, scale: f32, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let k = env.n_actions();
        let bonus = Bonus::Icm(
            Net::new(&[env.obs_dim(), hidden, FEATURES], lr, &mut rng),
            Net::new(&[2 * FEATURES, hidden, k], lr, &mut rng),
            Net::new(&[FEATURES + k, hidden, FEATURES], lr, &mut rng),
        );
        Self::new(env, bonus, scale)
    }
    fn surprise(&self, obs: &[f32], action: usize, next: &[f32]) -> f32 {
        let distance = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f32>() / a.len() as f32
        };
        match &self.bonus {
            Bonus::Rnd(fixed, learner) => distance(&fixed.predict(next), &learner.predict(next)),
            Bonus::Icm(features, _, forward) => {
                let mut x = features.predict(obs);
                x.extend(one_hot(&[action], self.env.n_actions()));
                distance(&forward.predict(&x), &features.predict(next))
            }
        }
    }
    fn train(&mut self) {
        let (obs, actions, next) = std::mem::take(&mut self.recent);
        let (n, k) = (actions.len(), self.env.n_actions());
        let d = obs.len() / n;
        match &mut self.bonus {
            Bonus::Rnd(fixed, learner) => {
                let goal = fixed.predict(&next);
                learner.fit_mse(&next, &goal);
            }
            Bonus::Icm(features, inverse, forward) => {
                let tape = Tape::new();
                let p: [Bound; 3] = [
                    features.ps.bind(&tape),
                    inverse.ps.bind(&tape),
                    forward.ps.bind(&tape),
                ];
                let a = features.forward(&p[0], constant(&tape, &[n, d], obs));
                let b = features.forward(&p[0], constant(&tape, &[n, d], next));
                let guess = inverse.forward(&p[1], Var::cat(&[a, b], 1)).log_softmax();
                let taken = constant(&tape, &[n, k], one_hot(&actions, k));
                // the features only serve the inverse model, or they would become constant
                let x = Var::cat(&[a.detach(), taken], 1);
                let error = forward.forward(&p[2], x).sub(b.detach());
                let loss = error.mul(error).mean().sub(pick(guess, &actions).mean());
                let g = tape.backward(loss);
                features.apply(&mut p[0].grads(&g));
                inverse.apply(&mut p[1].grads(&g));
                forward.apply(&mut p[2].grads(&g));
            }
        }
    }
}

impl<E: Env> Env for Curious<E> {
    fn reset(&mut self, rng: &mut Rng) -> Vec<f32> {
        self.obs = self.env.reset(rng);
        self.obs.clone()
    }
    fn step(&mut self, action: usize, rng: &mut Rng) -> Step {
        let mut st = self.env.step(action, rng);
        self.collected += st.reward;
        let raw = self.surprise(&self.obs, action, &st.obs);
        // measured against its size over all of training, so the bonus fades as less is new
        self.size.1 += 1.0;
        self.size.0 += (raw * raw - self.size.0) / self.size.1;
        st.reward += self.scale * raw / self.size.0.sqrt().max(1e-8);
        self.recent.0.extend_from_slice(&self.obs);
        self.recent.1.push(action);
        self.recent.2.extend_from_slice(&st.obs);
        self.obs = st.obs.clone();
        if self.recent.1.len() >= self.update_every.max(1) {
            self.train();
        }
        st
    }
    fn n_actions(&self) -> usize {
        self.env.n_actions()
    }
    fn obs_dim(&self) -> usize {
        self.env.obs_dim()
    }
    fn truncated(&self) -> bool {
        self.env.truncated()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::actor_critic::{Collector, Ppo};
    use crate::deep_q::DeepQConfig;
    use crate::envs::SparseChain;

    #[test]
    fn hindsight_solves_bit_flipping() {
        let rates = dsml_core::parallel::pool_map(vec![(0, 0u64), (0, 1), (4, 0), (4, 1)], |job| {
            let (relabels, seed) = job;
            let mut env = BitFlip::new(12);
            let cfg = DeepQConfig {
                gamma: 0.95,
                double: true,
                eps_decay_steps: 8000,
                target_sync: 300,
                capacity: 50_000,
                ..Default::default()
            };
            let mut agent = DeepQ::new(24, 12, cfg, seed);
            let mut rng = Rng::new(seed);
            learn_with_hindsight(&mut agent, &mut env, 1500, relabels, &mut rng);
            let mut win = |_: &usize| try_goal(&mut env, |x| agent.act_greedy(x), &mut rng);
            (relabels, (0..100).filter(&mut win).count())
        });
        // the best possible is 100
        let fine = |r: &(usize, usize)| if r.0 == 0 { r.1 < 30 } else { r.1 > 80 };
        assert!(rates.iter().all(fine), "{rates:?}");
    }

    #[test]
    fn curiosity_finds_a_hidden_reward() {
        // how often PPO reaches the goal while it trains
        fn goals<E: Env>(env: E, seed: u64, found: impl Fn(&E, &[f32]) -> f32) -> f32 {
            let mut rng = Rng::new(seed);
            let mut agent = Ppo::new(env.obs_dim(), 2, 32, 3e-3, seed);
            let mut col = Collector::new(env, &mut rng);
            let returns = agent.learn(&mut col, 30_000, &mut rng);
            found(&col.env, &returns)
        }
        let jobs: Vec<(usize, u64)> = (0..3).flat_map(|b| [(b, 0), (b, 1), (b, 2)]).collect();
        let found = dsml_core::parallel::pool_map(jobs, |(bonus, seed)| {
            let env = SparseChain::new(18);
            let inner = |c: &Curious<SparseChain>, _: &[f32]| c.collected;
            let n = match bonus {
                0 => goals(env, seed, |_, returns| returns.iter().sum()),
                1 => goals(Curious::rnd(env, 32, 1e-3, 0.05, seed), seed, inner),
                _ => goals(Curious::icm(env, 32, 1e-3, 0.05, seed), seed, inner),
            };
            (["none", "rnd", "icm"][bonus], n)
        });
        // the middle of three seeds, as a single run can be lucky or unlucky
        let median = |i: usize| {
            let mut n: Vec<f32> = found[3 * i..3 * i + 3].iter().map(|s| s.1).collect();
            n.sort_by(f32::total_cmp);
            n[1]
        };
        let fine = median(0) < 5.0 && median(1) > 30.0 && median(2) > 30.0;
        assert!(fine, "{found:?}");
    }
}
