//! More environments: finite MDPs, classic control, bandits with context, and puzzles that need
//! memory or goals.

use crate::env::{Env, GridWorld, Step};
use dsml_core::Rng;

/// One possible result of an action in a finite MDP.
#[derive(Clone, Copy, Debug, PartialEq, dsml_derive::State)]
pub struct Outcome {
    pub prob: f32,
    pub next: usize,
    pub reward: f32,
    /// The episode ends here.
    pub terminal: bool,
}

/// A finite Markov decision process with a known model.
pub trait Mdp {
    fn n_states(&self) -> usize;
    fn n_actions(&self) -> usize;
    fn start(&self) -> usize {
        0
    }
    /// All outcomes of action `a` in state `s`; their probabilities add up to 1.
    fn outcomes(&self, s: usize, a: usize) -> Vec<Outcome>;
    /// Longest episode when sampling.
    fn horizon(&self) -> usize {
        200
    }
    /// Draw one outcome.
    fn sample(&self, s: usize, a: usize, rng: &mut Rng) -> Outcome {
        let all = self.outcomes(s, a);
        let mut u = rng.next_f64() as f32;
        for o in &all {
            u -= o.prob;
            if u < 0.0 {
                return *o;
            }
        }
        all[all.len() - 1]
    }
}

/// Average undiscounted return of a deterministic policy over sampled episodes.
pub fn evaluate_policy<M: Mdp>(m: &M, policy: &[usize], episodes: usize, rng: &mut Rng) -> f32 {
    let mut total = 0.0;
    for _ in 0..episodes {
        let mut s = m.start();
        for _ in 0..m.horizon() {
            let o = m.sample(s, policy[s], rng);
            total += o.reward;
            s = o.next;
            if o.terminal {
                break;
            }
        }
    }
    total / episodes.max(1) as f32
}

impl Mdp for GridWorld {
    fn n_states(&self) -> usize {
        self.width * self.height
    }
    fn n_actions(&self) -> usize {
        4
    }
    fn horizon(&self) -> usize {
        self.max_steps
    }
    fn outcomes(&self, s: usize, a: usize) -> Vec<Outcome> {
        let to = |a: usize, prob: f32| {
            let (next, reward) = self.transition(s, a);
            Outcome {
                prob,
                next,
                reward,
                terminal: self.is_terminal(next),
            }
        };
        let slip = self.slip as f32;
        let mut out = vec![to(a, 1.0 - slip)];
        if slip > 0.0 {
            out.extend((0..4).map(|b| to(b, slip / 4.0)));
        }
        out
    }
}

/// The 4 × 4 frozen lake: reach the goal without falling into a hole. On slippery ice the agent
/// moves in the intended direction with probability 1/3 and sideways otherwise.
/// Actions: 0 left, 1 down, 2 right, 3 up.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct FrozenLake {
    pub slippery: bool,
}

impl Mdp for FrozenLake {
    fn n_states(&self) -> usize {
        16
    }
    fn n_actions(&self) -> usize {
        4
    }
    fn horizon(&self) -> usize {
        100
    }
    fn outcomes(&self, s: usize, a: usize) -> Vec<Outcome> {
        let hole = |s: usize| matches!(s, 5 | 7 | 11 | 12);
        let to = |a: usize, prob: f32| {
            let (r, c) = (s / 4, s % 4);
            let next = match a {
                0 => r * 4 + c.saturating_sub(1),
                1 => (r + 1).min(3) * 4 + c,
                2 => r * 4 + (c + 1).min(3),
                _ => r.saturating_sub(1) * 4 + c,
            };
            Outcome {
                prob,
                next,
                reward: f32::from(u8::from(next == 15)),
                terminal: next == 15 || hole(next),
            }
        };
        if s == 15 || hole(s) {
            return vec![Outcome {
                prob: 1.0,
                next: s,
                reward: 0.0,
                terminal: true,
            }];
        }
        if self.slippery {
            [(a + 3) % 4, a, (a + 1) % 4]
                .iter()
                .map(|&b| to(b, 1.0 / 3.0))
                .collect()
        } else {
            vec![to(a, 1.0)]
        }
    }
}

/// Cliff walking (Sutton & Barto, example 6.6): 4 × 12 cells, −1 per step, and −100 and back to
/// the start for stepping off the cliff. Actions: 0 up, 1 right, 2 down, 3 left.
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct CliffWalking {}

impl Mdp for CliffWalking {
    fn n_states(&self) -> usize {
        48
    }
    fn n_actions(&self) -> usize {
        4
    }
    fn start(&self) -> usize {
        36
    }
    fn outcomes(&self, s: usize, a: usize) -> Vec<Outcome> {
        let (r, c) = (s / 12, s % 12);
        let (r, c) = match a {
            0 => (r.saturating_sub(1), c),
            1 => (r, (c + 1).min(11)),
            2 => ((r + 1).min(3), c),
            _ => (r, c.saturating_sub(1)),
        };
        let cliff = r == 3 && (1..11).contains(&c);
        vec![Outcome {
            prob: 1.0,
            next: if cliff { 36 } else { r * 12 + c },
            reward: if s == 47 {
                0.0
            } else if cliff {
                -100.0
            } else {
                -1.0
            },
            terminal: s == 47 || (r == 3 && c == 11),
        }]
    }
}

/// An [`Mdp`] as an [`Env`] with one-hot observations.
#[derive(Clone, Debug)]
pub struct MdpEnv<M: Mdp> {
    pub mdp: M,
    s: usize,
    t: usize,
    ended: bool,
}

impl<M: Mdp> MdpEnv<M> {
    pub fn new(mdp: M) -> Self {
        MdpEnv {
            s: mdp.start(),
            t: 0,
            ended: false,
            mdp,
        }
    }
    fn obs(&self) -> Vec<f32> {
        crate::nets::one_hot(&[self.s], self.mdp.n_states())
    }
}

impl<M: Mdp> Env for MdpEnv<M> {
    fn reset(&mut self, _rng: &mut Rng) -> Vec<f32> {
        (self.s, self.t, self.ended) = (self.mdp.start(), 0, false);
        self.obs()
    }
    fn step(&mut self, action: usize, rng: &mut Rng) -> Step {
        let o = self.mdp.sample(self.s, action, rng);
        self.s = o.next;
        self.t += 1;
        self.ended = o.terminal;
        Step {
            obs: self.obs(),
            reward: o.reward,
            done: o.terminal || self.t >= self.mdp.horizon(),
        }
    }
    fn n_actions(&self) -> usize {
        self.mdp.n_actions()
    }
    fn obs_dim(&self) -> usize {
        self.mdp.n_states()
    }
    fn truncated(&self) -> bool {
        !self.ended
    }
}

/// Mountain car: drive an underpowered car up a hill. −1 per step until the goal, at most 200
/// steps. Actions: 0 push left, 1 coast, 2 push right.
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct MountainCar {
    x: f32,
    v: f32,
    t: usize,
}

impl Env for MountainCar {
    fn reset(&mut self, rng: &mut Rng) -> Vec<f32> {
        (self.x, self.v, self.t) = (rng.uniform(-0.6, -0.4) as f32, 0.0, 0);
        vec![self.x, self.v]
    }
    fn step(&mut self, action: usize, _rng: &mut Rng) -> Step {
        self.v += (action as f32 - 1.0) * 0.001 - 0.0025 * (3.0 * self.x).cos();
        self.v = self.v.clamp(-0.07, 0.07);
        self.x = (self.x + self.v).clamp(-1.2, 0.6);
        if self.x <= -1.2 && self.v < 0.0 {
            self.v = 0.0;
        }
        self.t += 1;
        Step {
            obs: vec![self.x, self.v],
            reward: -1.0,
            done: self.x >= 0.5 || self.t >= 200,
        }
    }
    fn n_actions(&self) -> usize {
        3
    }
    fn obs_dim(&self) -> usize {
        2
    }
    fn truncated(&self) -> bool {
        self.x < 0.5
    }
}

/// Linear contextual bandit: every arm has a hidden weight vector and pays
/// `context · weights + noise`.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct ContextualBandit {
    pub weights: Vec<Vec<f64>>,
    pub noise: f64,
}

impl ContextualBandit {
    /// Random unit-length weights.
    pub fn random(arms: usize, dim: usize, noise: f64, rng: &mut Rng) -> Self {
        let weights = (0..arms)
            .map(|_| {
                let w: Vec<f64> = (0..dim).map(|_| rng.normal()).collect();
                let n = w.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
                w.iter().map(|v| v / n).collect()
            })
            .collect();
        ContextualBandit { weights, noise }
    }
    pub fn mean(&self, arm: usize, context: &[f64]) -> f64 {
        self.weights[arm]
            .iter()
            .zip(context)
            .map(|(a, b)| a * b)
            .sum()
    }
    pub fn pull(&self, arm: usize, context: &[f64], rng: &mut Rng) -> f64 {
        self.mean(arm, context) + self.noise * rng.normal()
    }
}

/// A corridor that needs memory: the first observation shows which way the reward lies, and the
/// agent has to choose at the far end, where the cue is no longer visible.
/// Observation: `[cue, at the end, 1]`. The two actions only matter at the end: +1 or −1.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct MemoryCorridor {
    pub length: usize,
    cue: f32,
    t: usize,
}

impl MemoryCorridor {
    pub fn new(length: usize) -> Self {
        MemoryCorridor {
            length: length.max(1),
            cue: 1.0,
            t: 0,
        }
    }
    fn obs(&self) -> Vec<f32> {
        let cue = if self.t == 0 { self.cue } else { 0.0 };
        vec![cue, f32::from(u8::from(self.t == self.length)), 1.0]
    }
}

impl Env for MemoryCorridor {
    fn reset(&mut self, rng: &mut Rng) -> Vec<f32> {
        self.cue = if rng.bernoulli(0.5) { 1.0 } else { -1.0 };
        self.t = 0;
        self.obs()
    }
    fn step(&mut self, action: usize, _rng: &mut Rng) -> Step {
        let done = self.t >= self.length;
        let right = (action == 1) == (self.cue > 0.0);
        self.t += 1;
        Step {
            obs: self.obs(),
            reward: match (done, right) {
                (false, _) => 0.0,
                (true, true) => 1.0,
                (true, false) => -1.0,
            },
            done,
        }
    }
    fn n_actions(&self) -> usize {
        2
    }
    fn obs_dim(&self) -> usize {
        3
    }
}

/// A chain that defeats random exploration: only `length` correct actions in a row reach the
/// reward of 1; a wrong one goes back to the start. Which action is correct depends on the
/// position (see [`SparseChain::correct`]). Episodes last `length + 4` steps.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct SparseChain {
    pub length: usize,
    pos: usize,
    t: usize,
}

impl SparseChain {
    pub fn new(length: usize) -> Self {
        SparseChain {
            length: length.max(1),
            pos: 0,
            t: 0,
        }
    }
    /// The action that leads on from a position.
    pub fn correct(pos: usize) -> usize {
        usize::from(pos % 3 != 1)
    }
    fn obs(&self) -> Vec<f32> {
        crate::nets::one_hot(&[self.pos], self.length + 1)
    }
}

impl Env for SparseChain {
    fn reset(&mut self, _rng: &mut Rng) -> Vec<f32> {
        (self.pos, self.t) = (0, 0);
        self.obs()
    }
    fn step(&mut self, action: usize, _rng: &mut Rng) -> Step {
        let right = action == Self::correct(self.pos);
        self.pos = if right { self.pos + 1 } else { 0 };
        self.t += 1;
        let goal = self.pos == self.length;
        Step {
            obs: self.obs(),
            reward: f32::from(u8::from(goal)),
            done: goal || self.t >= self.length + 4,
        }
    }
    fn n_actions(&self) -> usize {
        2
    }
    fn obs_dim(&self) -> usize {
        self.length + 1
    }
    fn truncated(&self) -> bool {
        self.pos != self.length
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outcome_probabilities_add_up() {
        let mut grid = GridWorld::new(3, 3, vec![4]);
        grid.slip = 0.3;
        let lake = FrozenLake { slippery: true };
        for s in 0..9 {
            for a in 0..4 {
                let p: f32 = grid.outcomes(s, a).iter().map(|o| o.prob).sum();
                let q: f32 = lake.outcomes(s, a).iter().map(|o| o.prob).sum();
                assert!((p - 1.0).abs() < 1e-6 && (q - 1.0).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn environments_follow_their_rules() {
        let cliff = CliffWalking {};
        let o = cliff.outcomes(36, 1)[0];
        assert_eq!((o.next, o.reward, o.terminal), (36, -100.0, false));
        assert!(cliff.outcomes(35, 2)[0].terminal);
        let mut rng = Rng::new(0);
        let mut chain = SparseChain::new(5);
        let best = |o: &[f32]| SparseChain::correct(crate::nets::argmax(o));
        assert_eq!(crate::env::rollout(&mut chain, best, &mut rng), 1.0);
        assert!(!chain.truncated());
        // rocking the car with its own velocity reaches the top, constant pushing does not
        let mut car = MountainCar::default();
        let swing = |o: &[f32]| if o[1] < 0.0 { 0 } else { 2 };
        assert!(crate::env::rollout(&mut car, swing, &mut rng) > -200.0);
        assert_eq!(crate::env::rollout(&mut car, |_| 2, &mut rng), -200.0);
        assert!(car.truncated());
        let mut mem = MemoryCorridor::new(3);
        let mut cue = 0.0;
        let recall = |o: &[f32]| {
            if o[0] != 0.0 {
                cue = o[0];
            }
            usize::from(cue > 0.0)
        };
        assert_eq!(crate::env::rollout(&mut mem, recall, &mut rng), 1.0);
    }
}
