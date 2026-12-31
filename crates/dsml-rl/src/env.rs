//! Environments.

use dsml_core::Rng;

/// Result of one environment step.
#[derive(Clone, Debug, PartialEq, dsml_derive::State)]
pub struct Step {
    pub obs: Vec<f32>,
    pub reward: f32,
    pub done: bool,
}

/// Episodic environment with a discrete action space.
pub trait Env {
    fn reset(&mut self, rng: &mut Rng) -> Vec<f32>;
    fn step(&mut self, action: usize, rng: &mut Rng) -> Step;
    fn n_actions(&self) -> usize;
    fn obs_dim(&self) -> usize;
    /// Whether the last `done` came from a time limit, not from the task: the state still has
    /// a future, so learners keep bootstrapping from it.
    fn truncated(&self) -> bool {
        false
    }
}

/// Deterministic grid world. Start top-left, goal bottom-right (+1), optional pits (−1),
/// −0.01 per step. Actions: 0 up, 1 right, 2 down, 3 left. Observation is a one-hot state.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct GridWorld {
    pub width: usize,
    pub height: usize,
    pub pits: Vec<usize>,
    pub max_steps: usize,
    /// Probability that the chosen action is replaced by a random one.
    pub slip: f64,
    pos: usize,
    t: usize,
}
impl GridWorld {
    pub fn new(width: usize, height: usize, pits: Vec<usize>) -> Self {
        GridWorld {
            width,
            height,
            pits,
            max_steps: 4 * width * height,
            slip: 0.0,
            pos: 0,
            t: 0,
        }
    }
    pub fn n_states(&self) -> usize {
        self.width * self.height
    }
    pub fn goal(&self) -> usize {
        self.n_states() - 1
    }
    pub fn state(&self) -> usize {
        self.pos
    }
    pub fn is_terminal(&self, s: usize) -> bool {
        s == self.goal() || self.pits.contains(&s)
    }
    /// Deterministic model: (next state, reward).
    pub fn transition(&self, s: usize, a: usize) -> (usize, f32) {
        if self.is_terminal(s) {
            return (s, 0.0);
        }
        let (x, y) = (s % self.width, s / self.width);
        let (nx, ny) = match a {
            0 => (x, y.saturating_sub(1)),
            1 => ((x + 1).min(self.width - 1), y),
            2 => (x, (y + 1).min(self.height - 1)),
            _ => (x.saturating_sub(1), y),
        };
        let ns = ny * self.width + nx;
        let r = if ns == self.goal() {
            1.0
        } else if self.pits.contains(&ns) {
            -1.0
        } else {
            -0.01
        };
        (ns, r)
    }
    fn one_hot(&self) -> Vec<f32> {
        let mut v = vec![0.0; self.n_states()];
        v[self.pos] = 1.0;
        v
    }
}
impl Env for GridWorld {
    fn reset(&mut self, _rng: &mut Rng) -> Vec<f32> {
        self.pos = 0;
        self.t = 0;
        self.one_hot()
    }
    fn step(&mut self, action: usize, rng: &mut Rng) -> Step {
        let a = if self.slip > 0.0 && rng.next_f64() < self.slip {
            rng.gen_range(4)
        } else {
            action
        };
        let (ns, r) = self.transition(self.pos, a);
        self.pos = ns;
        self.t += 1;
        Step {
            obs: self.one_hot(),
            reward: r,
            done: self.is_terminal(ns) || self.t >= self.max_steps,
        }
    }
    fn n_actions(&self) -> usize {
        4
    }
    fn obs_dim(&self) -> usize {
        self.n_states()
    }
    fn truncated(&self) -> bool {
        !self.is_terminal(self.pos)
    }
}

/// Cart-pole balancing (Barto, Sutton & Anderson 1983 dynamics, Euler integration).
/// Reward +1 per step; episode ends when |θ| > 12° or |x| > 2.4 or after `max_steps`.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct CartPole {
    pub max_steps: usize,
    s: [f32; 4],
    t: usize,
}
impl Default for CartPole {
    fn default() -> Self {
        CartPole {
            max_steps: 200,
            s: [0.0; 4],
            t: 0,
        }
    }
}
impl Env for CartPole {
    fn reset(&mut self, rng: &mut Rng) -> Vec<f32> {
        for v in self.s.iter_mut() {
            *v = rng.uniform(-0.05, 0.05) as f32;
        }
        self.t = 0;
        self.s.to_vec()
    }
    fn step(&mut self, action: usize, _rng: &mut Rng) -> Step {
        let (g, mc, mp, l, fmag, tau) = (9.8f32, 1.0f32, 0.1f32, 0.5f32, 10.0f32, 0.02f32);
        let [x, xd, th, thd] = self.s;
        let f = if action == 1 { fmag } else { -fmag };
        let (ct, st) = (th.cos(), th.sin());
        let total = mc + mp;
        let temp = (f + mp * l * thd * thd * st) / total;
        let thacc = (g * st - ct * temp) / (l * (4.0 / 3.0 - mp * ct * ct / total));
        let xacc = temp - mp * l * thacc * ct / total;
        self.s = [
            x + tau * xd,
            xd + tau * xacc,
            th + tau * thd,
            thd + tau * thacc,
        ];
        self.t += 1;
        let fail = self.s[0].abs() > 2.4 || self.s[2].abs() > 12f32.to_radians();
        Step {
            obs: self.s.to_vec(),
            reward: 1.0,
            done: fail || self.t >= self.max_steps,
        }
    }
    fn n_actions(&self) -> usize {
        2
    }
    fn obs_dim(&self) -> usize {
        4
    }
    fn truncated(&self) -> bool {
        self.s[0].abs() <= 2.4 && self.s[2].abs() <= 12f32.to_radians()
    }
}

/// Stationary Bernoulli multi-armed bandit.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Bandit {
    pub probs: Vec<f64>,
}
impl Bandit {
    pub fn pull(&self, arm: usize, rng: &mut Rng) -> f64 {
        if rng.next_f64() < self.probs[arm] {
            1.0
        } else {
            0.0
        }
    }
    pub fn best(&self) -> f64 {
        self.probs.iter().cloned().fold(f64::MIN, f64::max)
    }
}

/// Run one episode with a policy closure; returns the total reward.
pub fn rollout<E: Env, P: FnMut(&[f32]) -> usize>(
    env: &mut E,
    mut policy: P,
    rng: &mut Rng,
) -> f32 {
    let mut obs = env.reset(rng);
    let mut total = 0.0;
    loop {
        let s = env.step(policy(&obs), rng);
        total += s.reward;
        if s.done {
            return total;
        }
        obs = s.obs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn envs_behave() {
        let mut rng = Rng::new(0);
        let mut g = GridWorld::new(3, 3, vec![4]);
        g.reset(&mut rng);
        let s = g.step(1, &mut rng);
        assert_eq!((g.state(), s.done), (1, false));
        assert_eq!(g.transition(7, 1), (8, 1.0));
        let mut cp = CartPole::default();
        let r = rollout(&mut cp, |_| 0, &mut rng);
        assert!(r < 50.0, "constant push falls quickly");
    }
}
