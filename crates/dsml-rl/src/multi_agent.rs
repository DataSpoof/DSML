//! Several agents in one environment: independent Q-learning (Tan 1993), value decomposition
//! (VDN, Sunehag et al. 2018), QMIX (Rashid et al. 2018), MAPPO (Yu et al. 2022) and MADDPG (Lowe
//! et al. 2017).

use crate::nets::{argmax, constant, gae, normalise, sample, softmax, with_gradient, Net};
use crate::policy::{actor_critic_grads, clipped_weights, fit_value};
use dsml_core::Rng;
use dsml_tensor::{Tape, Var};

/// What happens after every agent has acted.
#[derive(Clone, Debug)]
pub struct JointStep {
    /// One observation per agent.
    pub obs: Vec<Vec<f32>>,
    /// One reward per agent.
    pub rewards: Vec<f32>,
    pub done: bool,
}

/// An environment in which all agents act at the same time. Each action is a vector: a single
/// index for discrete environments, and values in `[-1, 1]` for continuous ones.
pub trait MultiAgentEnv {
    fn reset(&mut self, rng: &mut Rng) -> Vec<Vec<f32>>;
    fn step(&mut self, actions: &[Vec<f32>], rng: &mut Rng) -> JointStep;
    fn n_agents(&self) -> usize;
    fn obs_dim(&self) -> usize;
    /// The number of choices, or the length of a continuous action.
    fn n_actions(&self) -> usize;
    /// What a central learner may see in training; by default all observations together.
    fn state(&self, obs: &[Vec<f32>]) -> Vec<f32> {
        obs.concat()
    }
    /// Whether the last `done` came from a time limit, not from the task.
    fn truncated(&self) -> bool {
        false
    }
}

/// The two-step game of the QMIX paper. The first agent's first action picks one of two payoff
/// tables. The first always pays 7. The second pays 8 if both agents choose their second action,
/// 0 if both choose the first and 1 otherwise. Reaching 8 needs values that depend on both
/// agents together, which sums of separate values cannot express.
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct TwoStepGame {
    /// 0 at the start, then 1 or 2.
    state: usize,
}

impl TwoStepGame {
    fn obs(&self) -> Vec<Vec<f32>> {
        vec![crate::nets::one_hot(&[self.state], 3); 2]
    }
}

impl MultiAgentEnv for TwoStepGame {
    fn reset(&mut self, _rng: &mut Rng) -> Vec<Vec<f32>> {
        self.state = 0;
        self.obs()
    }
    fn step(&mut self, actions: &[Vec<f32>], _rng: &mut Rng) -> JointStep {
        let (a, b) = (actions[0][0] as usize, actions[1][0] as usize);
        let reward = match self.state {
            0 => 0.0,
            1 => 7.0,
            _ => [[0.0, 1.0], [1.0, 8.0]][a][b],
        };
        let done = self.state != 0;
        if !done {
            self.state = 1 + a;
        }
        JointStep {
            obs: self.obs(),
            rewards: vec![reward; 2],
            done,
        }
    }
    fn n_agents(&self) -> usize {
        2
    }
    fn obs_dim(&self) -> usize {
        3
    }
    fn n_actions(&self) -> usize {
        2
    }
    fn state(&self, obs: &[Vec<f32>]) -> Vec<f32> {
        obs[0].clone()
    }
}

/// Two agents on the line `[-1, 1]` have to cover two posts, at −0.5 and 0.5. All share the
/// reward: minus the distance of each post to its closest agent. Moves are `left`, `stay` and
/// `right`, or any step up to 0.2 in the continuous version. Episodes last 15 steps.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Cover {
    pub continuous: bool,
    at: Vec<f32>,
    t: usize,
}

impl Cover {
    pub fn new(continuous: bool) -> Self {
        Cover {
            continuous,
            at: vec![0.0; 2],
            t: 0,
        }
    }
    fn obs(&self) -> Vec<Vec<f32>> {
        let (a, b) = (self.at[0], self.at[1]);
        vec![vec![a, b], vec![b, a]]
    }
}

impl MultiAgentEnv for Cover {
    fn reset(&mut self, rng: &mut Rng) -> Vec<Vec<f32>> {
        self.at = (0..2).map(|_| rng.uniform(-1.0, 1.0) as f32).collect();
        self.t = 0;
        self.obs()
    }
    fn step(&mut self, actions: &[Vec<f32>], _rng: &mut Rng) -> JointStep {
        for (x, a) in self.at.iter_mut().zip(actions) {
            let a = if self.continuous { a[0] } else { a[0] - 1.0 };
            *x = (*x + 0.2 * a.clamp(-1.0, 1.0)).clamp(-1.0, 1.0);
        }
        self.t += 1;
        let gap = |post: f32| {
            let d = self.at.iter().map(|x| (x - post).abs());
            d.fold(f32::INFINITY, f32::min)
        };
        JointStep {
            obs: self.obs(),
            rewards: vec![-gap(-0.5) - gap(0.5); 2],
            done: self.t >= 15,
        }
    }
    fn n_agents(&self) -> usize {
        2
    }
    fn obs_dim(&self) -> usize {
        2
    }
    fn n_actions(&self) -> usize {
        if self.continuous {
            1
        } else {
            3
        }
    }
    fn truncated(&self) -> bool {
        true
    }
}

/// Play one episode. The policy maps an agent's index and observation to its action. Returns
/// the mean total reward of the agents.
pub fn rollout_together<E: MultiAgentEnv>(
    env: &mut E,
    mut policy: impl FnMut(usize, &[f32]) -> Vec<f32>,
    rng: &mut Rng,
) -> f32 {
    let mut obs = env.reset(rng);
    let mut total = 0.0;
    loop {
        let act = |(i, o): (usize, &Vec<f32>)| policy(i, o);
        let actions: Vec<Vec<f32>> = obs.iter().enumerate().map(act).collect();
        let st = env.step(&actions, rng);
        total += st.rewards.iter().sum::<f32>() / st.rewards.len() as f32;
        if st.done {
            return total;
        }
        obs = st.obs;
    }
}

/// A recorded step of all agents.
#[derive(Clone, Debug, dsml_derive::State)]
struct Joint {
    /// Observations of all agents, one after the other.
    obs: Vec<f32>,
    state: Vec<f32>,
    actions: Vec<f32>,
    rewards: Vec<f32>,
    next_obs: Vec<f32>,
    next_state: Vec<f32>,
    live: f32,
}

#[derive(Clone, Debug, dsml_derive::State)]
struct JointMemory {
    capacity: usize,
    data: Vec<Joint>,
    next: usize,
}

impl JointMemory {
    fn push(&mut self, t: Joint) {
        if self.data.len() < self.capacity.max(1) {
            self.data.push(t);
        } else {
            self.data[self.next] = t;
        }
        self.next = (self.next + 1) % self.capacity.max(1);
    }
    fn sample(&self, n: usize, rng: &mut Rng) -> Vec<&Joint> {
        (0..n)
            .map(|_| &self.data[rng.gen_range(self.data.len())])
            .collect()
    }
}

/// Interact for `steps` steps, handing every step to `after`. Returns the finished episodes'
/// mean returns.
fn interact<E: MultiAgentEnv, A>(
    agent: &mut A,
    env: &mut E,
    steps: usize,
    act: impl Fn(&A, usize, &[f32], &mut Rng) -> Vec<f32>,
    mut after: impl FnMut(&mut A, Joint, &mut Rng),
    rng: &mut Rng,
) -> Vec<f32> {
    let (mut returns, mut total) = (vec![], 0.0);
    let mut obs = env.reset(rng);
    for _ in 0..steps {
        let actions: Vec<Vec<f32>> = (0..obs.len())
            .map(|i| act(agent, i, &obs[i], rng))
            .collect();
        let state = env.state(&obs);
        let st = env.step(&actions, rng);
        total += st.rewards.iter().sum::<f32>() / st.rewards.len() as f32;
        let step = Joint {
            obs: obs.concat(),
            state,
            actions: actions.concat(),
            rewards: st.rewards,
            next_obs: st.obs.concat(),
            next_state: env.state(&st.obs),
            live: f32::from(u8::from(!st.done || env.truncated())),
        };
        after(agent, step, rng);
        obs = if st.done {
            returns.push(std::mem::take(&mut total));
            env.reset(rng)
        } else {
            st.obs
        };
    }
    returns
}

/// How the agents' values make up the value of the team.
#[derive(Clone, Copy, Debug, PartialEq, Eq, dsml_derive::State)]
pub enum Mixer {
    /// They do not: every agent learns from its own reward as if it were alone.
    Independent,
    /// Value decomposition networks: their sum.
    Vdn,
    /// QMIX: a network that depends on the state and rises with every agent's value.
    Qmix,
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct QTeamConfig {
    pub hidden: usize,
    /// Width of the mixing network (QMIX only).
    pub mixing: usize,
    pub lr: f32,
    pub gamma: f32,
    pub tau: f32,
    pub batch: usize,
    pub capacity: usize,
    pub warmup: usize,
    pub eps_start: f64,
    pub eps_end: f64,
    pub eps_decay_steps: usize,
}

impl Default for QTeamConfig {
    fn default() -> Self {
        QTeamConfig {
            hidden: 32,
            mixing: 8,
            lr: 2e-3,
            gamma: 0.99,
            tau: 0.02,
            batch: 32,
            capacity: 10_000,
            warmup: 200,
            eps_start: 1.0,
            eps_end: 0.05,
            eps_decay_steps: 3000,
        }
    }
}

/// Deep Q-learning for a team: independent learners, VDN and QMIX. Every agent acts on its own
/// observation alone.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct QTeam {
    pub cfg: QTeamConfig,
    pub mixer: Mixer,
    /// One network per agent.
    nets: Vec<Net>,
    targets: Vec<Net>,
    /// State → weights and offsets of the mixing network.
    mixing: Net,
    mixing_target: Net,
    memory: JointMemory,
    pub steps: usize,
}

/// `x` where it is positive, and `eˣ − 1` elsewhere.
fn elu(x: Var) -> Var {
    let below = x.neg().relu().neg();
    x.relu().add(below.exp().add_scalar(-1.0))
}

impl QTeam {
    pub fn new<E: MultiAgentEnv>(env: &E, mixer: Mixer, cfg: QTeamConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let (n, h, e) = (env.n_agents(), cfg.hidden, cfg.mixing);
        let nets: Vec<Net> = (0..n)
            .map(|_| Net::new(&[env.obs_dim(), h, env.n_actions()], cfg.lr, &mut rng))
            .collect();
        let state = env.state(&vec![vec![0.0; env.obs_dim()]; n]).len();
        let mixing = Net::new(&[state, h, n * e + 2 * e + 1], cfg.lr, &mut rng);
        QTeam {
            mixer,
            targets: nets.clone(),
            nets,
            mixing_target: mixing.clone(),
            mixing,
            memory: JointMemory {
                capacity: cfg.capacity,
                data: vec![],
                next: 0,
            },
            steps: 0,
            cfg,
        }
    }
    pub fn act_greedy(&self, agent: usize, obs: &[f32]) -> usize {
        argmax(&self.nets[agent].predict(obs))
    }
    fn act(&self, agent: usize, obs: &[f32], rng: &mut Rng) -> Vec<f32> {
        let f = (self.steps as f64 / self.cfg.eps_decay_steps.max(1) as f64).min(1.0);
        let eps = self.cfg.eps_start + (self.cfg.eps_end - self.cfg.eps_start) * f;
        let a = if rng.next_f64() < eps {
            rng.gen_range(self.nets[agent].n_outputs())
        } else {
            self.act_greedy(agent, obs)
        };
        vec![a as f32]
    }
    /// The team's value `[n]` from the agents' values `[n, agents]` and the mixing network's
    /// output for the state.
    fn mix<'t>(&self, q: Var<'t>, w: Var<'t>) -> Var<'t> {
        let (n, k, e) = (q.shape()[0], self.nets.len(), self.cfg.mixing);
        // absolute weights make the result rise with every agent's value, so the agents' own
        // best actions are the team's best actions
        let first = w.narrow(1, 0, k * e).abs().reshape(&[n, k, e]);
        let offset = w.narrow(1, k * e, e);
        let second = w.narrow(1, k * e + e, e).abs();
        let last = w.narrow(1, k * e + 2 * e, 1).reshape(&[n]);
        let h = q.reshape(&[n, k, 1]).mul(first).sum_axis(1, false);
        let h = elu(h.add(offset));
        h.mul(second).sum_axis(1, false).add(last)
    }
    fn update(&mut self, rng: &mut Rng) {
        let batch = self.memory.sample(self.cfg.batch, rng);
        let (n, k) = (batch.len(), self.nets.len());
        let d = self.nets[0].n_inputs();
        let own = |i: usize, next: bool| -> Vec<f32> {
            let part = |t: &&Joint| {
                let o = if next { &t.next_obs } else { &t.obs };
                o[i * d..(i + 1) * d].to_vec()
            };
            batch.iter().flat_map(part).collect()
        };
        // the best next value of every agent, chosen by the online network
        let mut future = vec![0.0; n * k];
        for i in 0..k {
            let x = own(i, true);
            let (online, target) = (self.nets[i].predict(&x), self.targets[i].predict(&x));
            let a = self.nets[i].n_outputs();
            for r in 0..n {
                let row = r * a..(r + 1) * a;
                future[r * k + i] = target[row.clone()][argmax(&online[row])];
            }
        }
        let states = |next: bool| -> Vec<f32> {
            let part = |t: &&Joint| {
                if next {
                    t.next_state.clone()
                } else {
                    t.state.clone()
                }
            };
            batch.iter().flat_map(part).collect()
        };
        let tape = Tape::new();
        let bound: Vec<_> = self.nets.iter().map(|net| net.ps.bind(&tape)).collect();
        let columns: Vec<Var> = (0..k)
            .map(|i| {
                let net = &self.nets[i];
                let out = net.forward(&bound[i], constant(&tape, &[n, d], own(i, false)));
                let a: Vec<usize> = batch.iter().map(|t| t.actions[i] as usize).collect();
                crate::nets::pick(out, &a).reshape(&[n, 1])
            })
            .collect();
        let q = Var::cat(&columns, 1);
        let team: Vec<f32> = batch
            .iter()
            .map(|t| t.rewards.iter().sum::<f32>() / k as f32)
            .collect();
        let goal =
            |r: usize, reward: f32, value: f32| reward + self.cfg.gamma * batch[r].live * value;
        // the gradient of a squared error; cutting it off would fit medians instead of means
        let slopes = |now: &[f32], y: &[f32]| -> Vec<f32> {
            let d = now.iter().zip(y).map(|(q, y)| q - y);
            d.map(|v| v / n as f32).collect()
        };
        let pm = self.mixing.ps.bind(&tape);
        let loss = match self.mixer {
            Mixer::Independent => {
                let y: Vec<f32> = (0..n * k)
                    .map(|j| goal(j / k, batch[j / k].rewards[j % k], future[j]))
                    .collect();
                with_gradient(q, slopes(&q.value().data, &y))
            }
            Mixer::Vdn => {
                let total = q.sum_axis(1, false);
                let sum = |r: usize| future[r * k..(r + 1) * k].iter().sum::<f32>();
                let y: Vec<f32> = (0..n).map(|r| goal(r, team[r], sum(r))).collect();
                with_gradient(total, slopes(&total.value().data, &y))
            }
            Mixer::Qmix => {
                let s = self.mixing.n_inputs();
                let w = self
                    .mixing
                    .forward(&pm, constant(&tape, &[n, s], states(false)));
                let total = self.mix(q, w);
                let w = self.mixing_target.predict(&states(true));
                let w = constant(&tape, &[n, w.len() / n], w);
                let next = self.mix(constant(&tape, &[n, k], future), w).value().data;
                let y: Vec<f32> = (0..n).map(|r| goal(r, team[r], next[r])).collect();
                with_gradient(total, slopes(&total.value().data, &y))
            }
        };
        let g = tape.backward(loss);
        for (net, p) in self.nets.iter_mut().zip(&bound) {
            net.apply(&mut p.grads(&g));
        }
        if self.mixer == Mixer::Qmix {
            self.mixing.apply(&mut pm.grads(&g));
            self.mixing_target.track(&self.mixing, self.cfg.tau);
        }
        for (t, net) in self.targets.iter_mut().zip(&self.nets) {
            t.track(net, self.cfg.tau);
        }
    }
    /// Interact with `env` for `steps` steps and learn. Returns the finished episodes' returns.
    pub fn learn<E: MultiAgentEnv>(
        &mut self,
        env: &mut E,
        steps: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let after = |me: &mut Self, t: Joint, rng: &mut Rng| {
            me.memory.push(t);
            me.steps += 1;
            if me.steps >= me.cfg.warmup.max(1) {
                me.update(rng);
            }
        };
        interact(self, env, steps, Self::act, after, rng)
    }
}

/// Multi-agent PPO: every agent has its own policy, and one critic sees the whole state.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Mappo {
    pub policies: Vec<Net>,
    critic: Net,
    pub gamma: f32,
    pub lambda: f32,
    pub clip: f32,
    pub entropy_coef: f32,
    /// Environment steps per update.
    pub batch: usize,
    pub epochs: usize,
}

impl Mappo {
    pub fn new<E: MultiAgentEnv>(env: &E, hidden: usize, lr: f32, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let n = env.n_agents();
        let state = env.state(&vec![vec![0.0; env.obs_dim()]; n]).len();
        let sizes = [env.obs_dim(), hidden, hidden, env.n_actions()];
        Mappo {
            policies: (0..n)
                .map(|_| Net::new(&sizes, lr, &mut rng).scale_output(0.1))
                .collect(),
            critic: Net::new(&[state, hidden, hidden, 1], lr, &mut rng),
            gamma: 0.95,
            lambda: 0.95,
            clip: 0.2,
            entropy_coef: 0.01,
            batch: 600,
            epochs: 8,
        }
    }
    pub fn act_greedy(&self, agent: usize, obs: &[f32]) -> usize {
        argmax(&self.policies[agent].predict(obs))
    }
    /// Train for about `total_steps` environment steps. Returns the finished episodes' returns.
    pub fn learn<E: MultiAgentEnv>(
        &mut self,
        env: &mut E,
        total_steps: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let mut returns = vec![];
        for _ in 0..total_steps.div_ceil(self.batch.max(1)) {
            let mut steps: Vec<Joint> = vec![];
            let act = |me: &Self, i: usize, o: &[f32], rng: &mut Rng| {
                vec![sample(&softmax(&me.policies[i].predict(o)), rng) as f32]
            };
            // every update starts with a new episode
            let n = self.batch.max(1);
            returns.extend(interact(self, env, n, act, |_, t, _| steps.push(t), rng));
            let states: Vec<f32> = steps.iter().flat_map(|t| t.state.clone()).collect();
            let next: Vec<f32> = steps.iter().flat_map(|t| t.next_state.clone()).collect();
            let (v, next) = (self.critic.predict(&states), self.critic.predict(&next));
            let k = self.policies.len();
            let team: Vec<f32> = steps
                .iter()
                .map(|t| t.rewards.iter().sum::<f32>() / k as f32)
                .collect();
            let terminal: Vec<bool> = steps.iter().map(|t| t.live == 0.0).collect();
            // an episode ends where the next step does not start at its last state
            let ends: Vec<bool> = (0..n)
                .map(|t| t + 1 == n || steps[t].next_obs != steps[t + 1].obs)
                .collect();
            let mut adv = gae(&team, &v, &next, &terminal, &ends, self.gamma, self.lambda);
            let ret: Vec<f32> = adv.iter().zip(&v).map(|(a, v)| a + v).collect();
            normalise(&mut adv);
            for (i, policy) in self.policies.iter_mut().enumerate() {
                let d = policy.n_inputs();
                let obs: Vec<f32> = steps
                    .iter()
                    .flat_map(|t| t.obs[i * d..(i + 1) * d].to_vec())
                    .collect();
                let a: Vec<usize> = steps.iter().map(|t| t.actions[i] as usize).collect();
                let old = policy.predict(&obs);
                for _ in 0..self.epochs {
                    let w = clipped_weights(&policy.predict(&obs), &old, &a, &adv, self.clip);
                    let e = self.entropy_coef;
                    let mut g = actor_critic_grads(policy, None, &obs, &a, &w, &ret, e).0;
                    policy.apply(&mut g);
                }
            }
            fit_value(&mut self.critic, &states, &ret, self.epochs, 64, rng);
        }
        returns
    }
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct MaddpgConfig {
    pub hidden: usize,
    pub lr: f32,
    pub gamma: f32,
    pub tau: f32,
    pub batch: usize,
    pub capacity: usize,
    pub warmup: usize,
    /// Standard deviation of the exploration noise.
    pub noise: f32,
}

impl Default for MaddpgConfig {
    fn default() -> Self {
        MaddpgConfig {
            hidden: 32,
            lr: 1e-3,
            gamma: 0.95,
            tau: 0.01,
            batch: 64,
            capacity: 50_000,
            warmup: 500,
            noise: 0.2,
        }
    }
}

/// Multi-agent DDPG: every agent has its own deterministic policy, and in training a critic that
/// sees the observations and actions of all agents, which makes the others predictable.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Maddpg {
    pub cfg: MaddpgConfig,
    actors: Vec<Net>,
    actor_targets: Vec<Net>,
    critics: Vec<Net>,
    critic_targets: Vec<Net>,
    memory: JointMemory,
    pub steps: usize,
}

impl Maddpg {
    pub fn new<E: MultiAgentEnv>(env: &E, cfg: MaddpgConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let (n, d, k, h) = (env.n_agents(), env.obs_dim(), env.n_actions(), cfg.hidden);
        let mut nets = |sizes: &[usize], scale: f32| -> Vec<Net> {
            (0..n)
                .map(|_| Net::new(sizes, cfg.lr, &mut rng).scale_output(scale))
                .collect()
        };
        let actors = nets(&[d, h, h, k], 0.1);
        let critics = nets(&[n * (d + k), h, h, 1], 1.0);
        Maddpg {
            actor_targets: actors.clone(),
            actors,
            critic_targets: critics.clone(),
            critics,
            memory: JointMemory {
                capacity: cfg.capacity,
                data: vec![],
                next: 0,
            },
            steps: 0,
            cfg,
        }
    }
    pub fn act_deterministic(&self, agent: usize, obs: &[f32]) -> Vec<f32> {
        let out = self.actors[agent].predict(obs);
        out.iter().map(|v| v.tanh()).collect()
    }
    fn act(&self, agent: usize, obs: &[f32], rng: &mut Rng) -> Vec<f32> {
        let mut a = self.act_deterministic(agent, obs);
        for v in &mut a {
            *v = if self.steps < self.cfg.warmup {
                rng.uniform(-1.0, 1.0) as f32
            } else {
                (*v + self.cfg.noise * rng.normal() as f32).clamp(-1.0, 1.0)
            };
        }
        a
    }
    fn update(&mut self, rng: &mut Rng) {
        let batch = self.memory.sample(self.cfg.batch, rng);
        let (n, agents) = (batch.len(), self.actors.len());
        let (d, k) = (self.actors[0].n_inputs(), self.actors[0].n_outputs());
        let column = |x: &dyn Fn(&Joint) -> Vec<f32>| -> Vec<f32> {
            batch.iter().flat_map(|t| x(t)).collect()
        };
        // what the critics see next: all observations and the target policies' actions
        let mut next = column(&|t| {
            let mut x = t.next_obs.clone();
            x.resize(agents * (d + k), 0.0);
            x
        });
        for i in 0..agents {
            let own = column(&|t| t.next_obs[i * d..(i + 1) * d].to_vec());
            let a = self.actor_targets[i].predict(&own);
            for (r, a) in a.chunks_exact(k).enumerate() {
                let at = r * agents * (d + k) + agents * d + i * k;
                let slot = &mut next[at..at + k];
                slot.iter_mut().zip(a).for_each(|(s, a)| *s = a.tanh());
            }
        }
        let now = column(&|t| [&t.obs[..], &t.actions[..]].concat());
        let all_obs = column(&|t| t.obs.clone());
        for i in 0..agents {
            let future = self.critic_targets[i].predict(&next);
            let y: Vec<f32> = batch
                .iter()
                .zip(future)
                .map(|(t, q)| t.rewards[i] + self.cfg.gamma * t.live * q)
                .collect();
            self.critics[i].fit_mse(&now, &y);
            let own = column(&|t| t.obs[i * d..(i + 1) * d].to_vec());
            let critic = &self.critics[i];
            self.actors[i].train(|tape, p, net| {
                let a = net.forward(p, constant(tape, &[n, d], own)).tanh();
                let mut parts = vec![constant(tape, &[n, agents * d], all_obs.clone())];
                for j in 0..agents {
                    // the others act as recorded
                    parts.push(if j == i {
                        a
                    } else {
                        let other = column(&|t| t.actions[j * k..(j + 1) * k].to_vec());
                        constant(tape, &[n, k], other)
                    });
                }
                let q = critic.forward(&critic.ps.bind_frozen(tape), Var::cat(&parts, 1));
                q.mean().neg()
            });
        }
        let tau = self.cfg.tau;
        let pairs = self.actor_targets.iter_mut().zip(&self.actors);
        pairs.for_each(|(t, s)| t.track(s, tau));
        let pairs = self.critic_targets.iter_mut().zip(&self.critics);
        pairs.for_each(|(t, s)| t.track(s, tau));
    }
    /// Interact with `env` for `steps` steps and learn. Returns the finished episodes' returns.
    pub fn learn<E: MultiAgentEnv>(
        &mut self,
        env: &mut E,
        steps: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let after = |me: &mut Self, t: Joint, rng: &mut Rng| {
            me.memory.push(t);
            me.steps += 1;
            if me.steps >= me.cfg.warmup.max(1) {
                me.update(rng);
            }
        };
        interact(self, env, steps, Self::act, after, rng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_mixing_network_solves_the_two_step_game() {
        let jobs: Vec<(Mixer, u64)> = [Mixer::Independent, Mixer::Vdn, Mixer::Qmix]
            .into_iter()
            .flat_map(|m| (0..3).map(move |s| (m, s)))
            .collect();
        let scores = dsml_core::parallel::pool_map(jobs, |(mixer, seed)| {
            let mut env = TwoStepGame::default();
            // random play throughout, as in the paper, so that every outcome is seen
            let cfg = QTeamConfig {
                eps_end: 1.0,
                ..Default::default()
            };
            let mut team = QTeam::new(&env, mixer, cfg, seed);
            team.learn(&mut env, 6000, &mut Rng::new(seed));
            let act = |i: usize, o: &[f32]| vec![team.act_greedy(i, o) as f32];
            (mixer, rollout_together(&mut env, act, &mut Rng::new(0)))
        });
        // separate values settle for the safe 7
        let fine = |s: &(Mixer, f32)| s.1 == if s.0 == Mixer::Qmix { 8.0 } else { 7.0 };
        assert!(scores.iter().all(fine), "{scores:?}");
    }

    #[test]
    fn teams_cover_both_posts() {
        let score = |continuous: bool, act: &dyn Fn(usize, &[f32]) -> Vec<f32>| {
            let (mut env, mut rng) = (Cover::new(continuous), Rng::new(9));
            let mut run = |_| rollout_together(&mut env, act, &mut rng);
            (0..40).map(&mut run).sum::<f32>() / 40.0
        };
        let mut rng = Rng::new(1);
        let random = {
            let rng = std::cell::RefCell::new(&mut rng);
            score(false, &|_, _| vec![rng.borrow_mut().gen_range(3) as f32])
        };
        let jobs: Vec<(usize, u64)> = (0..3).flat_map(|a| [(a, 0), (a, 1)]).collect();
        let scores = dsml_core::parallel::pool_map(jobs, move |(algorithm, seed)| {
            let mut rng = Rng::new(seed);
            let mut env = Cover::new(algorithm == 1);
            match algorithm {
                0 => {
                    let mut a = Mappo::new(&env, 32, 3e-3, seed);
                    a.learn(&mut env, 30_000, &mut rng);
                    (
                        "mappo",
                        score(false, &|i, o| vec![a.act_greedy(i, o) as f32]),
                    )
                }
                1 => {
                    let mut a = Maddpg::new(&env, MaddpgConfig::default(), seed);
                    a.learn(&mut env, 5000, &mut rng);
                    ("maddpg", score(true, &|i, o| a.act_deterministic(i, o)))
                }
                _ => {
                    let cfg = QTeamConfig {
                        gamma: 0.95,
                        ..Default::default()
                    };
                    let mut a = QTeam::new(&env, Mixer::Vdn, cfg, seed);
                    a.learn(&mut env, 8000, &mut rng);
                    ("vdn", score(false, &|i, o| vec![a.act_greedy(i, o) as f32]))
                }
            }
        });
        let fine = |s: &(&str, f32)| s.1 > 0.4 * random;
        assert!(scores.iter().all(fine), "random {random}, {scores:?}");
    }
}
