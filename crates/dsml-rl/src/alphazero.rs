//! AlphaZero (Silver et al. 2018) for two-player board games and MuZero (Schrittwieser et al.
//! 2020) for discrete environments whose rules are not given, both sized for small problems.

use crate::env::Env;
use crate::mcts::Game;
use crate::nets::{argmax, constant, sample, softmax, with_gradient, Net};
use dsml_core::Rng;
use dsml_tensor::{Tape, Var};
use std::sync::Arc;

/// Mix Dirichlet noise into the root's priors, so that self-play tries every move.
fn add_noise(priors: &mut [f32], alpha: f64, share: f32, rng: &mut Rng) {
    let g: Vec<f64> = priors.iter().map(|_| rng.gamma(alpha)).collect();
    let total: f64 = g.iter().sum::<f64>().max(1e-12);
    for (p, g) in priors.iter_mut().zip(g) {
        *p = (1.0 - share) * *p + share * (g / total) as f32;
    }
}

/// The exploration term of a child in the PUCT rule.
fn puct(prior: f32, parent: f32, visits: f32) -> f32 {
    1.5 * prior * parent.sqrt() / (1.0 + visits)
}

struct Move {
    action: usize,
    prior: f32,
    visits: f32,
    /// Sum of results for the player who chooses this move.
    value: f32,
    /// Index of the position after it, or `usize::MAX` before the first visit.
    child: usize,
}

/// AlphaZero: a network proposes moves and judges positions, tree search improves on it, and the
/// network learns from the games that the search plays against itself.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct AlphaZero {
    /// Move scores, then the value of the position before `tanh`.
    pub net: Net,
    pub simulations: usize,
    pub games: usize,
    pub batch: usize,
    /// Gradient steps after every round of self-play.
    pub updates: usize,
    /// Positions kept for training.
    pub capacity: usize,
    positions: Vec<(Vec<f32>, Vec<f32>, f32)>,
}

impl AlphaZero {
    pub fn new(obs_dim: usize, n_actions: usize, hidden: usize, lr: f32, seed: u64) -> Self {
        let sizes = [obs_dim, hidden, hidden, n_actions + 1];
        AlphaZero {
            net: Net::new(&sizes, lr, &mut Rng::new(seed)).scale_output(0.1),
            simulations: 50,
            games: 50,
            batch: 64,
            updates: 100,
            capacity: 5000,
            positions: vec![],
        }
    }
    /// The legal moves with their probabilities, and the expected result for the player to move.
    fn judge<G: Game>(net: &Net, game: &G) -> (Vec<Move>, f32) {
        let out = net.predict(&game.observe());
        let legal = game.legal();
        let scores: Vec<f32> = legal.iter().map(|&a| out[a]).collect();
        let moves = legal.into_iter().zip(softmax(&scores));
        let moves = moves.map(|(action, prior)| Move {
            action,
            prior,
            visits: 0.0,
            value: 0.0,
            child: usize::MAX,
        });
        (moves.collect(), out[out.len() - 1].tanh())
    }
    /// The share of visits that every move gets in a search of `simulations` steps.
    pub fn search<G: Game>(
        net: &Net,
        game: &G,
        simulations: usize,
        noise: bool,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let mut root = Self::judge(net, game).0;
        if noise {
            let mut p: Vec<f32> = root.iter().map(|m| m.prior).collect();
            add_noise(&mut p, 1.0, 0.25, rng);
            root.iter_mut().zip(p).for_each(|(m, p)| m.prior = p);
        }
        let mut nodes = vec![root];
        for _ in 0..simulations {
            let mut g = game.clone();
            let (mut at, mut path) = (0, vec![]);
            // the result for the player to move at the end of the path
            let mut result = loop {
                if let Some(r) = g.result() {
                    break r;
                }
                let total: f32 = nodes[at].iter().map(|m| m.visits).sum::<f32>() + 1.0;
                let score = |m: &Move| m.value / m.visits.max(1.0) + puct(m.prior, total, m.visits);
                let best = argmax(&nodes[at].iter().map(score).collect::<Vec<_>>());
                g.play(nodes[at][best].action);
                path.push((at, best));
                if nodes[at][best].child == usize::MAX {
                    nodes[at][best].child = nodes.len();
                    if let Some(r) = g.result() {
                        nodes.push(vec![]);
                        break r;
                    }
                    let (moves, v) = Self::judge(net, &g);
                    nodes.push(moves);
                    break v;
                }
                at = nodes[at][best].child;
            };
            for &(node, i) in path.iter().rev() {
                result = -result;
                nodes[node][i].visits += 1.0;
                nodes[node][i].value += result;
            }
        }
        let mut out = vec![0.0; game.n_actions()];
        let total: f32 = nodes[0].iter().map(|m| m.visits).sum::<f32>().max(1.0);
        for m in &nodes[0] {
            out[m.action] = m.visits / total;
        }
        out
    }
    /// The best move after a search.
    pub fn act<G: Game>(&self, game: &G, rng: &mut Rng) -> usize {
        argmax(&Self::search(&self.net, game, self.simulations, false, rng))
    }
    /// The best legal move of the network alone, without search.
    pub fn act_without_search<G: Game>(&self, game: &G) -> usize {
        let moves = Self::judge(&self.net, game).0;
        let p: Vec<f32> = moves.iter().map(|m| m.prior).collect();
        moves[argmax(&p)].action
    }
    /// Alternate self-play and training. Returns the training loss of every round.
    pub fn learn<G: Game + Send + 'static>(
        &mut self,
        start: &G,
        rounds: usize,
        rng: &mut Rng,
    ) -> Vec<f32> {
        let mut losses = vec![];
        for _ in 0..rounds {
            let net = Arc::new(self.net.clone());
            let simulations = self.simulations;
            let jobs: Vec<(G, Rng)> = (0..self.games)
                .map(|i| (start.clone(), Rng::new(rng.next_u64()).fork(i as u64)))
                .collect();
            let played = dsml_core::parallel::pool_map(jobs, move |(mut game, mut rng)| {
                let mut moves = vec![];
                let last = loop {
                    if let Some(r) = game.result() {
                        break r;
                    }
                    let pi = Self::search(&net, &game, simulations, true, &mut rng);
                    let a = sample(&pi, &mut rng);
                    moves.push((game.observe(), pi));
                    game.play(a);
                };
                // the result from the view of the player to move at each position
                let n = moves.len();
                let signed = moves.into_iter().enumerate().map(|(i, (o, pi))| {
                    let same = (n - i) % 2 == 0;
                    (o, pi, if same { last } else { -last })
                });
                signed.collect::<Vec<_>>()
            });
            self.positions.extend(played.into_iter().flatten());
            let extra = self.positions.len().saturating_sub(self.capacity);
            self.positions.drain(..extra);
            let mut total = 0.0;
            for _ in 0..self.updates {
                total += self.update(rng);
            }
            losses.push(total / self.updates.max(1) as f32);
        }
        losses
    }
    fn update(&mut self, rng: &mut Rng) -> f32 {
        let (n, k) = (self.batch, self.net.n_outputs() - 1);
        let (mut x, mut pi, mut z) = (vec![], vec![], vec![]);
        for _ in 0..n {
            let (o, p, r) = &self.positions[rng.gen_range(self.positions.len())];
            x.extend_from_slice(o);
            pi.extend_from_slice(p);
            z.push(*r);
        }
        self.net.train(|tape, p, net| {
            let out = net.forward(p, constant(tape, &[n, net.n_inputs()], x));
            let logp = out.narrow(1, 0, k).log_softmax();
            let v = out.narrow(1, k, 1).tanh();
            let d = v.sub(constant(tape, &[n, 1], z));
            let policy = logp.mul(constant(tape, &[n, k], pi)).sum();
            d.mul(d).sum().sub(policy).mul_scalar(1.0 / n as f32)
        })
    }
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct MuZeroConfig {
    pub hidden: usize,
    /// Size of the learned state.
    pub state: usize,
    pub lr: f32,
    pub gamma: f32,
    pub simulations: usize,
    /// Steps that the model is unrolled in training.
    pub unroll: usize,
    /// Episodes of random play at the start.
    pub warmup: usize,
    /// Share of random actions in later episodes.
    pub epsilon: f64,
    /// Rewards summed before the value target uses a search value.
    pub n_step: usize,
    pub batch: usize,
    pub updates: usize,
    /// Stored positions searched again with the current network before every update, which
    /// keeps the targets fresh ("Reanalyze").
    pub reanalyze: usize,
    /// Episodes kept for training.
    pub capacity: usize,
}

impl Default for MuZeroConfig {
    fn default() -> Self {
        MuZeroConfig {
            hidden: 64,
            state: 16,
            lr: 2e-3,
            gamma: 0.97,
            simulations: 25,
            unroll: 4,
            warmup: 20,
            epsilon: 0.1,
            n_step: 5,
            batch: 32,
            updates: 20,
            reanalyze: 8,
            capacity: 200,
        }
    }
}

#[derive(Clone, Debug, Default, dsml_derive::State)]
struct Played {
    obs: Vec<Vec<f32>>,
    actions: Vec<usize>,
    rewards: Vec<f32>,
    /// Visit shares and value of every search.
    visits: Vec<Vec<f32>>,
    values: Vec<f32>,
    terminal: bool,
}

/// MuZero: plans with a model of its own learned state, which only has to predict rewards,
/// values and good actions, and never the observations.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct MuZero {
    pub cfg: MuZeroConfig,
    /// Observation → state.
    encoder: Net,
    /// State and action → next state, reward, and whether the episode goes on. Without the
    /// last one, the search would collect the reward of the final step again and again.
    dynamics: Net,
    /// State → action scores and value.
    predictor: Net,
    episodes: Vec<Played>,
    n_actions: usize,
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

struct State {
    hidden: Vec<f32>,
    reward: f32,
    /// Factor on the value of this state, seen from the one before it.
    discount: f32,
    prior: f32,
    visits: f32,
    value: f32,
    /// Index of the first child; children follow in the order of their actions.
    children: usize,
}

impl MuZero {
    pub fn new(obs_dim: usize, n_actions: usize, cfg: MuZeroConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let (h, s, lr) = (cfg.hidden, cfg.state, cfg.lr);
        MuZero {
            encoder: Net::new(&[obs_dim, h, s], lr, &mut rng),
            dynamics: Net::new(&[s + n_actions, h, s + 2], lr, &mut rng),
            predictor: Net::new(&[s, h, n_actions + 1], lr, &mut rng).scale_output(0.1),
            episodes: vec![],
            n_actions,
            cfg,
        }
    }
    /// Plan from an observation: visit shares of the actions and the value of the state.
    pub fn search(&self, obs: &[f32], noise: bool, rng: &mut Rng) -> (Vec<f32>, f32) {
        let (k, gamma) = (self.n_actions, self.cfg.gamma);
        let node = |hidden: Vec<f32>, reward: f32, prior: f32| State {
            hidden,
            reward,
            discount: gamma,
            prior,
            visits: 0.0,
            value: 0.0,
            children: usize::MAX,
        };
        let squash = |v: &[f32]| -> Vec<f32> { v.iter().map(|x| x.tanh()).collect() };
        let mut tree = vec![node(squash(&self.encoder.predict(obs)), 0.0, 1.0)];
        // the smallest and largest action value seen, which bring the scores to [0, 1]
        let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
        for sim in 0..=self.cfg.simulations {
            let mut path = vec![0];
            let mut at = 0;
            while tree[at].children != usize::MAX {
                let first = tree[at].children;
                let parent = tree[at].visits;
                // untried actions count as good as their state, or an early lead would lock in
                let usual = tree[at].value / parent;
                let score: Vec<f32> = tree[first..first + k]
                    .iter()
                    .map(|c| {
                        let q = if c.visits > 0.0 {
                            c.reward + c.discount * c.value / c.visits
                        } else {
                            usual
                        };
                        let q = if high > low {
                            ((q - low) / (high - low)).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        q + puct(c.prior, parent, c.visits)
                    })
                    .collect();
                let a = argmax(&score);
                if tree[first + a].hidden.is_empty() {
                    let mut x = tree[at].hidden.clone();
                    x.extend((0..k).map(|i| f32::from(u8::from(i == a))));
                    let out = self.dynamics.predict(&x);
                    tree[first + a].hidden = squash(&out[..self.cfg.state]);
                    tree[first + a].reward = out[self.cfg.state];
                    tree[first + a].discount = gamma * sigmoid(out[self.cfg.state + 1]);
                }
                at = first + a;
                path.push(at);
            }
            let out = self.predictor.predict(&tree[at].hidden);
            let mut priors = softmax(&out[..k]);
            if sim == 0 && noise {
                add_noise(&mut priors, 0.5, 0.25, rng);
            }
            tree[at].children = tree.len();
            tree.extend(priors.into_iter().map(|p| node(vec![], 0.0, p)));
            let mut g = out[k];
            for &i in path.iter().rev() {
                let s = &mut tree[i];
                s.visits += 1.0;
                s.value += g;
                g = s.reward + s.discount * g;
                if i > 0 {
                    let q = s.reward + s.discount * s.value / s.visits;
                    low = low.min(q);
                    high = high.max(q);
                }
            }
        }
        let first = tree[0].children;
        let visits: Vec<f32> = tree[first..first + k].iter().map(|c| c.visits).collect();
        let total = visits.iter().sum::<f32>().max(1.0);
        (
            visits.iter().map(|v| v / total).collect(),
            tree[0].value / tree[0].visits,
        )
    }
    pub fn act_greedy(&self, obs: &[f32]) -> usize {
        argmax(&self.search(obs, false, &mut Rng::new(0)).0)
    }
    /// The value target of step `t`: rewards of the next steps plus a later search value.
    fn goal(&self, e: &Played, t: usize) -> f32 {
        let len = e.rewards.len();
        let end = (t + self.cfg.n_step.max(1)).min(len);
        let mut g = if end < len {
            e.values[end]
        } else if e.terminal {
            0.0
        } else {
            // cut by a time limit: the last known value stands in for the future
            e.values[len - 1]
        };
        for r in e.rewards[t..end].iter().rev() {
            g = r + self.cfg.gamma * g;
        }
        g
    }
    fn update(&mut self, rng: &mut Rng) -> f32 {
        let (n, k, s) = (self.cfg.batch, self.n_actions, self.cfg.state);
        let picks: Vec<(usize, usize)> = (0..n)
            .map(|_| {
                let e = rng.gen_range(self.episodes.len());
                (e, rng.gen_range(self.episodes[e].actions.len()))
            })
            .collect();
        for &(e, t) in picks.iter().take(self.cfg.reanalyze) {
            let (pi, v) = self.search(&self.episodes[e].obs[t], true, rng);
            self.episodes[e].visits[t] = pi;
            self.episodes[e].values[t] = v;
        }
        let tape = Tape::new();
        let (pe, pd, pp) = (
            self.encoder.ps.bind(&tape),
            self.dynamics.ps.bind(&tape),
            self.predictor.ps.bind(&tape),
        );
        let obs: Vec<f32> = picks
            .iter()
            .flat_map(|&(e, t)| self.episodes[e].obs[t].iter().copied())
            .collect();
        let x = constant(&tape, &[n, obs.len() / n], obs);
        let mut state = self.encoder.forward(&pe, x).tanh();
        let mut loss: Option<Var> = None;
        let mut value = 0.0;
        for step in 0..=self.cfg.unroll {
            // gradients of the step's loss, with later steps weighing less
            let scale = if step == 0 {
                1.0
            } else {
                1.0 / self.cfg.unroll as f32
            } / n as f32;
            let out = self.predictor.forward(&pp, state);
            let now = out.value().data;
            let mut g = vec![0.0; now.len()];
            for (i, &(e, t)) in picks.iter().enumerate() {
                let (e, t) = (&self.episodes[e], t + step);
                let row = &now[i * (k + 1)..(i + 1) * (k + 1)];
                let known = t < e.actions.len();
                if known {
                    let p = softmax(&row[..k]);
                    for a in 0..k {
                        g[i * (k + 1) + a] = scale * (p[a] - e.visits[t][a]);
                        value -= scale * e.visits[t][a] * p[a].max(1e-12).ln();
                    }
                }
                // nothing follows a real end; after a time limit the value is unknown
                if known || e.terminal {
                    let goal = if known { self.goal(e, t) } else { 0.0 };
                    let d = row[k] - goal;
                    g[i * (k + 1) + k] = scale * d;
                    value += scale * 0.5 * d * d;
                }
            }
            let mut part = with_gradient(out, g);
            if step < self.cfg.unroll {
                let actions: Vec<usize> = picks
                    .iter()
                    .map(|&(e, t)| {
                        let known = self.episodes[e].actions.get(t + step);
                        known.copied().unwrap_or_else(|| rng.gen_range(k))
                    })
                    .collect();
                let a = constant(&tape, &[n, k], crate::nets::one_hot(&actions, k));
                let out = self.dynamics.forward(&pd, Var::cat(&[state, a], 1));
                // reward and continuation of every row
                let step_out = out.narrow(1, s, 2);
                let now = step_out.value().data;
                let mut g = vec![0.0; 2 * n];
                let share = 1.0 / (n * self.cfg.unroll) as f32;
                for (i, &(e, t)) in picks.iter().enumerate() {
                    let e = &self.episodes[e];
                    if t + step < e.rewards.len() || e.terminal {
                        let r = e.rewards.get(t + step).copied().unwrap_or(0.0);
                        g[2 * i] = (now[2 * i] - r) * share;
                        let on = !e.terminal || t + step + 1 < e.rewards.len();
                        g[2 * i + 1] = (sigmoid(now[2 * i + 1]) - f32::from(u8::from(on))) * share;
                    }
                }
                part = part.add(with_gradient(step_out, g));
                // halve the gradient that flows back through every step of the model
                let next = out.narrow(1, 0, s).tanh();
                state = next.mul_scalar(0.5).add(next.detach().mul_scalar(0.5));
            }
            loss = Some(match loss {
                Some(l) => l.add(part),
                None => part,
            });
        }
        if let Some(l) = loss {
            let g = tape.backward(l);
            self.encoder.apply(&mut pe.grads(&g));
            self.dynamics.apply(&mut pd.grads(&g));
            self.predictor.apply(&mut pp.grads(&g));
        }
        value
    }
    /// Play `episodes` episodes, training after each. Returns the episodes' returns.
    pub fn learn<E: Env>(&mut self, env: &mut E, episodes: usize, rng: &mut Rng) -> Vec<f32> {
        let mut returns = vec![];
        for _ in 0..episodes {
            let random = self.episodes.len() < self.cfg.warmup;
            let mut e = Played::default();
            let mut obs = env.reset(rng);
            loop {
                let (pi, v) = self.search(&obs, true, rng);
                let a = if random || rng.bernoulli(self.cfg.epsilon) {
                    rng.gen_range(self.n_actions)
                } else {
                    sample(&pi, rng)
                };
                let st = env.step(a, rng);
                e.obs.push(std::mem::replace(&mut obs, st.obs));
                e.actions.push(a);
                e.rewards.push(st.reward);
                e.visits.push(pi);
                e.values.push(v);
                if st.done {
                    e.terminal = !env.truncated();
                    break;
                }
            }
            returns.push(e.rewards.iter().sum());
            self.episodes.push(e);
            let extra = self.episodes.len().saturating_sub(self.cfg.capacity.max(1));
            self.episodes.drain(..extra);
            for _ in 0..self.cfg.updates {
                self.update(rng);
            }
        }
        returns
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{rollout, GridWorld};
    use crate::mcts::{play_game, random_move, TicTacToe};

    #[test]
    fn alphazero_learns_tic_tac_toe() {
        let mut agent = AlphaZero::new(18, 9, 64, 3e-3, 0);
        agent.learn(&TicTacToe::new(), 15, &mut Rng::new(0));
        // (wins, losses) of 100 games against random play, moving first in half of them
        let against_random = |play: &dyn Fn(&TicTacToe) -> usize| {
            let mut rng = Rng::new(5);
            let mut tally = (0, 0);
            for i in 0..100 {
                let random = |g: &TicTacToe| random_move(g, &mut rng);
                let r = if i % 2 == 0 {
                    play_game(TicTacToe::new(), play, random)
                } else {
                    -play_game(TicTacToe::new(), random, play)
                };
                tally.0 += usize::from(r > 0.0);
                tally.1 += usize::from(r < 0.0);
            }
            tally
        };
        let alone = against_random(&|g| agent.act_without_search(g));
        let full = against_random(&|g| agent.act(g, &mut Rng::new(0)));
        // a random player wins about 44 and loses about 44 of these games
        assert!(alone.0 >= 75 && alone.1 <= 10, "network alone: {alone:?}");
        assert!(full.0 >= 80 && full.1 <= 5, "with search: {full:?}");
    }

    #[test]
    fn muzero_finds_a_shortest_path_without_the_rules() {
        let scores = dsml_core::parallel::pool_map(vec![0u64, 1, 2, 3], |seed| {
            let mut env = GridWorld::new(3, 3, vec![4]);
            let cfg = MuZeroConfig {
                hidden: 32,
                gamma: 0.9,
                ..Default::default()
            };
            let mut agent = MuZero::new(9, 4, cfg, seed);
            agent.learn(&mut env, 120, &mut Rng::new(seed));
            rollout(&mut env, |o| agent.act_greedy(o), &mut Rng::new(0))
        });
        let solved = scores.iter().filter(|s| (**s - 0.97).abs() < 1e-4);
        assert!(solved.count() >= 2, "{scores:?}");
    }
}
