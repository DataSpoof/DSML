//! # dsml-rl
//!
//! Reinforcement learning in plain Rust. Agents, environments and random numbers are all seeded,
//! so runs repeat exactly (except [`distributed::A3c`], whose threads race by design).
//!
//! **Problems**
//! * [`mod@env`] — the `Env` trait, `GridWorld`, `CartPole`, `Bandit`
//! * [`envs`] — known models (`Mdp`): FrozenLake, CliffWalking; MountainCar, a contextual bandit, a
//!   memory task and a chain with a hidden reward
//! * [`continuous`] — `ContinuousEnv`, Pendulum, PointMass; Soft Actor-Critic
//! * [`mcts`] — the `Game` trait for two players, tic-tac-toe
//! * [`gym_server`] — Gym-compatible HTTP/JSON environment server
//!
//! **Bandits, planning and tables**
//! * [`bandit`] — ε-greedy, UCB1, KL-UCB, Thompson sampling, softmax, gradient, EXP3; LinUCB and
//!   linear Thompson sampling
//! * [`dp`], [`planning`] — value, policy and modified policy iteration, prioritized sweeping
//! * [`mcts`] — Monte Carlo tree search (UCT)
//! * [`tabular`], [`td`] — Q-learning, SARSA, expected and n-step SARSA, double Q-learning,
//!   Monte Carlo control, TD(λ), SARSA(λ), Watkins's Q(λ), LSPI
//!
//! **Deep value learning**
//! * [`dqn`] — the plain deep Q-network
//! * [`deep_q`] — double, dueling, prioritized, n-step, noisy, C51, QR-DQN, IQN and Rainbow, which
//!   can be combined
//! * [`recurrent`] — DRQN and recurrent PPO, for tasks that need memory
//!
//! **Policy gradients and actor-critic**
//! * [`policy_gradient`], [`actor_critic`] — REINFORCE, A2C, PPO
//! * [`policy`] — natural policy gradient, TRPO, PPO for continuous actions
//! * [`distributed`] — A3C, IMPALA (V-trace)
//! * [`off_policy`] — DDPG, TD3, TQC, REDQ, SAC for discrete actions
//! * [`evolution`] — evolution strategies, CMA-ES, augmented random search
//!
//! **Learned models**
//! * [`model_based`] — Dyna-Q, learned dynamics with cross-entropy planning
//! * [`world_model`], [`dreamer`] — PETS, MBPO, Dreamer
//! * [`alphazero`] — AlphaZero, MuZero
//!
//! **Data, exploration and teams**
//! * [`offline`] — BCQ, CQL, IQL, TD3+BC, AWAC
//! * [`decision_transformer`] — Decision Transformer
//! * [`imitation`] — behaviour cloning, DAgger, GAIL
//! * [`exploration`] — hindsight experience replay, random network distillation, curiosity (ICM)
//! * [`multi_agent`] — independent Q-learning, VDN, QMIX, MAPPO, MADDPG
//!
//! Dreamer, AlphaZero and MuZero are compact versions for small problems with vector
//! observations.

pub mod actor_critic;
pub mod alphazero;
pub mod bandit;
pub mod continuous;
pub mod decision_transformer;
pub mod deep_q;
pub mod distributed;
pub mod dp;
pub mod dqn;
pub mod dreamer;
pub mod env;
pub mod envs;
pub mod evolution;
pub mod exploration;
pub mod gym_server;
pub mod imitation;
pub mod mcts;
pub mod model_based;
pub mod multi_agent;
pub mod nets;
pub mod off_policy;
pub mod offline;
pub mod planning;
pub mod policy;
pub mod policy_gradient;
pub mod recurrent;
pub mod tabular;
pub mod td;
pub mod world_model;

pub use env::{Env, Step};
