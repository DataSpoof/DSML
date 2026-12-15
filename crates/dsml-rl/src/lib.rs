//! # dsml-rl
//!
//! * [`mod@env`] — `Env` trait; `GridWorld` (tabular MDP), `CartPole` (classic control), `Bandit`
//! * [`bandit`] — ε-greedy, UCB1, Thompson sampling (Bernoulli)
//! * [`dp`] — value iteration and policy iteration for known MDPs
//! * [`tabular`] — Q-learning, SARSA (ε-greedy, decaying exploration)
//! * [`policy_gradient`] — REINFORCE with a learned value baseline (neural policy)
//! * [`dqn`] — Deep Q-Network with experience replay and a target network
//! * [`actor_critic`] — A2C and PPO (clipped surrogate, GAE) for discrete actions
//! * [`continuous`] — continuous-control envs (Pendulum, PointMass) and Soft Actor-Critic
//! * [`gym_server`] — Gym-compatible HTTP/JSON environment server (gym-http-api routes)
//! * [`model_based`] — Dyna-Q, learned dynamics models and cross-entropy-method MPC

pub mod actor_critic;
pub mod bandit;
pub mod continuous;
pub mod dp;
pub mod dqn;
pub mod env;
pub mod gym_server;
pub mod model_based;
pub mod policy_gradient;
pub mod tabular;

pub use env::{Env, Step};
