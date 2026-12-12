//! # dsml-probabilistic
//!
//! * [`mcmc`] — random-walk Metropolis–Hastings, Hamiltonian Monte Carlo, ESS and split R̂
//! * [`bayes`] — conjugate Bayesian linear regression, Beta–Binomial A/B testing
//! * [`gp`] — Gaussian-process regressor (RBF kernel, predictive variance, `Estimator`)
//! * [`hmm`] — discrete hidden Markov models: forward–backward, Viterbi, Baum–Welch
//! * [`kalman`] — linear Kalman filter and Rauch–Tung–Striebel smoother
//! * [`conformal`] — split-conformal prediction intervals and sets (distribution-free coverage)

pub mod bayes;
pub mod conformal;
pub mod gp;
pub mod hmm;
pub mod kalman;
pub mod mcmc;
