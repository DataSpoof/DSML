//! # dsml-automl
//!
//! Automated machine learning for DSML:
//!
//! * [`space`] — typed search spaces (float / log-float / int / categorical)
//! * [`gp`] — Gaussian-process regression (Matérn 5/2 + RBF kernels, marginal-likelihood length-scale search)
//! * [`bayes`] — Bayesian optimisation with Expected Improvement / UCB / PI, ask–tell API
//! * [`hyperband`] — Hyperband / successive halving over a resource (samples or iterations)
//! * [`tpe`] — Tree-structured Parzen Estimator (ask–tell) and BOHB-style TPE + successive halving
//! * [`automl`] — end-to-end `AutoML`: data checks, model families, per-family Bayesian
//!   tuning under a time budget, leaderboard, refit and top-k ensemble
//!
//! Everything is deterministic for a given seed.

pub mod automl;
pub mod bayes;
pub mod gp;
pub mod hyperband;
pub mod space;
pub mod tpe;

pub use automl::{AutoML, AutoMLReport, LeaderboardRow, Task};
pub use bayes::{Acquisition, BayesianOptimizer};
pub use space::{Dim, SearchSpace};
pub use tpe::{tpe_halving, TpeOptimizer};
