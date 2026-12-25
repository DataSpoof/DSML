//! # dsml-distributed
//!
//! Distributed-ML algorithms. Most run in-process over channels between threads; [`net`]
//! runs the ring collectives across processes and machines over authenticated TCP.
//! MPI, NCCL and gRPC transports are not included.
//!
//! * [`allreduce`] — ring all-reduce (reduce-scatter + all-gather) across worker threads
//! * [`net`] — TCP ring all-reduce / broadcast / barrier with mutual authentication, X25519
//!   forward secrecy and ChaCha20-Poly1305 frames (integrity, confidentiality, replay protection)
//! * [`elastic`] — elastic, fault-tolerant data-parallel training: workers join and leave at
//!   any time, failed shards are reassigned, and the coordinator checkpoints and resumes
//! * [`data_parallel`] — synchronous data-parallel SGD using all-reduce on gradients
//! * [`param_server`] — asynchronous parameter server with bounded staleness
//! * [`federated`] — FedAvg with per-client clipping, Gaussian DP noise, secure and robust aggregation
//! * [`secagg`] — secure aggregation: signed X25519 keys, uniform integer masks, dropout recovery
//! * [`robust`] — median, trimmed mean and Krum against malicious clients
//! * [`sharding`] — consistent-hash ring with virtual nodes; range sharding of datasets
//! * [`scheduler`] — task scheduler with retries, exponential back-off and a worker pool

pub mod allreduce;
pub mod data_parallel;
pub mod elastic;
pub mod federated;
pub mod net;
pub mod param_server;
pub mod robust;
pub mod scheduler;
pub mod secagg;
pub mod sharding;
