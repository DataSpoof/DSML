//! A worker-pool task scheduler with retries and exponential back-off.

use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

#[derive(Clone, Debug, PartialEq)]
pub enum TaskOutcome<T> {
    Done { value: T, attempts: usize },
    Failed { error: String, attempts: usize },
}

#[derive(Clone, Debug)]
pub struct RetryPolicy {
    pub max_attempts: usize,
    pub base_backoff: Duration,
    pub max_backoff: Duration,
}
impl Default for RetryPolicy {
    fn default() -> Self {
        RetryPolicy {
            max_attempts: 3,
            base_backoff: Duration::from_millis(10),
            max_backoff: Duration::from_secs(5),
        }
    }
}

type Task<T> = Box<dyn Fn(usize) -> Result<T, String> + Send + Sync>;

/// Run tasks on `workers` threads; each task receives its attempt number (1-based).
/// Results are returned in submission order.
pub fn run_tasks<T: Send + 'static>(
    tasks: Vec<Task<T>>,
    workers: usize,
    policy: RetryPolicy,
) -> Vec<TaskOutcome<T>> {
    let n = tasks.len();
    let tasks: Arc<Vec<Task<T>>> = Arc::new(tasks);
    let next = Arc::new(Mutex::new(0usize));
    let (tx, rx) = channel();
    let handles: Vec<_> = (0..workers.max(1).min(n.max(1)))
        .map(|_| {
            let (tasks, next, tx, policy) = (
                Arc::clone(&tasks),
                Arc::clone(&next),
                tx.clone(),
                policy.clone(),
            );
            thread::spawn(move || loop {
                let i = {
                    let mut g = next.lock().expect("queue lock");
                    if *g >= tasks.len() {
                        return;
                    }
                    *g += 1;
                    *g - 1
                };
                let mut attempt = 1;
                let outcome = loop {
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        tasks[i](attempt)
                    })) {
                        Ok(Ok(v)) => {
                            break TaskOutcome::Done {
                                value: v,
                                attempts: attempt,
                            }
                        }
                        Ok(Err(e)) if attempt >= policy.max_attempts => {
                            break TaskOutcome::Failed {
                                error: e,
                                attempts: attempt,
                            }
                        }
                        Err(_) if attempt >= policy.max_attempts => {
                            break TaskOutcome::Failed {
                                error: "task panicked".into(),
                                attempts: attempt,
                            }
                        }
                        _ => {
                            let back = policy
                                .base_backoff
                                .saturating_mul(1 << (attempt - 1).min(16))
                                .min(policy.max_backoff);
                            thread::sleep(back);
                            attempt += 1;
                        }
                    }
                };
                if tx.send((i, outcome)).is_err() {
                    return;
                }
            })
        })
        .collect();
    drop(tx);
    let mut out: Vec<Option<TaskOutcome<T>>> = (0..n).map(|_| None).collect();
    for (i, o) in rx {
        out[i] = Some(o);
    }
    for h in handles {
        let _ = h.join();
    }
    out.into_iter()
        .map(|o| {
            o.unwrap_or(TaskOutcome::Failed {
                error: "worker lost".into(),
                attempts: 0,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retries_and_ordering() {
        let tasks: Vec<Task<usize>> = vec![
            Box::new(|_| Ok(1)),
            Box::new(|a| if a < 3 { Err("flaky".into()) } else { Ok(2) }),
            Box::new(|_| Err("always".into())),
            Box::new(|_| panic!("boom")),
        ];
        let p = RetryPolicy {
            max_attempts: 3,
            base_backoff: Duration::from_millis(1),
            max_backoff: Duration::from_millis(5),
        };
        let r = run_tasks(tasks, 2, p);
        assert_eq!(
            r[0],
            TaskOutcome::Done {
                value: 1,
                attempts: 1
            }
        );
        assert_eq!(
            r[1],
            TaskOutcome::Done {
                value: 2,
                attempts: 3
            }
        );
        assert_eq!(
            r[2],
            TaskOutcome::Failed {
                error: "always".into(),
                attempts: 3
            }
        );
        assert!(matches!(r[3], TaskOutcome::Failed { attempts: 3, .. }));
    }
}
