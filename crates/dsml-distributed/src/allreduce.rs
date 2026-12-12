//! Ring all-reduce (Patarasuk & Yuan 2009) over threads.
//!
//! Each of `p` workers holds a vector; after `2(p−1)` steps every worker holds the elementwise sum,
//! each worker sending only ~2·n·(p−1)/p values in total.

use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread;

/// Handle a worker uses to participate in ring collectives.
pub struct RingMember {
    pub rank: usize,
    pub world: usize,
    to_next: Sender<Vec<f64>>,
    from_prev: Receiver<Vec<f64>>,
}

/// Build `world` connected ring members.
pub fn ring(world: usize) -> Vec<RingMember> {
    let world = world.max(1);
    let (txs, rxs): (Vec<_>, Vec<_>) = (0..world).map(|_| channel::<Vec<f64>>()).unzip();
    let mut rxs: Vec<Option<Receiver<Vec<f64>>>> = rxs.into_iter().map(Some).collect();
    (0..world)
        .map(|r| RingMember {
            rank: r,
            world,
            to_next: txs[(r + 1) % world].clone(),
            from_prev: rxs[r].take().expect("each receiver taken once"),
        })
        .collect()
}

fn chunk_bounds(n: usize, p: usize, i: usize) -> (usize, usize) {
    let base = n / p;
    let rem = n % p;
    let start = i * base + i.min(rem);
    (start, start + base + usize::from(i < rem))
}

impl RingMember {
    /// In-place sum all-reduce. All members must call with equal-length vectors.
    pub fn all_reduce_sum(&self, data: &mut [f64]) {
        let (p, r, n) = (self.world, self.rank, data.len());
        if p == 1 {
            return;
        }
        // reduce-scatter
        for step in 0..p - 1 {
            let send_idx = (r + p - step) % p;
            let recv_idx = (r + p - step - 1) % p;
            let (s, e) = chunk_bounds(n, p, send_idx);
            self.to_next
                .send(data[s..e].to_vec())
                .expect("ring peer alive");
            let incoming = self.from_prev.recv().expect("ring peer alive");
            let (s, e) = chunk_bounds(n, p, recv_idx);
            for (d, v) in data[s..e].iter_mut().zip(incoming) {
                *d += v;
            }
        }
        // all-gather
        for step in 0..p - 1 {
            let send_idx = (r + 1 + p - step) % p;
            let recv_idx = (r + p - step) % p;
            let (s, e) = chunk_bounds(n, p, send_idx);
            self.to_next
                .send(data[s..e].to_vec())
                .expect("ring peer alive");
            let incoming = self.from_prev.recv().expect("ring peer alive");
            let (s, e) = chunk_bounds(n, p, recv_idx);
            data[s..e].copy_from_slice(&incoming);
        }
    }
    pub fn all_reduce_mean(&self, data: &mut [f64]) {
        self.all_reduce_sum(data);
        let p = self.world as f64;
        data.iter_mut().for_each(|v| *v /= p);
    }
}

/// Convenience: all-reduce a set of vectors using one thread per vector; returns each worker's result.
pub fn all_reduce(vectors: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
    let members = ring(vectors.len());
    let handles: Vec<_> = members
        .into_iter()
        .zip(vectors)
        .map(|(m, mut v)| {
            thread::spawn(move || {
                m.all_reduce_sum(&mut v);
                v
            })
        })
        .collect();
    handles
        .into_iter()
        .map(|h| h.join().expect("worker panicked"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ring_allreduce_sums() {
        for p in [1, 2, 3, 5] {
            let vecs: Vec<Vec<f64>> = (0..p)
                .map(|r| (0..11).map(|i| (r * 100 + i) as f64).collect())
                .collect();
            let expect: Vec<f64> = (0..11)
                .map(|i| (0..p).map(|r| (r * 100 + i) as f64).sum())
                .collect();
            for out in all_reduce(vecs) {
                assert_eq!(out, expect, "p={p}");
            }
        }
    }
}
