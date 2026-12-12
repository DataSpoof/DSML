//! Data and key sharding.

use std::collections::BTreeMap;

/// Split `0..n` into `k` contiguous, near-equal ranges.
pub fn shard_ranges(n: usize, k: usize) -> Vec<(usize, usize)> {
    let k = k.max(1);
    (0..k)
        .map(|i| {
            let s = i * (n / k) + i.min(n % k);
            (s, s + n / k + usize::from(i < n % k))
        })
        .collect()
}

fn hash64(s: &str) -> u64 {
    // FNV-1a followed by a SplitMix64 finaliser for good avalanche
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d049bb133111eb);
    h ^ (h >> 31)
}

/// Consistent-hash ring with virtual nodes (Karger et al. 1997).
#[derive(Clone, Debug, Default)]
pub struct HashRing {
    ring: BTreeMap<u64, String>,
    pub replicas: usize,
}
impl HashRing {
    pub fn new(replicas: usize) -> Self {
        HashRing {
            ring: BTreeMap::new(),
            replicas: replicas.max(1),
        }
    }
    pub fn add_node(&mut self, node: &str) {
        for r in 0..self.replicas {
            self.ring
                .insert(hash64(&format!("{node}#{r}")), node.to_string());
        }
    }
    pub fn remove_node(&mut self, node: &str) {
        self.ring.retain(|_, v| v != node);
    }
    /// Node responsible for `key` (first virtual node clockwise).
    pub fn node_for(&self, key: &str) -> Option<&str> {
        let h = hash64(key);
        self.ring
            .range(h..)
            .next()
            .or_else(|| self.ring.iter().next())
            .map(|(_, v)| v.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ranges_and_ring() {
        assert_eq!(shard_ranges(10, 3), vec![(0, 4), (4, 7), (7, 10)]);
        let mut r = HashRing::new(100);
        for n in ["a", "b", "c", "d"] {
            r.add_node(n);
        }
        let keys: Vec<String> = (0..4000).map(|i| format!("key{i}")).collect();
        let before: Vec<String> = keys
            .iter()
            .map(|k| r.node_for(k).unwrap().to_string())
            .collect();
        for n in ["a", "b", "c", "d"] {
            let c = before.iter().filter(|x| *x == n).count();
            assert!(c > 600 && c < 1400, "{n}: {c}");
        }
        r.remove_node("d");
        let moved = keys
            .iter()
            .zip(&before)
            .filter(|(k, b)| r.node_for(k).unwrap() != b.as_str())
            .count();
        let had_d = before.iter().filter(|x| *x == "d").count();
        assert_eq!(moved, had_d, "only keys of the removed node move");
    }
}
