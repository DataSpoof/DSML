//! Hashed bag-of-words + bigram features (FNV-1a), L2-normalised.

fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

pub fn tokenize(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(String::from)
        .collect()
}

/// `dim`-dimensional hashed features for one text (unigrams + bigrams, signed hashing).
pub fn hash_features(s: &str, dim: usize) -> Vec<f32> {
    let toks = tokenize(s);
    let mut v = vec![0.0f32; dim];
    let mut add = |t: &str| {
        let h = fnv1a(t);
        let sign = if h >> 63 == 1 { -1.0 } else { 1.0 };
        v[(h % dim as u64) as usize] += sign;
    };
    for t in &toks {
        add(t);
    }
    for w in toks.windows(2) {
        add(&format!("{} {}", w[0], w[1]));
    }
    let n = v.iter().map(|a| a * a).sum::<f32>().sqrt();
    if n > 0.0 {
        v.iter_mut().for_each(|a| *a /= n);
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hashing() {
        let a = hash_features("A red Car", 64);
        let b = hash_features("a red car", 64);
        assert_eq!(a, b);
        assert!((a.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-5);
        assert_eq!(hash_features("", 8), vec![0.0; 8]);
    }
}
