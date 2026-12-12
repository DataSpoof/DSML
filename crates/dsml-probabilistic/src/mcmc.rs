//! Markov-chain Monte Carlo samplers and convergence diagnostics.

use dsml_core::Rng;

/// Random-walk Metropolis–Hastings. `log_p` is the unnormalised log density.
/// Returns (samples after burn-in, acceptance rate).
pub fn metropolis_hastings<F: Fn(&[f64]) -> f64>(
    log_p: F,
    x0: &[f64],
    step: f64,
    n: usize,
    burn: usize,
    seed: u64,
) -> (Vec<Vec<f64>>, f64) {
    let mut rng = Rng::new(seed);
    let mut x = x0.to_vec();
    let mut lp = log_p(&x);
    let mut out = Vec::with_capacity(n);
    let mut acc = 0usize;
    for i in 0..n + burn {
        let prop: Vec<f64> = x.iter().map(|v| v + step * rng.normal()).collect();
        let lq = log_p(&prop);
        if lq.is_finite() && (lq - lp) >= rng.next_f64().max(1e-300).ln() {
            x = prop;
            lp = lq;
            if i >= burn {
                acc += 1;
            }
        }
        if i >= burn {
            out.push(x.clone());
        }
    }
    (out, acc as f64 / n.max(1) as f64)
}

/// Hamiltonian Monte Carlo with leapfrog integration and identity mass matrix.
#[allow(clippy::too_many_arguments)]
pub fn hmc<F: Fn(&[f64]) -> f64, G: Fn(&[f64]) -> Vec<f64>>(
    log_p: F,
    grad: G,
    x0: &[f64],
    eps: f64,
    leapfrog: usize,
    n: usize,
    burn: usize,
    seed: u64,
) -> (Vec<Vec<f64>>, f64) {
    let mut rng = Rng::new(seed);
    let mut x = x0.to_vec();
    let mut out = Vec::with_capacity(n);
    let mut acc = 0usize;
    for i in 0..n + burn {
        let p0: Vec<f64> = x.iter().map(|_| rng.normal()).collect();
        let (mut q, mut p) = (x.clone(), p0.clone());
        let g = grad(&q);
        p.iter_mut()
            .zip(&g)
            .for_each(|(pi, gi)| *pi += 0.5 * eps * gi);
        for l in 0..leapfrog {
            q.iter_mut().zip(&p).for_each(|(qi, pi)| *qi += eps * pi);
            let g = grad(&q);
            let f = if l + 1 == leapfrog { 0.5 } else { 1.0 };
            p.iter_mut()
                .zip(&g)
                .for_each(|(pi, gi)| *pi += f * eps * gi);
        }
        let h0 = -log_p(&x) + 0.5 * p0.iter().map(|v| v * v).sum::<f64>();
        let h1 = -log_p(&q) + 0.5 * p.iter().map(|v| v * v).sum::<f64>();
        if h1.is_finite() && (h0 - h1) >= rng.next_f64().max(1e-300).ln() {
            x = q;
            if i >= burn {
                acc += 1;
            }
        }
        if i >= burn {
            out.push(x.clone());
        }
    }
    (out, acc as f64 / n.max(1) as f64)
}

/// Effective sample size of a scalar chain (initial positive sequence of autocorrelations).
pub fn effective_sample_size(chain: &[f64]) -> f64 {
    let n = chain.len();
    let m = chain.iter().sum::<f64>() / n as f64;
    let c0: f64 = chain.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n as f64;
    if c0 == 0.0 {
        return n as f64;
    }
    let mut s = 0.0;
    for k in 1..n / 2 {
        let r = (0..n - k)
            .map(|t| (chain[t] - m) * (chain[t + k] - m))
            .sum::<f64>()
            / n as f64
            / c0;
        if r < 0.05 {
            break;
        }
        s += r;
    }
    n as f64 / (1.0 + 2.0 * s)
}

/// Split-R̂ (Gelman–Rubin) over several scalar chains; ≈1 indicates convergence.
pub fn r_hat(chains: &[Vec<f64>]) -> f64 {
    let mut split = vec![];
    for c in chains {
        let h = c.len() / 2;
        split.push(&c[..h]);
        split.push(&c[h..2 * h]);
    }
    let m = split.len() as f64;
    let n = split[0].len() as f64;
    let means: Vec<f64> = split.iter().map(|c| c.iter().sum::<f64>() / n).collect();
    let gm = means.iter().sum::<f64>() / m;
    let b = n / (m - 1.0) * means.iter().map(|v| (v - gm).powi(2)).sum::<f64>();
    let w = split
        .iter()
        .zip(&means)
        .map(|(c, mu)| c.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / (n - 1.0))
        .sum::<f64>()
        / m;
    (((n - 1.0) / n * w + b / n) / w).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn samplers_recover_gaussian() {
        let lp = |x: &[f64]| -0.5 * ((x[0] - 1.0).powi(2) + ((x[1] + 2.0) / 0.5).powi(2));
        let gr = |x: &[f64]| vec![-(x[0] - 1.0), -(x[1] + 2.0) / 0.25];
        let (s, acc) = metropolis_hastings(lp, &[0.0, 0.0], 0.8, 20000, 1000, 1);
        let m0 = s.iter().map(|v| v[0]).sum::<f64>() / s.len() as f64;
        assert!(
            (m0 - 1.0).abs() < 0.1 && acc > 0.2 && acc < 0.8,
            "{m0} {acc}"
        );
        let (h, acc) = hmc(lp, gr, &[0.0, 0.0], 0.2, 10, 3000, 300, 2);
        let m1 = h.iter().map(|v| v[1]).sum::<f64>() / h.len() as f64;
        let v1 = h.iter().map(|v| (v[1] - m1).powi(2)).sum::<f64>() / h.len() as f64;
        assert!(
            (m1 + 2.0).abs() < 0.05 && (v1 - 0.25).abs() < 0.05 && acc > 0.8,
            "{m1} {v1} {acc}"
        );
        let c1: Vec<f64> = h.iter().map(|v| v[0]).collect();
        assert!(effective_sample_size(&c1) > 500.0);
        let (h2, _) = hmc(lp, gr, &[3.0, 3.0], 0.2, 10, 3000, 300, 9);
        let rh = r_hat(&[c1, h2.iter().map(|v| v[0]).collect()]);
        assert!(rh < 1.05, "{rh}");
    }
}
