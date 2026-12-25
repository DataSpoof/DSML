//! Discrete hidden Markov models.

use dsml_core::{DsmlError, Result, Rng};

#[derive(Clone, Debug, dsml_derive::State)]
pub struct Hmm {
    /// Initial state distribution π.
    pub start: Vec<f64>,
    /// Transition matrix `A[i][j] = P(j | i)`.
    pub trans: Vec<Vec<f64>>,
    /// Emission matrix `B[i][k] = P(symbol k | state i)`.
    pub emit: Vec<Vec<f64>>,
}

fn normalize(v: &mut [f64]) -> f64 {
    let s: f64 = v.iter().sum();
    if s > 0.0 {
        v.iter_mut().for_each(|x| *x /= s);
    }
    s
}

impl Hmm {
    pub fn new(start: Vec<f64>, trans: Vec<Vec<f64>>, emit: Vec<Vec<f64>>) -> Result<Self> {
        let n = start.len();
        if n == 0
            || trans.len() != n
            || emit.len() != n
            || trans.iter().any(|r| r.len() != n)
            || emit
                .iter()
                .any(|r| r.is_empty() || r.len() != emit[0].len())
        {
            return Err(DsmlError::invalid("inconsistent HMM dimensions"));
        }
        Ok(Hmm { start, trans, emit })
    }
    /// Random initialisation with `n` states and `m` symbols.
    pub fn random(n: usize, m: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let mut row = |k: usize| {
            let mut v: Vec<f64> = (0..k).map(|_| 0.5 + rng.next_f64()).collect();
            normalize(&mut v);
            v
        };
        let start = row(n);
        let trans = (0..n).map(|_| row(n)).collect();
        let emit = (0..n).map(|_| row(m)).collect();
        Hmm { start, trans, emit }
    }
    fn n(&self) -> usize {
        self.start.len()
    }
    fn check(&self, obs: &[usize]) -> Result<()> {
        let m = self.emit[0].len();
        if obs.is_empty() || obs.iter().any(|&o| o >= m) {
            return Err(DsmlError::invalid(
                "observation symbols out of range or empty sequence",
            ));
        }
        Ok(())
    }
    /// Scaled forward pass: (alphas, scales). log-likelihood = Σ ln scales.
    fn forward(&self, obs: &[usize]) -> (Vec<Vec<f64>>, Vec<f64>) {
        let n = self.n();
        let mut alphas: Vec<Vec<f64>> = vec![];
        let mut scales = vec![];
        let mut a: Vec<f64> = (0..n)
            .map(|i| self.start[i] * self.emit[i][obs[0]])
            .collect();
        scales.push(normalize(&mut a));
        alphas.push(a);
        for &o in &obs[1..] {
            let prev = alphas.last().expect("non-empty");
            let mut a: Vec<f64> = (0..n)
                .map(|j| (0..n).map(|i| prev[i] * self.trans[i][j]).sum::<f64>() * self.emit[j][o])
                .collect();
            scales.push(normalize(&mut a));
            alphas.push(a);
        }
        (alphas, scales)
    }
    fn backward(&self, obs: &[usize], scales: &[f64]) -> Vec<Vec<f64>> {
        let n = self.n();
        let t = obs.len();
        let mut betas = vec![vec![1.0; n]; t];
        for k in (0..t - 1).rev() {
            for i in 0..n {
                betas[k][i] = (0..n)
                    .map(|j| self.trans[i][j] * self.emit[j][obs[k + 1]] * betas[k + 1][j])
                    .sum::<f64>()
                    / scales[k + 1].max(1e-300);
            }
        }
        betas
    }
    pub fn log_likelihood(&self, obs: &[usize]) -> Result<f64> {
        self.check(obs)?;
        Ok(self.forward(obs).1.iter().map(|s| s.max(1e-300).ln()).sum())
    }
    /// Posterior state marginals P(state_t | obs).
    pub fn posterior(&self, obs: &[usize]) -> Result<Vec<Vec<f64>>> {
        self.check(obs)?;
        let (a, s) = self.forward(obs);
        let b = self.backward(obs, &s);
        Ok(a.iter()
            .zip(&b)
            .map(|(x, y)| {
                let mut g: Vec<f64> = x.iter().zip(y).map(|(p, q)| p * q).collect();
                normalize(&mut g);
                g
            })
            .collect())
    }
    /// Most likely state path (Viterbi, log space).
    pub fn viterbi(&self, obs: &[usize]) -> Result<Vec<usize>> {
        self.check(obs)?;
        let n = self.n();
        let ln = |v: f64| v.max(1e-300).ln();
        // log tables once (column-major transitions: lt[j·n + i] = ln trans[i][j])
        let lt: Vec<f64> = (0..n * n).map(|x| ln(self.trans[x % n][x / n])).collect();
        let m = self.emit[0].len();
        let le: Vec<f64> = (0..n * m).map(|x| ln(self.emit[x / m][x % m])).collect();
        let mut d: Vec<f64> = (0..n)
            .map(|i| ln(self.start[i]) + le[i * m + obs[0]])
            .collect();
        let mut nd = vec![0.0; n];
        let mut back: Vec<usize> = Vec::with_capacity(n * obs.len().saturating_sub(1));
        for &o in &obs[1..] {
            for j in 0..n {
                let col = &lt[j * n..(j + 1) * n];
                let (bi, bv) = (0..n)
                    .map(|i| (i, d[i] + col[i]))
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .expect("n>0");
                nd[j] = bv + le[j * m + o];
                back.push(bi);
            }
            std::mem::swap(&mut d, &mut nd);
        }
        let mut s = (0..n).max_by(|&a, &b| d[a].total_cmp(&d[b])).expect("n>0");
        let mut path = vec![s];
        for bp in back.chunks(n).rev() {
            s = bp[s];
            path.push(s);
        }
        path.reverse();
        Ok(path)
    }
    /// Baum–Welch EM over several sequences. Returns the log-likelihood trace (before each update).
    pub fn fit(&mut self, seqs: &[Vec<usize>], iters: usize) -> Result<Vec<f64>> {
        let (n, m) = (self.n(), self.emit[0].len());
        let mut trace = vec![];
        for _ in 0..iters {
            let mut st = vec![1e-12; n];
            let mut tr = vec![vec![1e-12; n]; n];
            let mut em = vec![vec![1e-12; m]; n];
            let mut ll = 0.0;
            for obs in seqs {
                self.check(obs)?;
                let (a, s) = self.forward(obs);
                let b = self.backward(obs, &s);
                ll += s.iter().map(|v| v.max(1e-300).ln()).sum::<f64>();
                for t in 0..obs.len() {
                    let mut g: Vec<f64> = (0..n).map(|i| a[t][i] * b[t][i]).collect();
                    normalize(&mut g);
                    for i in 0..n {
                        if t == 0 {
                            st[i] += g[i];
                        }
                        em[i][obs[t]] += g[i];
                    }
                    if t + 1 < obs.len() {
                        for i in 0..n {
                            for j in 0..n {
                                tr[i][j] += a[t][i]
                                    * self.trans[i][j]
                                    * self.emit[j][obs[t + 1]]
                                    * b[t + 1][j]
                                    / s[t + 1].max(1e-300);
                            }
                        }
                    }
                }
            }
            normalize(&mut st);
            for r in tr.iter_mut() {
                normalize(r);
            }
            for r in em.iter_mut() {
                normalize(r);
            }
            self.start = st;
            self.trans = tr;
            self.emit = em;
            trace.push(ll);
        }
        Ok(trace)
    }
    /// Sample (states, observations).
    pub fn sample(&self, len: usize, seed: u64) -> (Vec<usize>, Vec<usize>) {
        let mut rng = Rng::new(seed);
        let mut s = rng.weighted_index(&self.start);
        let (mut states, mut obs) = (vec![], vec![]);
        for _ in 0..len {
            states.push(s);
            obs.push(rng.weighted_index(&self.emit[s]));
            s = rng.weighted_index(&self.trans[s]);
        }
        (states, obs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn viterbi_and_baum_welch() {
        let truth = Hmm::new(
            vec![0.5, 0.5],
            vec![vec![0.95, 0.05], vec![0.1, 0.9]],
            vec![vec![0.9, 0.1], vec![0.2, 0.8]],
        )
        .unwrap();
        let (states, obs) = truth.sample(2000, 4);
        let path = truth.viterbi(&obs).unwrap();
        let acc = path.iter().zip(&states).filter(|(a, b)| a == b).count() as f64 / 2000.0;
        assert!(acc > 0.85, "{acc}");
        let post = truth.posterior(&obs).unwrap();
        assert!((post[10].iter().sum::<f64>() - 1.0).abs() < 1e-9);
        let mut m = Hmm::random(2, 2, 7);
        let trace = m.fit(std::slice::from_ref(&obs), 40).unwrap();
        assert!(
            trace.windows(2).all(|w| w[1] >= w[0] - 1e-6),
            "EM must be monotone"
        );
        assert!(
            m.log_likelihood(&obs).unwrap() > trace[0] + 10.0,
            "EM should improve the likelihood"
        );
        assert!(m.viterbi(&[5]).is_err());
    }
}
