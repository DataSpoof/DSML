//! Outlier / anomaly detection: IsolationForest, LocalOutlierFactor (incl. novelty
//! mode), EllipticEnvelope (robust covariance via FAST-MCD style C-steps).
//!
//! Convention (scikit-learn): `predict` returns +1 for inliers, −1 for outliers;
//! `score_samples` is higher for more normal points.

use crate::neighbors::NearestNeighbors;
use dsml_core::{DsmlError, Matrix, Result, Rng};
use dsml_numerical::{linalg, stats};

fn c_factor(n: f64) -> f64 {
    if n <= 1.0 {
        0.0
    } else if n <= 2.0 {
        1.0
    } else {
        2.0 * ((n - 1.0).ln() + 0.5772156649) - 2.0 * (n - 1.0) / n
    }
}

#[derive(Clone, Debug, dsml_derive::State)]
enum INode {
    Split {
        f: usize,
        t: f64,
        l: usize,
        r: usize,
    },
    Leaf {
        size: usize,
    },
}

/// Isolation Forest (Liu et al. 2008).
#[derive(Clone, Debug, dsml_derive::State)]
pub struct IsolationForest {
    pub n_estimators: usize,
    pub max_samples: usize,
    /// Expected outlier fraction, or `None` for the paper's −0.5 score threshold.
    pub contamination: Option<f64>,
    pub seed: u64,
    trees: Vec<Vec<INode>>,
    psi: usize,
    pub offset_: f64,
    n_features: Option<usize>,
}
impl Default for IsolationForest {
    fn default() -> Self {
        IsolationForest {
            n_estimators: 100,
            max_samples: 256,
            contamination: None,
            seed: 0,
            trees: vec![],
            psi: 0,
            offset_: -0.5,
            n_features: None,
        }
    }
}
impl IsolationForest {
    fn build(
        x: &Matrix,
        idx: &[usize],
        depth: usize,
        max_depth: usize,
        rng: &mut Rng,
        nodes: &mut Vec<INode>,
    ) -> usize {
        let id = nodes.len();
        nodes.push(INode::Leaf { size: idx.len() });
        if idx.len() <= 1 || depth >= max_depth {
            return id;
        }
        // pick a feature with spread
        let d = x.ncols();
        for _ in 0..d {
            let f = rng.gen_range(d);
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for &i in idx {
                lo = lo.min(x.get(i, f));
                hi = hi.max(x.get(i, f));
            }
            if hi > lo {
                let t = rng.uniform(lo, hi);
                let (li, ri): (Vec<usize>, Vec<usize>) =
                    idx.iter().partition(|&&i| x.get(i, f) < t);
                let l = Self::build(x, &li, depth + 1, max_depth, rng, nodes);
                let r = Self::build(x, &ri, depth + 1, max_depth, rng, nodes);
                nodes[id] = INode::Split { f, t, l, r };
                return id;
            }
        }
        id
    }
    fn path_length(tree: &[INode], row: &[f64]) -> f64 {
        let mut n = 0;
        let mut depth = 0.0;
        loop {
            match &tree[n] {
                INode::Leaf { size } => return depth + c_factor(*size as f64),
                INode::Split { f, t, l, r } => {
                    n = if row[*f] < *t { *l } else { *r };
                    depth += 1.0;
                }
            }
        }
    }
    pub fn fit(&mut self, x: &Matrix) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        let n = x.nrows();
        if n < 2 {
            return Err(DsmlError::invalid(
                "IsolationForest needs at least 2 samples",
            ));
        }
        self.psi = self.max_samples.min(n);
        let max_depth = (self.psi as f64).log2().ceil() as usize;
        let rng = Rng::new(self.seed);
        self.trees = dsml_core::parallel::par_range(
            self.n_estimators,
            dsml_core::parallel::default_threads(),
            |t| {
                let mut r = rng.fork(t as u64);
                let idx = r.sample_without_replacement(n, self.psi);
                let mut nodes = vec![];
                Self::build(x, &idx, 0, max_depth, &mut r, &mut nodes);
                nodes
            },
        );
        self.n_features = Some(x.ncols());
        self.offset_ = match self.contamination {
            Some(c) => stats::quantile(&self.score_samples(x)?, c),
            None => -0.5,
        };
        Ok(())
    }
    /// Negated anomaly score in (−1, 0]: lower = more anomalous.
    pub fn score_samples(&self, x: &Matrix) -> Result<Vec<f64>> {
        let d = self
            .n_features
            .ok_or_else(|| DsmlError::not_fitted("IsolationForest"))?;
        dsml_core::validation::check_predict(x, d, "IsolationForest")?;
        let c = c_factor(self.psi as f64);
        Ok((0..x.nrows())
            .map(|r| {
                let h: f64 = self
                    .trees
                    .iter()
                    .map(|t| Self::path_length(t, x.row(r)))
                    .sum::<f64>()
                    / self.trees.len() as f64;
                -(2f64).powf(-h / c)
            })
            .collect())
    }
    pub fn decision_function(&self, x: &Matrix) -> Result<Vec<f64>> {
        Ok(self
            .score_samples(x)?
            .into_iter()
            .map(|s| s - self.offset_)
            .collect())
    }
    pub fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        Ok(self
            .decision_function(x)?
            .into_iter()
            .map(|d| if d < 0.0 { -1.0 } else { 1.0 })
            .collect())
    }
    pub fn fit_predict(&mut self, x: &Matrix) -> Result<Vec<f64>> {
        self.fit(x)?;
        self.predict(x)
    }
}

fn split_nn(v: Vec<Vec<(f64, usize)>>) -> (Vec<Vec<f64>>, Vec<Vec<usize>>) {
    v.into_iter().map(|r| r.into_iter().unzip()).unzip()
}

/// Local Outlier Factor.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct LocalOutlierFactor {
    pub n_neighbors: usize,
    pub contamination: f64,
    /// If true, `predict` / `score_samples` work on new data (novelty detection).
    pub novelty: bool,
    nn: Option<NearestNeighbors>,
    k_: usize,
    kdist: Vec<f64>,
    lrd: Vec<f64>,
    /// −LOF of the training samples.
    pub negative_outlier_factor_: Vec<f64>,
    pub offset_: f64,
}
impl LocalOutlierFactor {
    pub fn new(n_neighbors: usize) -> Self {
        LocalOutlierFactor {
            n_neighbors,
            contamination: 0.1,
            novelty: false,
            nn: None,
            k_: 0,
            kdist: vec![],
            lrd: vec![],
            negative_outlier_factor_: vec![],
            offset_: -1.5,
        }
    }
    pub fn fit(&mut self, x: &Matrix) -> Result<()> {
        let k = self.n_neighbors.min(x.nrows() - 1).max(1);
        let mut nn = NearestNeighbors::new("euclidean");
        nn.fit(x)?;
        self.k_ = k;
        let (d, i) = split_nn(nn.kneighbors(x, k, true)?);
        self.kdist = d.iter().map(|r| *r.last().expect("k>=1")).collect();
        self.lrd = (0..x.nrows())
            .map(|p| {
                let reach: f64 = i[p]
                    .iter()
                    .zip(&d[p])
                    .map(|(&o, &dist)| dist.max(self.kdist[o]))
                    .sum::<f64>()
                    / k as f64;
                1.0 / reach.max(1e-12)
            })
            .collect();
        self.negative_outlier_factor_ = (0..x.nrows())
            .map(|p| -(i[p].iter().map(|&o| self.lrd[o]).sum::<f64>() / k as f64) / self.lrd[p])
            .collect();
        self.offset_ = stats::quantile(&self.negative_outlier_factor_, self.contamination);
        self.nn = Some(nn);
        Ok(())
    }
    /// Training-set labels (+1 inlier / −1 outlier).
    pub fn fit_predict(&mut self, x: &Matrix) -> Result<Vec<f64>> {
        self.fit(x)?;
        Ok(self
            .negative_outlier_factor_
            .iter()
            .map(|s| if *s < self.offset_ { -1.0 } else { 1.0 })
            .collect())
    }
    /// −LOF for new points (novelty mode).
    pub fn score_samples(&self, x: &Matrix) -> Result<Vec<f64>> {
        if !self.novelty {
            return Err(DsmlError::unsupported(
                "score_samples on new data requires novelty=true",
            ));
        }
        let nn = self
            .nn
            .as_ref()
            .ok_or_else(|| DsmlError::not_fitted("LocalOutlierFactor"))?;
        let k = self.k_;
        let (d, i) = split_nn(nn.kneighbors(x, k, false)?);
        Ok((0..x.nrows())
            .map(|p| {
                let reach: f64 = i[p]
                    .iter()
                    .zip(&d[p])
                    .map(|(&o, &dist)| dist.max(self.kdist[o]))
                    .sum::<f64>()
                    / k as f64;
                let lrd = 1.0 / reach.max(1e-12);
                -(i[p].iter().map(|&o| self.lrd[o]).sum::<f64>() / k as f64) / lrd
            })
            .collect())
    }
    pub fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        Ok(self
            .score_samples(x)?
            .into_iter()
            .map(|s| if s < self.offset_ { -1.0 } else { 1.0 })
            .collect())
    }
}

/// Robust Gaussian envelope: Minimum Covariance Determinant via random starts + C-steps.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct EllipticEnvelope {
    pub contamination: f64,
    pub support_fraction: Option<f64>,
    pub seed: u64,
    pub location_: Vec<f64>,
    pub covariance_: Matrix,
    precision: Matrix,
    pub offset_: f64,
}
impl Default for EllipticEnvelope {
    fn default() -> Self {
        EllipticEnvelope {
            contamination: 0.1,
            support_fraction: None,
            seed: 0,
            location_: vec![],
            covariance_: Matrix::zeros(0, 0),
            precision: Matrix::zeros(0, 0),
            offset_: 0.0,
        }
    }
}
impl EllipticEnvelope {
    fn est(x: &Matrix, idx: &[usize]) -> Result<(Vec<f64>, Matrix)> {
        let s = x.select_rows(idx);
        let mut c = stats::covariance_matrix(&s)?;
        for j in 0..c.ncols() {
            c.set(j, j, c.get(j, j) + 1e-9);
        }
        Ok((s.col_means(), c))
    }
    fn mahal(x: &Matrix, mu: &[f64], prec: &Matrix) -> Vec<f64> {
        (0..x.nrows())
            .map(|r| {
                let d: Vec<f64> = x.row(r).iter().zip(mu).map(|(a, b)| a - b).collect();
                let pd = prec.matvec(&d).expect("dims match");
                d.iter().zip(&pd).map(|(a, b)| a * b).sum()
            })
            .collect()
    }
    fn logdet(c: &Matrix) -> f64 {
        match linalg::cholesky(c) {
            Ok(l) => 2.0 * (0..l.nrows()).map(|i| l.get(i, i).ln()).sum::<f64>(),
            Err(_) => f64::INFINITY,
        }
    }
    pub fn fit(&mut self, x: &Matrix) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        let (n, d) = x.shape();
        let h = ((self
            .support_fraction
            .unwrap_or((n + d + 1) as f64 / (2 * n) as f64)
            * n as f64)
            .ceil() as usize)
            .clamp(d + 1, n);
        let mut rng = Rng::new(self.seed);
        let mut best: Option<(f64, Vec<f64>, Matrix)> = None;
        for _ in 0..30 {
            let mut idx = rng.sample_without_replacement(n, d + 1);
            let (mut mu, mut c) = Self::est(x, &idx)?;
            for _ in 0..20 {
                let prec = match linalg::inverse(&c) {
                    Ok(p) => p,
                    Err(_) => break,
                };
                let dist = Self::mahal(x, &mu, &prec);
                let mut order: Vec<usize> = (0..n).collect();
                order.sort_by(|&a, &b| dist[a].partial_cmp(&dist[b]).expect("finite"));
                let new: Vec<usize> = order[..h].to_vec();
                if new == idx {
                    break;
                }
                idx = new;
                let e = Self::est(x, &idx)?;
                mu = e.0;
                c = e.1;
            }
            let ld = Self::logdet(&c);
            if best.as_ref().map(|b| ld < b.0).unwrap_or(true) {
                best = Some((ld, mu, c));
            }
        }
        let (_, mu, c) = best.ok_or_else(|| DsmlError::numerical("MCD failed"))?;
        self.precision = linalg::inverse(&c)?;
        self.location_ = mu;
        self.covariance_ = c;
        let s = self.score_samples(x)?;
        self.offset_ = stats::quantile(&s, self.contamination);
        Ok(())
    }
    /// Squared Mahalanobis distances under the robust fit.
    pub fn mahalanobis(&self, x: &Matrix) -> Vec<f64> {
        Self::mahal(x, &self.location_, &self.precision)
    }
    pub fn score_samples(&self, x: &Matrix) -> Result<Vec<f64>> {
        if self.location_.is_empty() {
            return Err(DsmlError::not_fitted("EllipticEnvelope"));
        }
        Ok(self.mahalanobis(x).into_iter().map(|m| -m).collect())
    }
    pub fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        Ok(self
            .score_samples(x)?
            .into_iter()
            .map(|s| if s < self.offset_ { -1.0 } else { 1.0 })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn data() -> (Matrix, Vec<bool>) {
        let mut rng = Rng::new(0);
        let mut rows = vec![];
        let mut out = vec![];
        for i in 0..220 {
            if i < 200 {
                rows.push(vec![rng.normal(), rng.normal() * 0.5]);
                out.push(false);
            } else {
                rows.push(vec![
                    rng.uniform(5.0, 8.0) * if i % 2 == 0 { 1.0 } else { -1.0 },
                    rng.uniform(4.0, 6.0),
                ]);
                out.push(true);
            }
        }
        (Matrix::from_rows(rows).unwrap(), out)
    }
    fn recall(pred: &[f64], truth: &[bool]) -> f64 {
        let tp = pred
            .iter()
            .zip(truth)
            .filter(|(p, t)| **p < 0.0 && **t)
            .count();
        tp as f64 / truth.iter().filter(|t| **t).count() as f64
    }
    #[test]
    fn detectors_find_outliers() {
        let (x, t) = data();
        let mut iso = IsolationForest {
            contamination: Some(0.1),
            ..Default::default()
        };
        assert!(recall(&iso.fit_predict(&x).unwrap(), &t) >= 0.95);
        let mut lof = LocalOutlierFactor::new(20);
        assert!(recall(&lof.fit_predict(&x).unwrap(), &t) >= 0.95);
        let mut ee = EllipticEnvelope::default();
        ee.fit(&x).unwrap();
        assert!(recall(&ee.predict(&x).unwrap(), &t) >= 0.95);
        let mut nov = LocalOutlierFactor {
            novelty: true,
            ..LocalOutlierFactor::new(20)
        };
        nov.fit(&x.select_rows(&(0..200).collect::<Vec<_>>()))
            .unwrap();
        let p = nov
            .predict(&Matrix::from_rows(vec![vec![0.0, 0.0], vec![10.0, 10.0]]).unwrap())
            .unwrap();
        assert_eq!(p, vec![1.0, -1.0]);
    }
}
