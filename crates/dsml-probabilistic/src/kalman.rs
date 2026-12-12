//! Linear-Gaussian state-space models: Kalman filter and RTS smoother.
//!
//! x_t = F x_{t-1} + w,  w ~ N(0, Q);   z_t = H x_t + v,  v ~ N(0, R)

use dsml_core::{Matrix, Result};
use dsml_numerical::linalg;

#[derive(Clone, Debug, dsml_derive::State)]
pub struct KalmanFilter {
    pub f: Matrix,
    pub h: Matrix,
    pub q: Matrix,
    pub r: Matrix,
    pub x0: Vec<f64>,
    pub p0: Matrix,
}

#[derive(Clone, Debug, dsml_derive::State)]
pub struct KalmanOutput {
    pub means: Vec<Vec<f64>>,
    pub covs: Vec<Matrix>,
    pub log_likelihood: f64,
}

fn add(a: &Matrix, b: &Matrix) -> Matrix {
    Matrix::from_fn(a.nrows(), a.ncols(), |i, j| a.get(i, j) + b.get(i, j))
}
fn sub(a: &Matrix, b: &Matrix) -> Matrix {
    Matrix::from_fn(a.nrows(), a.ncols(), |i, j| a.get(i, j) - b.get(i, j))
}

impl KalmanFilter {
    /// Constant-velocity model for a 1-D position observed with noise.
    pub fn constant_velocity(dt: f64, process_var: f64, meas_var: f64) -> Self {
        KalmanFilter {
            f: Matrix::from_rows(vec![vec![1.0, dt], vec![0.0, 1.0]]).expect("2x2"),
            h: Matrix::from_rows(vec![vec![1.0, 0.0]]).expect("1x2"),
            q: Matrix::from_rows(vec![
                vec![dt.powi(4) / 4.0, dt.powi(3) / 2.0],
                vec![dt.powi(3) / 2.0, dt * dt],
            ])
            .expect("2x2")
            .scale(process_var),
            r: Matrix::from_rows(vec![vec![meas_var]]).expect("1x1"),
            x0: vec![0.0, 0.0],
            p0: Matrix::identity(2).scale(1e3),
        }
    }
    pub fn filter(&self, zs: &[Vec<f64>]) -> Result<KalmanOutput> {
        let (mut x, mut p) = (self.x0.clone(), self.p0.clone());
        let (mut means, mut covs) = (vec![], vec![]);
        let mut ll = 0.0;
        let ft = self.f.transpose();
        let ht = self.h.transpose();
        for z in zs {
            x = self.f.matvec(&x)?;
            p = add(&self.f.matmul(&p)?.matmul(&ft)?, &self.q);
            let hx = self.h.matvec(&x)?;
            let y: Vec<f64> = z.iter().zip(&hx).map(|(a, b)| a - b).collect();
            let s = add(&self.h.matmul(&p)?.matmul(&ht)?, &self.r);
            let s_inv = linalg::inverse(&s)?;
            let k = p.matmul(&ht)?.matmul(&s_inv)?;
            let ky = k.matvec(&y)?;
            x.iter_mut().zip(&ky).for_each(|(a, b)| *a += b);
            p = sub(&p, &k.matmul(&self.h)?.matmul(&p)?);
            let siy = s_inv.matvec(&y)?;
            ll += -0.5
                * (y.iter().zip(&siy).map(|(a, b)| a * b).sum::<f64>()
                    + linalg::det(&s)?.ln()
                    + y.len() as f64 * (2.0 * std::f64::consts::PI).ln());
            means.push(x.clone());
            covs.push(p.clone());
        }
        Ok(KalmanOutput {
            means,
            covs,
            log_likelihood: ll,
        })
    }
    /// Rauch–Tung–Striebel fixed-interval smoother.
    pub fn smooth(&self, zs: &[Vec<f64>]) -> Result<KalmanOutput> {
        let fo = self.filter(zs)?;
        let n = fo.means.len();
        let (mut xs, mut ps) = (fo.means.clone(), fo.covs.clone());
        let ft = self.f.transpose();
        for t in (0..n.saturating_sub(1)).rev() {
            let pp = add(&self.f.matmul(&fo.covs[t])?.matmul(&ft)?, &self.q);
            let c = fo.covs[t].matmul(&ft)?.matmul(&linalg::inverse(&pp)?)?;
            let xp = self.f.matvec(&fo.means[t])?;
            let d: Vec<f64> = xs[t + 1].iter().zip(&xp).map(|(a, b)| a - b).collect();
            let cd = c.matvec(&d)?;
            xs[t] = fo.means[t].iter().zip(&cd).map(|(a, b)| a + b).collect();
            ps[t] = add(
                &fo.covs[t],
                &c.matmul(&sub(&ps[t + 1], &pp))?.matmul(&c.transpose())?,
            );
        }
        Ok(KalmanOutput {
            means: xs,
            covs: ps,
            log_likelihood: fo.log_likelihood,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;
    #[test]
    fn tracks_and_smooths() {
        let mut rng = Rng::new(0);
        let truth: Vec<f64> = (0..200).map(|t| 0.5 * t as f64).collect();
        let zs: Vec<Vec<f64>> = truth.iter().map(|v| vec![v + 2.0 * rng.normal()]).collect();
        let kf = KalmanFilter::constant_velocity(1.0, 1e-4, 4.0);
        let f = kf.filter(&zs).unwrap();
        let s = kf.smooth(&zs).unwrap();
        let err = |m: &Vec<Vec<f64>>| {
            (50..200).map(|t| (m[t][0] - truth[t]).powi(2)).sum::<f64>() / 150.0
        };
        let raw = (50..200)
            .map(|t| (zs[t][0] - truth[t]).powi(2))
            .sum::<f64>()
            / 150.0;
        assert!(err(&f.means) < raw / 3.0 && err(&s.means) <= err(&f.means));
        assert!((f.means[199][1] - 0.5).abs() < 0.05);
    }
}
