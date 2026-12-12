//! scikit-learn compatible neural-network estimators: `MLPClassifier`, `MLPRegressor`.
//!
//! Inputs are standardised internally; training uses Adam with mini-batches,
//! L2 penalty `alpha`, optional early stopping on a validation split and
//! learning-rate reduction on plateau.

use crate::layers::Mlp;
use crate::optim::{Adam, Optimizer};
use crate::params::ParamStore;
use crate::schedule::ReduceOnPlateau;
use crate::train::{batches, EarlyStopping, History};
use dsml_core::{DsmlError, Estimator, Matrix, ParamValue, Params, Result, Rng};
use dsml_tensor::{Tape, Tensor};

#[derive(Clone, Debug, dsml_derive::State)]
pub struct MlpConfig {
    /// Hidden sizes, e.g. "100" or "64,32".
    pub hidden_layer_sizes: String,
    pub activation: String,
    pub alpha: f64,
    pub learning_rate_init: f64,
    pub max_iter: usize,
    pub batch_size: usize,
    pub early_stopping: bool,
    pub validation_fraction: f64,
    pub n_iter_no_change: usize,
    pub dropout: f64,
    pub random_state: u64,
}
impl Default for MlpConfig {
    fn default() -> Self {
        MlpConfig {
            hidden_layer_sizes: "100".into(),
            activation: "relu".into(),
            alpha: 1e-4,
            learning_rate_init: 1e-3,
            max_iter: 200,
            batch_size: 32,
            early_stopping: false,
            validation_fraction: 0.1,
            n_iter_no_change: 10,
            dropout: 0.0,
            random_state: 0,
        }
    }
}
impl MlpConfig {
    fn get(&self) -> Params {
        let mut p = Params::new();
        p.insert(
            "hidden_layer_sizes".into(),
            ParamValue::Str(self.hidden_layer_sizes.clone()),
        );
        p.insert(
            "activation".into(),
            ParamValue::Str(self.activation.clone()),
        );
        p.insert("alpha".into(), ParamValue::Float(self.alpha));
        p.insert(
            "learning_rate_init".into(),
            ParamValue::Float(self.learning_rate_init),
        );
        p.insert("max_iter".into(), ParamValue::from(self.max_iter));
        p.insert("batch_size".into(), ParamValue::from(self.batch_size));
        p.insert(
            "early_stopping".into(),
            ParamValue::Bool(self.early_stopping),
        );
        p.insert(
            "validation_fraction".into(),
            ParamValue::Float(self.validation_fraction),
        );
        p.insert(
            "n_iter_no_change".into(),
            ParamValue::from(self.n_iter_no_change),
        );
        p.insert("dropout".into(), ParamValue::Float(self.dropout));
        p.insert(
            "random_state".into(),
            ParamValue::from(self.random_state as usize),
        );
        p
    }
    fn set(&mut self, name: &str, v: ParamValue) -> Result<()> {
        let e = |r: Result<()>| r.map_err(|e| DsmlError::param(name, e.to_string()));
        match name {
            "hidden_layer_sizes" => e(v.as_str().map(|s| self.hidden_layer_sizes = s.into())),
            "activation" => e(v.as_str().map(|s| self.activation = s.into())),
            "alpha" => e(v.as_f64().map(|x| self.alpha = x)),
            "learning_rate_init" => e(v.as_f64().map(|x| self.learning_rate_init = x)),
            "max_iter" => e(v.as_usize().map(|x| self.max_iter = x)),
            "batch_size" => e(v.as_usize().map(|x| self.batch_size = x)),
            "early_stopping" => e(v.as_bool().map(|x| self.early_stopping = x)),
            "validation_fraction" => e(v.as_f64().map(|x| self.validation_fraction = x)),
            "n_iter_no_change" => e(v.as_usize().map(|x| self.n_iter_no_change = x)),
            "dropout" => e(v.as_f64().map(|x| self.dropout = x)),
            "random_state" => e(v.as_usize().map(|x| self.random_state = x as u64)),
            _ => Err(dsml_core::params::unknown_param(
                "MLP",
                name,
                &[
                    "hidden_layer_sizes",
                    "activation",
                    "alpha",
                    "learning_rate_init",
                    "max_iter",
                    "batch_size",
                    "early_stopping",
                    "validation_fraction",
                    "n_iter_no_change",
                    "dropout",
                    "random_state",
                ],
            )),
        }
    }
    fn hidden(&self) -> Result<Vec<usize>> {
        self.hidden_layer_sizes
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                s.trim().parse::<usize>().map_err(|_| {
                    DsmlError::param(
                        "hidden_layer_sizes",
                        "comma-separated integers, e.g. \"64,32\"",
                    )
                })
            })
            .collect()
    }
}

#[allow(clippy::too_many_arguments)]
fn loss_of<'t>(
    p: &crate::params::Bound<'t>,
    net: &Mlp,
    x: Tensor,
    idx: &[usize],
    tape: &'t Tape,
    cls: Option<&[usize]>,
    reg: Option<&[f32]>,
    rng: Option<&mut Rng>,
) -> dsml_tensor::Var<'t> {
    let z = net.forward(p, tape.constant(x), rng);
    match (cls, reg) {
        (Some(c), _) => z.cross_entropy(&idx.iter().map(|&i| c[i]).collect::<Vec<_>>(), None),
        (_, Some(r)) => z.mse(&Tensor {
            shape: vec![idx.len(), 1],
            data: idx.iter().map(|&i| r[i]).collect(),
        }),
        _ => unreachable!("targets given"),
    }
}

/// Shared network + training loop.
#[derive(Clone, Debug, Default, dsml_derive::State)]
struct Net {
    ps: ParamStore,
    mlp: Option<Mlp>,
    mean: Vec<f32>,
    std: Vec<f32>,
    y_mean: f32,
    y_std: f32,
    history: History,
}
impl Net {
    fn input(&self, x: &Matrix) -> Tensor {
        let d = x.ncols();
        Tensor {
            shape: vec![x.nrows(), d],
            data: x
                .as_slice()
                .iter()
                .enumerate()
                .map(|(i, v)| (*v as f32 - self.mean[i % d]) / self.std[i % d])
                .collect(),
        }
    }
    /// `targets`: class indices (classification) or standardised values (regression).
    fn train(
        &mut self,
        cfg: &MlpConfig,
        x: &Matrix,
        out: usize,
        cls: Option<&[usize]>,
        reg: Option<&[f32]>,
    ) -> Result<()> {
        dsml_core::validation::check_finite(x, "X")?;
        let (n, d) = x.shape();
        self.mean = (0..d)
            .map(|j| x.col(j).iter().sum::<f64>() as f32 / n as f32)
            .collect();
        self.std = (0..d)
            .map(|j| {
                let m = self.mean[j] as f64;
                let v = x.col(j).iter().map(|a| (a - m).powi(2)).sum::<f64>() / n as f64;
                if v > 0.0 {
                    v.sqrt() as f32
                } else {
                    1.0
                }
            })
            .collect();
        let mut rng = Rng::new(cfg.random_state);
        let mut sizes = vec![d];
        sizes.extend(cfg.hidden()?);
        sizes.push(out);
        self.ps = ParamStore::new();
        let mut mlp = Mlp::new(&mut self.ps, "mlp", &sizes, &cfg.activation, &mut rng);
        mlp.dropout = cfg.dropout as f32;
        let xt = self.input(x);
        let perm = rng.permutation(n);
        let n_val = if cfg.early_stopping {
            ((n as f64 * cfg.validation_fraction) as usize).clamp(1, n / 2)
        } else {
            0
        };
        let (val, tr): (Vec<usize>, Vec<usize>) = (perm[..n_val].to_vec(), perm[n_val..].to_vec());
        let mut opt = Adam::new(cfg.learning_rate_init as f32);
        let mut es = EarlyStopping::new(cfg.n_iter_no_change, 1e-4);
        let mut plateau = ReduceOnPlateau::new(0.5, cfg.n_iter_no_change / 2 + 1);
        let mut best = self.ps.clone();
        let rows = |idx: &[usize]| Tensor {
            shape: vec![idx.len(), d],
            data: idx
                .iter()
                .flat_map(|&i| xt.data[i * d..(i + 1) * d].to_vec())
                .collect(),
        };
        for epoch in 0..cfg.max_iter {
            let mut tot = 0.0;
            let bs = batches(tr.len(), cfg.batch_size, true, &mut rng);
            for b in &bs {
                let idx: Vec<usize> = b.iter().map(|&i| tr[i]).collect();
                let tape = Tape::new();
                let p = self.ps.bind(&tape);
                let mut loss = loss_of(&p, &mlp, rows(&idx), &idx, &tape, cls, reg, Some(&mut rng));
                // L2 penalty (alpha / 2n) Σ w², weights only
                for l in &mlp.layers {
                    let w = p.v(l.w);
                    loss = loss.add(
                        w.mul(w)
                            .sum()
                            .mul_scalar(cfg.alpha as f32 / (2.0 * tr.len() as f32)),
                    );
                }
                tot += loss.item() * idx.len() as f32;
                let g = p.grads(&tape.backward(loss));
                opt.step(&mut self.ps, &g);
            }
            if !self.ps.all_finite() {
                return Err(DsmlError::numerical(
                    "training diverged (NaN/inf weights); lower learning_rate_init",
                ));
            }
            let tl = tot / tr.len().max(1) as f32;
            self.history.train_loss.push(tl);
            self.history.lr.push(opt.lr());
            let monitor = if n_val > 0 {
                let tape = Tape::new();
                let p = self.ps.bind(&tape);
                let vl = loss_of(&p, &mlp, rows(&val), &val, &tape, cls, reg, None).item();
                self.history.val_loss.push(vl);
                vl
            } else {
                tl
            };
            opt.set_lr(plateau.step(monitor, opt.lr()));
            let (improved, stop) = es.update(monitor, epoch);
            if improved {
                best = self.ps.clone();
            }
            if stop {
                break;
            }
        }
        if cfg.early_stopping {
            self.ps = best;
        }
        mlp.dropout = 0.0;
        self.mlp = Some(mlp);
        Ok(())
    }
    fn forward(&self, x: &Matrix) -> Result<Tensor> {
        let mlp = self
            .mlp
            .as_ref()
            .ok_or_else(|| DsmlError::not_fitted("MLP"))?;
        if x.ncols() != self.mean.len() {
            return Err(DsmlError::shape("MLP.predict", self.mean.len(), x.ncols()));
        }
        dsml_core::validation::check_finite(x, "X")?;
        let tape = Tape::new();
        let p = self.ps.bind(&tape);
        Ok(mlp.forward(&p, tape.constant(self.input(x)), None).value())
    }
}

/// Multi-layer perceptron classifier (softmax output, cross-entropy loss).
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct MLPClassifier {
    pub config: MlpConfig,
    net: Net,
    classes: Vec<f64>,
}
impl MLPClassifier {
    pub fn new(hidden: &str) -> Self {
        MLPClassifier {
            config: MlpConfig {
                hidden_layer_sizes: hidden.into(),
                ..Default::default()
            },
            ..Default::default()
        }
    }
    pub fn loss_curve(&self) -> &[f32] {
        &self.net.history.train_loss
    }
    pub fn params_store(&self) -> &ParamStore {
        &self.net.ps
    }
}
impl Estimator for MLPClassifier {
    fn name(&self) -> &'static str {
        "MLPClassifier"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        dsml_core::validation::check_xy(x, y)?;
        self.classes = dsml_core::validation::check_classification_targets(y)?;
        let codes = dsml_core::validation::encode_labels(y, &self.classes)?;
        self.net
            .train(&self.config, x, self.classes.len(), Some(&codes), None)
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        Tensor::to_matrix(&self.net.forward(x)?.softmax_last())
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        Ok(self
            .net
            .forward(x)?
            .argmax_last()
            .into_iter()
            .map(|i| self.classes[i])
            .collect())
    }
    fn classes(&self) -> &[f64] {
        &self.classes
    }
    fn is_classifier(&self) -> bool {
        true
    }
    fn get_params(&self) -> Params {
        self.config.get()
    }
    fn set_param(&mut self, name: &str, v: ParamValue) -> Result<()> {
        self.config.set(name, v)
    }
    fn box_clone(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }
    dsml_core::state_methods!();
}

/// Multi-layer perceptron regressor (linear output, squared loss; target standardised internally).
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct MLPRegressor {
    pub config: MlpConfig,
    net: Net,
}
impl MLPRegressor {
    pub fn new(hidden: &str) -> Self {
        MLPRegressor {
            config: MlpConfig {
                hidden_layer_sizes: hidden.into(),
                ..Default::default()
            },
            ..Default::default()
        }
    }
}
impl Estimator for MLPRegressor {
    fn name(&self) -> &'static str {
        "MLPRegressor"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        dsml_core::validation::check_xy(x, y)?;
        let m = y.iter().sum::<f64>() / y.len() as f64;
        let s = (y.iter().map(|v| (v - m).powi(2)).sum::<f64>() / y.len() as f64).sqrt();
        self.net.y_mean = m as f32;
        self.net.y_std = if s > 0.0 { s as f32 } else { 1.0 };
        let ys: Vec<f32> = y
            .iter()
            .map(|v| (*v as f32 - self.net.y_mean) / self.net.y_std)
            .collect();
        self.net.train(&self.config, x, 1, None, Some(&ys))
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        Ok(self
            .net
            .forward(x)?
            .data
            .into_iter()
            .map(|v| (v * self.net.y_std + self.net.y_mean) as f64)
            .collect())
    }
    fn get_params(&self) -> Params {
        self.config.get()
    }
    fn set_param(&mut self, name: &str, v: ParamValue) -> Result<()> {
        self.config.set(name, v)
    }
    fn box_clone(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }
    dsml_core::state_methods!();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mlp_estimators() {
        let mut rng = Rng::new(0);
        // XOR-like: not linearly separable
        let x = Matrix::from_fn(400, 2, |_, _| rng.uniform(-1.0, 1.0));
        let y: Vec<f64> = (0..400)
            .map(|i| f64::from(u8::from(x.get(i, 0) * x.get(i, 1) > 0.0)))
            .collect();
        let mut c = MLPClassifier::new("32,16");
        c.config.max_iter = 150;
        c.config.learning_rate_init = 0.01;
        c.fit(&x, &y).unwrap();
        assert!(
            c.score(&x, &y).unwrap() > 0.93,
            "{}",
            c.score(&x, &y).unwrap()
        );
        let p = c.predict_proba(&x).unwrap();
        assert!((p.row(0).iter().sum::<f64>() - 1.0).abs() < 1e-5);
        let yr: Vec<f64> = (0..400)
            .map(|i| (3.0 * x.get(i, 0)).sin() + x.get(i, 1).powi(2) * 10.0)
            .collect();
        let mut r = MLPRegressor::new("64");
        r.config.max_iter = 200;
        r.config.learning_rate_init = 0.01;
        r.config.early_stopping = true;
        r.fit(&x, &yr).unwrap();
        assert!(
            r.score(&x, &yr).unwrap() > 0.95,
            "{}",
            r.score(&x, &yr).unwrap()
        );
        assert!(r.set_param("hidden_layer_sizes", "a,b".into()).is_ok());
        assert!(r.fit(&x, &yr).is_err());
    }
}
