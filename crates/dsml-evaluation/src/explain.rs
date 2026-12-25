//! Model-agnostic explainability: permutation importance, partial dependence, ICE,
//! Shapley values (sampling-based KernelSHAP-style estimator), LIME local surrogates
//! and counterfactual search. Works with any [`Estimator`].

use dsml_core::{DsmlError, Estimator, Matrix, Result, Rng};

/// Permutation importance: mean score drop when each feature is shuffled.
/// Returns (mean, std) per feature.
pub fn permutation_importance(
    model: &dyn Estimator,
    x: &Matrix,
    y: &[f64],
    n_repeats: usize,
    rng: &mut Rng,
) -> Result<Vec<(f64, f64)>> {
    let base = model.score(x, y)?;
    let mut out = Vec::with_capacity(x.ncols());
    for c in 0..x.ncols() {
        let mut drops = Vec::with_capacity(n_repeats);
        for _ in 0..n_repeats.max(1) {
            let mut xp = x.clone();
            let mut col = x.col(c);
            rng.shuffle(&mut col);
            xp.set_col(c, &col);
            drops.push(base - model.score(&xp, y)?);
        }
        let m = drops.iter().sum::<f64>() / drops.len() as f64;
        let s = (drops.iter().map(|d| (d - m).powi(2)).sum::<f64>() / drops.len() as f64).sqrt();
        out.push((m, s));
    }
    Ok(out)
}

fn model_output(model: &dyn Estimator, x: &Matrix, class_index: Option<usize>) -> Result<Vec<f64>> {
    match class_index {
        Some(k) => Ok(model.predict_proba(x)?.col(k)),
        None => model.predict(x),
    }
}

/// Partial dependence of the model output on `feature` over `grid` values.
/// For classifiers pass `class_index` to explain a class probability.
pub fn partial_dependence(
    model: &dyn Estimator,
    x: &Matrix,
    feature: usize,
    grid: &[f64],
    class_index: Option<usize>,
) -> Result<Vec<f64>> {
    Ok(
        individual_conditional_expectation(model, x, feature, grid, class_index)?
            .iter()
            .fold(vec![0.0; grid.len()], |mut acc, curve| {
                for (a, v) in acc.iter_mut().zip(curve) {
                    *a += v;
                }
                acc
            })
            .into_iter()
            .map(|v| v / x.nrows() as f64)
            .collect(),
    )
}

/// ICE curves: one curve per sample.
pub fn individual_conditional_expectation(
    model: &dyn Estimator,
    x: &Matrix,
    feature: usize,
    grid: &[f64],
    class_index: Option<usize>,
) -> Result<Vec<Vec<f64>>> {
    if feature >= x.ncols() {
        return Err(DsmlError::invalid(format!(
            "feature {feature} out of range"
        )));
    }
    let mut curves = vec![vec![0.0; grid.len()]; x.nrows()];
    for (g, &v) in grid.iter().enumerate() {
        let mut xp = x.clone();
        for r in 0..xp.nrows() {
            xp.set(r, feature, v);
        }
        for (r, o) in model_output(model, &xp, class_index)?
            .into_iter()
            .enumerate()
        {
            curves[r][g] = o;
        }
    }
    Ok(curves)
}

/// Evenly spaced grid between the given quantiles of a feature.
pub fn feature_grid(x: &Matrix, feature: usize, points: usize) -> Vec<f64> {
    let col = x.col(feature);
    let lo = dsml_numerical::stats::quantile(&col, 0.05);
    let hi = dsml_numerical::stats::quantile(&col, 0.95);
    (0..points)
        .map(|i| lo + (hi - lo) * i as f64 / (points.max(2) - 1) as f64)
        .collect()
}

/// Shapley values for one instance by Monte-Carlo permutation sampling against a
/// background dataset. Values sum (approximately) to f(x) − E[f(background)].
pub fn shapley_values(
    model: &dyn Estimator,
    instance: &[f64],
    background: &Matrix,
    n_permutations: usize,
    class_index: Option<usize>,
    rng: &mut Rng,
) -> Result<Vec<f64>> {
    let d = instance.len();
    if background.ncols() != d {
        return Err(DsmlError::shape("shapley_values", d, background.ncols()));
    }
    let mut phi = vec![0.0; d];
    let n_perm = n_permutations.max(1);
    // Batch all evaluations of one permutation for efficiency.
    for _ in 0..n_perm {
        let perm = rng.permutation(d);
        let b = background.row(rng.gen_range(background.nrows())).to_vec();
        let mut z = b.clone();
        let mut rows = Vec::with_capacity(d + 1);
        rows.push(z.clone());
        for &j in &perm {
            z[j] = instance[j];
            rows.push(z.clone());
        }
        let out = model_output(model, &Matrix::from_rows(rows)?, class_index)?;
        for (k, &j) in perm.iter().enumerate() {
            phi[j] += out[k + 1] - out[k];
        }
    }
    phi.iter_mut().for_each(|v| *v /= n_perm as f64);
    Ok(phi)
}

/// LIME-style local explanation: fit a proximity-weighted ridge regression to the
/// model's outputs on Gaussian perturbations around `instance`. Returns
/// (intercept, coefficients) in units of feature standard deviations.
pub fn lime_explanation(
    model: &dyn Estimator,
    instance: &[f64],
    x_train: &Matrix,
    n_samples: usize,
    class_index: Option<usize>,
    rng: &mut Rng,
) -> Result<(f64, Vec<f64>)> {
    let d = instance.len();
    let stds: Vec<f64> = x_train
        .col_stds()
        .into_iter()
        .map(|s| if s > 0.0 { s } else { 1.0 })
        .collect();
    let mut z = Matrix::zeros(n_samples, d);
    let mut xs = Matrix::zeros(n_samples, d);
    for r in 0..n_samples {
        for c in 0..d {
            let e = if r == 0 { 0.0 } else { rng.normal() };
            z.set(r, c, e);
            xs.set(r, c, instance[c] + e * stds[c]);
        }
    }
    let y = model_output(model, &xs, class_index)?;
    let width = 0.75 * (d as f64).sqrt();
    let w: Vec<f64> = (0..n_samples)
        .map(|r| (-z.row(r).iter().map(|v| v * v).sum::<f64>() / (width * width)).exp())
        .collect();
    // weighted ridge with intercept: solve (Aᵀ W A + λI) β = Aᵀ W y
    let mut a = Matrix::zeros(n_samples, d + 1);
    for r in 0..n_samples {
        a.set(r, 0, 1.0);
        for c in 0..d {
            a.set(r, c + 1, z.get(r, c));
        }
    }
    let mut ata = Matrix::zeros(d + 1, d + 1);
    let mut aty = vec![0.0; d + 1];
    for r in 0..n_samples {
        let row = a.row(r);
        for i in 0..=d {
            aty[i] += w[r] * row[i] * y[r];
            for j in 0..=d {
                ata.set(i, j, ata.get(i, j) + w[r] * row[i] * row[j]);
            }
        }
    }
    for i in 1..=d {
        ata.set(i, i, ata.get(i, i) + 1e-3);
    }
    let beta = dsml_numerical::linalg::solve(&ata, &aty)?;
    Ok((beta[0], beta[1..].to_vec()))
}

/// Greedy counterfactual search: smallest per-feature changes (in std units, over a
/// grid) that change a classifier's prediction to `target`. Returns the modified
/// instance, or None if no counterfactual was found within `max_changes` features.
pub fn counterfactual(
    model: &dyn Estimator,
    instance: &[f64],
    target: f64,
    x_train: &Matrix,
    max_changes: usize,
) -> Result<Option<Vec<f64>>> {
    let stds = x_train.col_stds();
    let mut cur = instance.to_vec();
    let steps: Vec<f64> = (1..=12)
        .flat_map(|k| [k as f64 * 0.25, -(k as f64) * 0.25])
        .collect();
    for _ in 0..max_changes.max(1) {
        if model.predict(&Matrix::row_vector(&cur))?[0] == target {
            return Ok(Some(cur));
        }
        // try single-feature moves; take the smallest one that reaches the target, else
        // the one that maximises the target-class probability (if available).
        let mut flip: Option<(f64, usize, f64)> = None; // (cost, feature, value)
        let mut best: Option<(f64, usize, f64)> = None; // (target probability, feature, value)
        let classes = model.classes().to_vec();
        let tgt_idx = classes.iter().position(|c| *c == target);
        for f in 0..cur.len() {
            for s in &steps {
                let mut cand = cur.clone();
                cand[f] += s * stds[f].max(1e-12);
                let m = Matrix::row_vector(&cand);
                if model.predict(&m)?[0] == target {
                    let cost = s.abs();
                    if flip.map(|b| cost < b.0).unwrap_or(true) {
                        flip = Some((cost, f, cand[f]));
                    }
                } else if let (Some(ti), None) = (tgt_idx, flip) {
                    let p = model
                        .predict_proba(&m)
                        .map(|pp| pp.get(0, ti))
                        .unwrap_or(0.0);
                    if best.map(|b| p > b.0).unwrap_or(true) {
                        best = Some((p, f, cand[f]));
                    }
                }
            }
        }
        match flip.or(best) {
            Some((_, f, v)) => cur[f] = v,
            None => return Ok(None),
        }
    }
    Ok(if model.predict(&Matrix::row_vector(&cur))?[0] == target {
        Some(cur)
    } else {
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Class 1 when x0 + 0.1*x1 > 1, with a matching probability.
    #[derive(Clone)]
    struct Cut;
    impl Estimator for Cut {
        fn name(&self) -> &'static str {
            "Cut"
        }
        fn fit(&mut self, _x: &Matrix, _y: &[f64]) -> Result<()> {
            Ok(())
        }
        fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
            let p = self.predict_proba(x)?;
            Ok((0..x.nrows())
                .map(|i| (p.get(i, 1) > 0.5) as u8 as f64)
                .collect())
        }
        fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
            Ok(Matrix::from_fn(x.nrows(), 2, |i, c| {
                let p = 1.0 / (1.0 + (1.0 - x.get(i, 0) - 0.1 * x.get(i, 1)).exp());
                if c == 1 {
                    p
                } else {
                    1.0 - p
                }
            }))
        }
        fn classes(&self) -> &[f64] {
            &[0.0, 1.0]
        }
        fn box_clone(&self) -> Box<dyn Estimator> {
            Box::new(self.clone())
        }
    }

    #[test]
    fn counterfactual_takes_the_smallest_flip() {
        let train = Matrix::from_fn(200, 2, |i, _| if i % 2 == 0 { 1.0 } else { -1.0 });
        // the first candidates tried do not flip the class; a later one does
        let new = counterfactual(&Cut, &[0.0, 0.0], 1.0, &train, 1)
            .unwrap()
            .expect("a flip within one change");
        assert!(new[0] > 1.0 && new[0] < 1.3 && new[1] == 0.0, "{new:?}");
        assert_eq!(Cut.predict(&Matrix::row_vector(&new)).unwrap(), [1.0]);
    }

    /// y = 3*x0 + 0*x1 (a fixed linear "model").
    #[derive(Clone)]
    struct Lin;
    impl Estimator for Lin {
        fn name(&self) -> &'static str {
            "Lin"
        }
        fn fit(&mut self, _x: &Matrix, _y: &[f64]) -> Result<()> {
            Ok(())
        }
        fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
            Ok(x.rows_iter().map(|r| 3.0 * r[0]).collect())
        }
        fn box_clone(&self) -> Box<dyn Estimator> {
            Box::new(self.clone())
        }
    }

    #[test]
    fn explanations_identify_the_relevant_feature() {
        let mut rng = Rng::new(0);
        let x = Matrix::from_fn(200, 2, |_, _| rng.normal());
        let y = Lin.predict(&x).unwrap();
        let imp = permutation_importance(&Lin, &x, &y, 3, &mut rng).unwrap();
        assert!(imp[0].0 > 1.0 && imp[1].0.abs() < 1e-12);
        let pd = partial_dependence(&Lin, &x, 0, &[0.0, 1.0], None).unwrap();
        assert!((pd[1] - pd[0] - 3.0).abs() < 1e-9);
        let phi = shapley_values(&Lin, &[2.0, 5.0], &x, 1000, None, &mut rng).unwrap();
        let mean_bg = x.col_means()[0] * 3.0;
        assert!((phi[0] - (6.0 - mean_bg)).abs() < 0.4, "{phi:?}");
        assert!(phi[1].abs() < 1e-9);
        let (_, coef) = lime_explanation(&Lin, &[0.0, 0.0], &x, 500, None, &mut rng).unwrap();
        assert!(coef[0] > 2.0 && coef[1].abs() < 0.1, "{coef:?}");
    }
}
