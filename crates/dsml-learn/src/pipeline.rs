//! Composition: `Pipeline`, `TransformerPipeline`, `ColumnTransformer`,
//! `FeatureUnion`, `TransformedTargetRegressor`.
//!
//! Hyper-parameters of nested steps are addressed as `step__param`, exactly like
//! scikit-learn, so pipelines plug straight into `GridSearchCV`.

use dsml_core::{DsmlError, Estimator, Matrix, ParamValue, Params, Result, Transformer};

fn nested_params(prefix: &str, p: Params, out: &mut Params) {
    for (k, v) in p {
        out.insert(format!("{prefix}__{k}"), v);
    }
}

/// Transformers followed by a final estimator. Fitting never leaks test data: every
/// transformer is fitted on the training fold only when used inside CV.
#[derive(Clone, dsml_derive::State)]
pub struct Pipeline {
    pub steps: Vec<(String, Box<dyn Transformer>)>,
    pub final_name: String,
    pub estimator: Box<dyn Estimator>,
}
impl Pipeline {
    pub fn new(estimator: Box<dyn Estimator>) -> Self {
        Pipeline {
            steps: vec![],
            final_name: "model".into(),
            estimator,
        }
    }
    /// Builder: append a transformer step.
    pub fn step(mut self, name: &str, t: Box<dyn Transformer>) -> Self {
        self.steps.push((name.into(), t));
        self
    }
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let mut cur = x.clone();
        for (_, t) in &self.steps {
            cur = t.transform(&cur)?;
        }
        Ok(cur)
    }
    pub fn feature_names_out(&self, input: &[String]) -> Vec<String> {
        let mut n = input.to_vec();
        for (_, t) in &self.steps {
            n = t.feature_names_out(&n);
        }
        n
    }
    pub fn named_step(&self, name: &str) -> Option<&dyn Transformer> {
        self.steps
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, t)| t.as_ref())
    }
}
impl Estimator for Pipeline {
    fn name(&self) -> &'static str {
        "Pipeline"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let mut cur = x.clone();
        for (_, t) in self.steps.iter_mut() {
            cur = t.fit_transform(&cur, Some(y))?;
        }
        self.estimator.fit(&cur, y)
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        self.estimator.predict(&self.transform(x)?)
    }
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        self.estimator.predict_proba(&self.transform(x)?)
    }
    fn decision_function(&self, x: &Matrix) -> Result<Vec<f64>> {
        self.estimator.decision_function(&self.transform(x)?)
    }
    fn classes(&self) -> &[f64] {
        self.estimator.classes()
    }
    fn is_classifier(&self) -> bool {
        self.estimator.is_classifier()
    }
    fn feature_importances(&self) -> Option<Vec<f64>> {
        self.estimator.feature_importances()
    }
    fn get_params(&self) -> Params {
        let mut p = Params::new();
        for (n, t) in &self.steps {
            nested_params(n, t.get_params(), &mut p);
        }
        nested_params(&self.final_name, self.estimator.get_params(), &mut p);
        p
    }
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let (step, rest) = name
            .split_once("__")
            .ok_or_else(|| DsmlError::param(name, "pipeline params are 'step__param'"))?;
        if step == self.final_name {
            return self.estimator.set_param(rest, value);
        }
        match self.steps.iter_mut().find(|(n, _)| n == step) {
            Some((_, t)) => t.set_param(rest, value),
            None => Err(DsmlError::param(name, format!("no step named '{step}'"))),
        }
    }
    fn box_clone(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }
    dsml_core::state_methods!();
}

/// A pipeline of transformers only (itself a transformer).
#[derive(Clone, Default, dsml_derive::State)]
pub struct TransformerPipeline {
    pub steps: Vec<(String, Box<dyn Transformer>)>,
}
impl TransformerPipeline {
    pub fn step(mut self, name: &str, t: Box<dyn Transformer>) -> Self {
        self.steps.push((name.into(), t));
        self
    }
}
impl Transformer for TransformerPipeline {
    fn name(&self) -> &'static str {
        "TransformerPipeline"
    }
    fn fit(&mut self, x: &Matrix, y: Option<&[f64]>) -> Result<()> {
        let mut cur = x.clone();
        for (_, t) in self.steps.iter_mut() {
            cur = t.fit_transform(&cur, y)?;
        }
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let mut cur = x.clone();
        for (_, t) in &self.steps {
            cur = t.transform(&cur)?;
        }
        Ok(cur)
    }
    fn inverse_transform(&self, x: &Matrix) -> Result<Matrix> {
        let mut cur = x.clone();
        for (_, t) in self.steps.iter().rev() {
            cur = t.inverse_transform(&cur)?;
        }
        Ok(cur)
    }
    fn feature_names_out(&self, input: &[String]) -> Vec<String> {
        let mut n = input.to_vec();
        for (_, t) in &self.steps {
            n = t.feature_names_out(&n);
        }
        n
    }
    fn get_params(&self) -> Params {
        let mut p = Params::new();
        for (n, t) in &self.steps {
            nested_params(n, t.get_params(), &mut p);
        }
        p
    }
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let (step, rest) = name
            .split_once("__")
            .ok_or_else(|| DsmlError::param(name, "use 'step__param'"))?;
        match self.steps.iter_mut().find(|(n, _)| n == step) {
            Some((_, t)) => t.set_param(rest, value),
            None => Err(DsmlError::param(name, format!("no step named '{step}'"))),
        }
    }
    fn box_clone(&self) -> Box<dyn Transformer> {
        Box::new(self.clone())
    }
    dsml_core::state_methods!();
}

/// What to do with columns not claimed by any transformer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, dsml_derive::State)]
pub enum Remainder {
    Drop,
    Passthrough,
}

/// Apply different transformers to different column subsets and concatenate.
#[derive(Clone, dsml_derive::State)]
pub struct ColumnTransformer {
    pub transformers: Vec<(String, Box<dyn Transformer>, Vec<usize>)>,
    pub remainder: Remainder,
    rest: Vec<usize>,
    n_in: Option<usize>,
}
impl ColumnTransformer {
    pub fn new(remainder: Remainder) -> Self {
        ColumnTransformer {
            transformers: vec![],
            remainder,
            rest: vec![],
            n_in: None,
        }
    }
    pub fn add(mut self, name: &str, t: Box<dyn Transformer>, cols: Vec<usize>) -> Self {
        self.transformers.push((name.into(), t, cols));
        self
    }
}
fn hcat(parts: &[Matrix], n: usize) -> Matrix {
    let total: usize = parts.iter().map(|p| p.ncols()).sum();
    let mut out = Matrix::zeros(n, total);
    let mut off = 0;
    for p in parts {
        for r in 0..n {
            for c in 0..p.ncols() {
                out.set(r, off + c, p.get(r, c));
            }
        }
        off += p.ncols();
    }
    out
}
impl Transformer for ColumnTransformer {
    fn name(&self) -> &'static str {
        "ColumnTransformer"
    }
    fn fit(&mut self, x: &Matrix, y: Option<&[f64]>) -> Result<()> {
        let d = x.ncols();
        let mut used = vec![false; d];
        for (name, t, cols) in self.transformers.iter_mut() {
            if let Some(c) = cols.iter().find(|&&c| c >= d) {
                return Err(DsmlError::invalid(format!(
                    "ColumnTransformer '{name}': column {c} out of range (X has {d})"
                )));
            }
            cols.iter().for_each(|&c| used[c] = true);
            t.fit(&x.select_cols(cols), y)?;
        }
        self.rest = (0..d).filter(|&c| !used[c]).collect();
        self.n_in = Some(d);
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let n_in = self
            .n_in
            .ok_or_else(|| DsmlError::not_fitted("ColumnTransformer"))?;
        if x.ncols() != n_in {
            return Err(DsmlError::shape("ColumnTransformer", n_in, x.ncols()));
        }
        let mut parts = vec![];
        for (_, t, cols) in &self.transformers {
            parts.push(t.transform(&x.select_cols(cols))?);
        }
        if self.remainder == Remainder::Passthrough && !self.rest.is_empty() {
            parts.push(x.select_cols(&self.rest));
        }
        Ok(hcat(&parts, x.nrows()))
    }
    fn feature_names_out(&self, input: &[String]) -> Vec<String> {
        let pick = |cols: &[usize]| -> Vec<String> {
            cols.iter()
                .map(|&c| input.get(c).cloned().unwrap_or_else(|| format!("x{c}")))
                .collect()
        };
        let mut out = vec![];
        for (n, t, cols) in &self.transformers {
            out.extend(
                t.feature_names_out(&pick(cols))
                    .into_iter()
                    .map(|f| format!("{n}__{f}")),
            );
        }
        if self.remainder == Remainder::Passthrough {
            out.extend(
                pick(&self.rest)
                    .into_iter()
                    .map(|f| format!("remainder__{f}")),
            );
        }
        out
    }
    fn get_params(&self) -> Params {
        let mut p = Params::new();
        for (n, t, _) in &self.transformers {
            nested_params(n, t.get_params(), &mut p);
        }
        p
    }
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        let (step, rest) = name
            .split_once("__")
            .ok_or_else(|| DsmlError::param(name, "use 'name__param'"))?;
        match self.transformers.iter_mut().find(|(n, _, _)| n == step) {
            Some((_, t, _)) => t.set_param(rest, value),
            None => Err(DsmlError::param(
                name,
                format!("no transformer named '{step}'"),
            )),
        }
    }
    fn box_clone(&self) -> Box<dyn Transformer> {
        Box::new(self.clone())
    }
    dsml_core::state_methods!();
}

/// Apply several transformers to the same input and concatenate their outputs.
#[derive(Clone, Default, dsml_derive::State)]
pub struct FeatureUnion {
    pub transformers: Vec<(String, Box<dyn Transformer>)>,
}
impl FeatureUnion {
    pub fn add(mut self, name: &str, t: Box<dyn Transformer>) -> Self {
        self.transformers.push((name.into(), t));
        self
    }
}
impl Transformer for FeatureUnion {
    fn name(&self) -> &'static str {
        "FeatureUnion"
    }
    fn fit(&mut self, x: &Matrix, y: Option<&[f64]>) -> Result<()> {
        for (_, t) in self.transformers.iter_mut() {
            t.fit(x, y)?;
        }
        Ok(())
    }
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let parts: Vec<Matrix> = self
            .transformers
            .iter()
            .map(|(_, t)| t.transform(x))
            .collect::<Result<_>>()?;
        Ok(hcat(&parts, x.nrows()))
    }
    fn feature_names_out(&self, input: &[String]) -> Vec<String> {
        self.transformers
            .iter()
            .flat_map(|(n, t)| {
                t.feature_names_out(input)
                    .into_iter()
                    .map(move |f| format!("{n}__{f}"))
            })
            .collect()
    }
    fn box_clone(&self) -> Box<dyn Transformer> {
        Box::new(self.clone())
    }
    dsml_core::state_methods!();
}

/// Regress on a transformed target (e.g. log1p) and map predictions back.
#[derive(Clone, dsml_derive::State)]
pub struct TransformedTargetRegressor {
    pub regressor: Box<dyn Estimator>,
    pub func: fn(f64) -> f64,
    pub inverse_func: fn(f64) -> f64,
}
impl TransformedTargetRegressor {
    pub fn new(
        regressor: Box<dyn Estimator>,
        func: fn(f64) -> f64,
        inverse_func: fn(f64) -> f64,
    ) -> Self {
        TransformedTargetRegressor {
            regressor,
            func,
            inverse_func,
        }
    }
    pub fn log1p(regressor: Box<dyn Estimator>) -> Self {
        Self::new(regressor, f64::ln_1p, f64::exp_m1)
    }
}
impl Estimator for TransformedTargetRegressor {
    fn name(&self) -> &'static str {
        "TransformedTargetRegressor"
    }
    fn fit(&mut self, x: &Matrix, y: &[f64]) -> Result<()> {
        let t: Vec<f64> = y.iter().map(|v| (self.func)(*v)).collect();
        if t.iter().any(|v| !v.is_finite()) {
            return Err(DsmlError::invalid(
                "target transform produced non-finite values (check the target's domain)",
            ));
        }
        self.regressor.fit(x, &t)
    }
    fn predict(&self, x: &Matrix) -> Result<Vec<f64>> {
        Ok(self
            .regressor
            .predict(x)?
            .into_iter()
            .map(self.inverse_func)
            .collect())
    }
    fn get_params(&self) -> Params {
        let mut p = Params::new();
        nested_params("regressor", self.regressor.get_params(), &mut p);
        p
    }
    fn set_param(&mut self, name: &str, value: ParamValue) -> Result<()> {
        match name.split_once("__") {
            Some(("regressor", rest)) => self.regressor.set_param(rest, value),
            _ => Err(DsmlError::param(name, "use 'regressor__param'")),
        }
    }
    fn box_clone(&self) -> Box<dyn Estimator> {
        Box::new(self.clone())
    }
    dsml_core::state_methods!();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::{LinearRegression, LogisticRegression};
    use crate::model_selection::{cross_val_score, GridSearchCV};
    use crate::preprocessing::{OneHotEncoder, PolynomialFeatures, SimpleImputer, StandardScaler};
    use dsml_core::params::param_grid;
    use dsml_core::Rng;
    #[test]
    fn pipeline_grid_column_union() {
        let mut rng = Rng::new(0);
        let x = Matrix::from_fn(200, 3, |_, c| {
            if c == 2 {
                rng.gen_range(3) as f64
            } else {
                rng.normal() * 10.0
            }
        });
        let y: Vec<f64> = (0..200)
            .map(|i| f64::from(u8::from(x.get(i, 0) + 5.0 * (x.get(i, 2) - 1.0) > 0.0)))
            .collect();
        let ct = ColumnTransformer::new(Remainder::Drop)
            .add("num", Box::new(StandardScaler::new()), vec![0, 1])
            .add("cat", Box::new(OneHotEncoder::new()), vec![2]);
        let names = ct.clone().fit_transform_names(&x);
        assert_eq!(names.len(), 5);
        assert!(names[0].starts_with("num__"));
        let pipe = Pipeline::new(Box::new(LogisticRegression::default()))
            .step("prep", Box::new(ct))
            .step("impute", Box::new(SimpleImputer::default()));
        let s = cross_val_score(&pipe, &x, &y, 5, "accuracy").unwrap();
        assert!(dsml_numerical::stats::mean(&s) > 0.85);
        assert!(pipe.get_params().contains_key("model__c"));
        let grid = param_grid(&[("model__c", vec![0.01.into(), 1.0.into()])]);
        let mut gs = GridSearchCV::new(Box::new(pipe), grid);
        gs.fit(&x, &y).unwrap();
        assert_eq!(gs.core.cv_results_.len(), 2);
        let mut fu = FeatureUnion::default()
            .add("s", Box::new(StandardScaler::new()))
            .add("p", Box::new(PolynomialFeatures::new(2)));
        assert_eq!(fu.fit_transform(&x, None).unwrap().ncols(), 3 + 10);
        let yr: Vec<f64> = (0..200).map(|i| (0.1 * x.get(i, 0)).exp()).collect();
        let mut tt = TransformedTargetRegressor::new(
            Box::new(LinearRegression::default()),
            f64::ln,
            f64::exp,
        );
        tt.fit(&x, &yr).unwrap();
        assert!((tt.predict(&x).unwrap()[0] - yr[0]).abs() < 1e-6);
    }
    trait Names {
        fn fit_transform_names(self, x: &Matrix) -> Vec<String>;
    }
    impl Names for ColumnTransformer {
        fn fit_transform_names(mut self, x: &Matrix) -> Vec<String> {
            self.fit(x, None).unwrap();
            self.feature_names_out(&["a".into(), "b".into(), "c".into()])
        }
    }
}
