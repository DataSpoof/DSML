//! Unified estimator registry: every classical estimator from `dsml-learn` plus the neural
//! and probabilistic estimators from the other crates, constructible by name.

use dsml_core::{DsmlError, Estimator, Params, Result};

type Factory = fn() -> Box<dyn Estimator>;

/// (name, is_classifier, is_regressor, factory) for the estimators that live outside `dsml-learn`.
fn extra() -> Vec<(&'static str, bool, bool, Factory)> {
    vec![
        ("MLPClassifier", true, false, || {
            Box::new(dsml_deep::mlp::MLPClassifier::new("64,32"))
        }),
        ("MLPRegressor", false, true, || {
            Box::new(dsml_deep::mlp::MLPRegressor::new("64,32"))
        }),
        ("GaussianProcessRegressor", false, true, || {
            Box::new(dsml_probabilistic::gp::GaussianProcessRegressor::new(
                1.0, 1e-6,
            ))
        }),
        ("BayesianLinearRegression", false, true, || {
            Box::new(dsml_probabilistic::bayes::BayesianLinearRegression::new(
                1e-3, 1.0,
            ))
        }),
        ("AutoML", true, true, || {
            Box::new(dsml_automl::AutoML::default())
        }),
    ]
}

/// Register every model type in the workspace with the persistence registry (idempotent).
pub fn register_all() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    dsml_learn::register_persistence();
    ONCE.call_once(|| {
        for (name, _, _, f) in extra() {
            dsml_core::state::register_estimator(name, f);
            dsml_core::state::register_estimator(f().name(), f);
        }
    });
}

/// All registered estimators: (name, is_classifier, is_regressor).
pub fn estimator_names() -> Vec<(&'static str, bool, bool)> {
    dsml_learn::registry::estimators()
        .into_iter()
        .map(|e| (e.0, e.1, e.2))
        .chain(extra().into_iter().map(|e| (e.0, e.1, e.2)))
        .collect()
}

/// Build any registered estimator by (case-insensitive) name and apply hyper-parameters.
pub fn make_estimator(name: &str, params: &Params) -> Result<Box<dyn Estimator>> {
    if let Some(f) = extra().into_iter().find(|e| e.0.eq_ignore_ascii_case(name)) {
        let mut m = (f.3)();
        m.set_params(params)?;
        return Ok(m);
    }
    dsml_learn::registry::make_estimator(name, params).map_err(|e| {
        let names: Vec<&str> = estimator_names().into_iter().map(|n| n.0).collect();
        if names.iter().any(|n| n.eq_ignore_ascii_case(name)) {
            e
        } else {
            DsmlError::invalid(format!(
                "unknown estimator '{name}'. Available: {}",
                names.join(", ")
            ))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::params;
    #[test]
    fn registry_covers_all_crates() {
        let names = estimator_names();
        assert!(names.len() >= 45);
        for n in [
            "MLPClassifier",
            "GaussianProcessRegressor",
            "RandomForestClassifier",
            "AutoML",
        ] {
            assert!(names.iter().any(|e| e.0 == n), "{n}");
        }
        assert!(make_estimator("mlpregressor", &params! {}).is_ok());
        assert!(make_estimator("does-not-exist", &params! {}).is_err());
    }
}
