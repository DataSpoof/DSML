//! Name → estimator factory, used by AutoML, the Python bindings and config files
//! (e.g. `mlpilot.yaml`): `make_estimator("RandomForestClassifier", &params)`.

use crate::*;
use dsml_core::{DsmlError, Estimator, Params, Result, Transformer};

type Factory = fn() -> Box<dyn Estimator>;
type TFactory = fn() -> Box<dyn Transformer>;

/// (name, is_classifier, is_regressor, factory)
pub fn estimators() -> Vec<(&'static str, bool, bool, Factory)> {
    vec![
        ("LinearRegression", false, true, || {
            Box::new(linear::LinearRegression::default())
        }),
        ("Ridge", false, true, || Box::new(linear::Ridge::default())),
        ("Lasso", false, true, || Box::new(linear::Lasso(1.0))),
        ("ElasticNet", false, true, || {
            Box::new(linear::ElasticNet::default())
        }),
        ("BayesianRidge", false, true, || {
            Box::new(linear::BayesianRidge::default())
        }),
        ("HuberRegressor", false, true, || {
            Box::new(linear::HuberRegressor::default())
        }),
        ("QuantileRegressor", false, true, || {
            Box::new(linear::QuantileRegressor::new(0.5))
        }),
        ("RANSACRegressor", false, true, || {
            Box::new(linear::RansacRegressor::default())
        }),
        ("TheilSenRegressor", false, true, || {
            Box::new(linear::TheilSenRegressor::default())
        }),
        ("PoissonRegressor", false, true, || {
            Box::new(linear::PoissonRegressor(1.0))
        }),
        ("GammaRegressor", false, true, || {
            Box::new(linear::GammaRegressor(1.0))
        }),
        ("SGDRegressor", false, true, || {
            Box::new(linear::SgdModel::regressor("squared_error"))
        }),
        ("LogisticRegression", true, false, || {
            Box::new(linear::LogisticRegression::default())
        }),
        ("SGDClassifier", true, false, || {
            Box::new(linear::SgdModel::classifier("hinge"))
        }),
        ("LinearSVC", true, false, || {
            Box::new(linear::linear_svc(1.0))
        }),
        ("DecisionTreeClassifier", true, false, || {
            Box::new(tree::DecisionTreeClassifier::default())
        }),
        ("DecisionTreeRegressor", false, true, || {
            Box::new(tree::DecisionTreeRegressor::default())
        }),
        ("RandomForestClassifier", true, false, || {
            Box::new(ensemble::RandomForestClassifier::default())
        }),
        ("RandomForestRegressor", false, true, || {
            Box::new(ensemble::RandomForestRegressor::default())
        }),
        ("ExtraTreesClassifier", true, false, || {
            Box::new(ensemble::ExtraTreesClassifier::default())
        }),
        ("ExtraTreesRegressor", false, true, || {
            Box::new(ensemble::ExtraTreesRegressor::default())
        }),
        ("AdaBoostClassifier", true, false, || {
            Box::new(ensemble::AdaBoostClassifier::default())
        }),
        ("AdaBoostRegressor", false, true, || {
            Box::new(ensemble::AdaBoostRegressor::default())
        }),
        ("GradientBoostingClassifier", true, false, || {
            Box::new(ensemble::GradientBoostingClassifier::default())
        }),
        ("GradientBoostingRegressor", false, true, || {
            Box::new(ensemble::GradientBoostingRegressor::default())
        }),
        ("HistGradientBoostingClassifier", true, false, || {
            Box::new(hist_gb::HistGradientBoostingClassifier::default())
        }),
        ("HistGradientBoostingRegressor", false, true, || {
            Box::new(hist_gb::HistGradientBoostingRegressor::default())
        }),
        ("KNeighborsClassifier", true, false, || {
            Box::new(neighbors::KNeighborsClassifier::new(5))
        }),
        ("KNeighborsRegressor", false, true, || {
            Box::new(neighbors::KNeighborsRegressor::new(5))
        }),
        ("NearestCentroid", true, false, || {
            Box::new(neighbors::NearestCentroid::default())
        }),
        ("GaussianNB", true, false, || {
            Box::new(naive_bayes::GaussianNB::default())
        }),
        ("MultinomialNB", true, false, || {
            Box::new(naive_bayes::MultinomialNB(1.0))
        }),
        ("ComplementNB", true, false, || {
            Box::new(naive_bayes::ComplementNB(1.0))
        }),
        ("BernoulliNB", true, false, || {
            Box::new(naive_bayes::BernoulliNB(1.0))
        }),
        ("CategoricalNB", true, false, || {
            Box::new(naive_bayes::CategoricalNB(1.0))
        }),
        ("LinearDiscriminantAnalysis", true, false, || {
            Box::new(discriminant::LinearDiscriminantAnalysis::default())
        }),
        ("QuadraticDiscriminantAnalysis", true, false, || {
            Box::new(discriminant::QuadraticDiscriminantAnalysis::default())
        }),
        ("SVC", true, false, || Box::new(svm::SVC::new("rbf", 1.0))),
        ("SVR", false, true, || Box::new(svm::SVR::default())),
        ("LabelPropagation", true, false, || {
            Box::new(semi_supervised::LabelPropagation::new())
        }),
        ("LabelSpreading", true, false, || {
            Box::new(semi_supervised::label_spreading())
        }),
        ("IsotonicRegression", false, true, || {
            Box::new(calibration::IsotonicRegression::default())
        }),
    ]
}

/// (name, factory) for transformers.
pub fn transformers() -> Vec<(&'static str, TFactory)> {
    vec![
        ("StandardScaler", || {
            Box::new(preprocessing::StandardScaler::new())
        }),
        ("MinMaxScaler", || {
            Box::new(preprocessing::MinMaxScaler::default())
        }),
        ("MaxAbsScaler", || {
            Box::new(preprocessing::MaxAbsScaler::default())
        }),
        ("RobustScaler", || {
            Box::new(preprocessing::RobustScaler::default())
        }),
        ("Normalizer", || {
            Box::new(preprocessing::Normalizer::default())
        }),
        (
            "Binarizer",
            || Box::new(preprocessing::Binarizer::default()),
        ),
        ("OneHotEncoder", || {
            Box::new(preprocessing::OneHotEncoder::new())
        }),
        ("SimpleImputer", || {
            Box::new(preprocessing::SimpleImputer::default())
        }),
        ("KNNImputer", || Box::new(preprocessing::KNNImputer::new(5))),
        ("IterativeImputer", || {
            Box::new(preprocessing::IterativeImputer::default())
        }),
        ("MissingIndicator", || {
            Box::new(preprocessing::MissingIndicator::default())
        }),
        ("PowerTransformer", || {
            Box::new(preprocessing::PowerTransformer::default())
        }),
        ("QuantileTransformer", || {
            Box::new(preprocessing::QuantileTransformer::default())
        }),
        ("PolynomialFeatures", || {
            Box::new(preprocessing::PolynomialFeatures::new(2))
        }),
        ("KBinsDiscretizer", || {
            Box::new(preprocessing::KBinsDiscretizer::new(5, "quantile"))
        }),
        ("VarianceThreshold", || {
            Box::new(feature_selection::VarianceThreshold::default())
        }),
        ("PCA", || Box::new(decomposition::PCA::new(2))),
        ("TruncatedSVD", || {
            Box::new(decomposition::TruncatedSVD::new(2))
        }),
    ]
}

/// Build an estimator by name and apply hyper-parameters.
pub fn make_estimator(name: &str, params: &Params) -> Result<Box<dyn Estimator>> {
    let all = estimators();
    let f = all
        .iter()
        .find(|e| e.0.eq_ignore_ascii_case(name))
        .ok_or_else(|| {
            let names: Vec<&str> = all.iter().map(|e| e.0).collect();
            DsmlError::invalid(format!(
                "unknown estimator '{name}'. Available: {}",
                names.join(", ")
            ))
        })?;
    let mut m = (f.3)();
    m.set_params(params)?;
    Ok(m)
}

/// Build a transformer by name and apply hyper-parameters.
pub fn make_transformer(name: &str, params: &Params) -> Result<Box<dyn Transformer>> {
    let all = transformers();
    let f = all
        .iter()
        .find(|e| e.0.eq_ignore_ascii_case(name))
        .ok_or_else(|| DsmlError::invalid(format!("unknown transformer '{name}'")))?;
    let mut t = (f.1)();
    for (k, v) in params {
        t.set_param(k, v.clone())?;
    }
    Ok(t)
}

/// Register every dsml-learn estimator, transformer and clusterer with the persistence factory
/// registry so `{type, state}` artifacts can be loaded (idempotent, cheap after the first call).
pub fn register_persistence() {
    use dsml_core::state::{register_clusterer, register_estimator, register_transformer};
    use dsml_core::Clusterer;
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        for (name, _, _, f) in estimators() {
            register_estimator(name, f);
            register_estimator(f().name(), f);
        }
        for (name, f) in transformers() {
            register_transformer(name, f);
            register_transformer(f().name(), f);
        }
        fn tree() -> Box<dyn Estimator> {
            Box::new(tree::DecisionTreeClassifier::default())
        }
        let extra: &[(&str, fn() -> Box<dyn Estimator>)] = &[
            ("TweedieRegressor", || {
                Box::new(linear::PoissonRegressor(1.0))
            }),
            ("BaggingClassifier", || {
                Box::new(ensemble::BaggingModel::new(tree(), 10))
            }),
            ("BaggingRegressor", || {
                Box::new(ensemble::BaggingModel::new(tree(), 10))
            }),
            ("VotingClassifier", || {
                Box::new(ensemble::VotingModel::classifier(vec![], "hard"))
            }),
            ("VotingRegressor", || {
                Box::new(ensemble::VotingModel::regressor(vec![]))
            }),
            ("StackingClassifier", || {
                Box::new(ensemble::StackingModel::new(vec![], tree()))
            }),
            ("StackingRegressor", || {
                Box::new(ensemble::StackingModel::new(vec![], tree()))
            }),
            ("CalibratedClassifierCV", || {
                Box::new(calibration::CalibratedClassifierCV::new(
                    tree(),
                    "sigmoid",
                    3,
                ))
            }),
            ("OneVsRestClassifier", || {
                Box::new(calibration::OneVsRestClassifier::new(tree()))
            }),
            ("OneVsOneClassifier", || {
                Box::new(calibration::OneVsOneClassifier::new(tree()))
            }),
            ("Pipeline", || Box::new(pipeline::Pipeline::new(tree()))),
            ("TransformedTargetRegressor", || {
                Box::new(pipeline::TransformedTargetRegressor::new(
                    tree(),
                    |v| v,
                    |v| v,
                ))
            }),
            ("SelfTrainingClassifier", || {
                Box::new(semi_supervised::SelfTrainingClassifier::new(tree(), 0.75))
            }),
            ("OneClassSVM", || Box::new(svm::OneClassSVM::default())),
            ("GridSearchCV", || {
                Box::new(model_selection::GridSearchCV::new(tree(), vec![]))
            }),
            ("RandomizedSearchCV", || {
                Box::new(model_selection::RandomizedSearchCV::new(
                    tree(),
                    vec![],
                    1,
                    0,
                ))
            }),
            ("HalvingGridSearchCV", || {
                Box::new(model_selection::HalvingGridSearchCV::new(tree(), vec![]))
            }),
            ("LinearDiscriminantAnalysis", || {
                Box::new(discriminant::LinearDiscriminantAnalysis::default())
            }),
        ];
        for (n, f) in extra {
            register_estimator(n, *f);
        }
        let extra_t: &[(&str, fn() -> Box<dyn Transformer>)] = &[
            ("ColumnTransformer", || {
                Box::new(pipeline::ColumnTransformer::new(pipeline::Remainder::Drop))
            }),
            ("FeatureUnion", || {
                Box::new(pipeline::FeatureUnion::default())
            }),
            ("TransformerPipeline", || {
                Box::new(pipeline::TransformerPipeline::default())
            }),
            ("FunctionTransformer", || {
                Box::new(preprocessing::FunctionTransformer::log1p())
            }),
            ("TargetEncoder", || {
                Box::new(preprocessing::TargetEncoder::new(1.0))
            }),
            ("FactorAnalysis", || {
                Box::new(decomposition::FactorAnalysis::new(2))
            }),
            ("FastICA", || Box::new(decomposition::FastICA::new(2))),
            ("IncrementalPCA", || {
                Box::new(decomposition::IncrementalPCA::new(2))
            }),
            ("KernelPCA", || {
                Box::new(decomposition::KernelPCA::new(2, "rbf"))
            }),
            ("NMF", || Box::new(decomposition::NMF::new(2))),
            ("SelectKBest", || {
                Box::new(feature_selection::SelectKBest::new("f_classif", 2))
            }),
            ("RFE", || Box::new(feature_selection::RFE::new(tree(), 2))),
            ("RFECV", || {
                Box::new(feature_selection::RFECV::new(
                    tree(),
                    model_selection::CvOptions::default(),
                ))
            }),
            ("SelectFromModel", || {
                Box::new(feature_selection::SelectFromModel::new(tree(), "mean"))
            }),
            ("SequentialFeatureSelector", || {
                Box::new(feature_selection::SequentialFeatureSelector::new(
                    tree(),
                    2,
                    true,
                ))
            }),
            ("LinearDiscriminantAnalysis", || {
                Box::new(discriminant::LinearDiscriminantAnalysis::default())
            }),
        ];
        for (n, f) in extra_t {
            register_transformer(n, *f);
        }
        let clusterers: &[fn() -> Box<dyn Clusterer>] = &[
            || Box::new(cluster::KMeans::new(8)),
            || Box::new(cluster::MiniBatchKMeans::new(8)),
            || Box::new(cluster::Dbscan::new(0.5, 5)),
            || Box::new(cluster::Optics::new(5)),
            || Box::new(cluster::Hdbscan::new(5)),
            || Box::new(cluster::MeanShift::default()),
            || Box::new(cluster::AgglomerativeClustering::new(2, "ward")),
            || Box::new(cluster::SpectralClustering::new(2)),
            || Box::new(cluster::Birch::new(0.5, None)),
            || Box::new(cluster::GaussianMixture::new(2)),
            || Box::new(cluster::AffinityPropagation::default()),
        ];
        for f in clusterers {
            register_clusterer(f().name(), *f);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two `to_bytes` calls can straddle a second boundary, so blank the creation time
    /// (same number of digits, so the header length is unchanged).
    fn without_timestamp(mut b: Vec<u8>) -> Vec<u8> {
        let key = b"\"created_unix\":";
        if let Some(at) = b.windows(key.len()).position(|w| w == key) {
            let mut i = at + key.len();
            while i < b.len() && b[i].is_ascii_digit() {
                b[i] = b'0';
                i += 1;
            }
        }
        b
    }
    use dsml_core::{params, Matrix, Rng};
    #[test]
    fn every_registered_estimator_fits() {
        let mut rng = Rng::new(0);
        let x = Matrix::from_fn(80, 3, |_, _| rng.uniform(0.1, 3.0));
        let yc: Vec<f64> = (0..80)
            .map(|i| f64::from(u8::from(x.get(i, 0) > 1.5)))
            .collect();
        let yr: Vec<f64> = (0..80)
            .map(|i| 1.0 + x.get(i, 0) + 0.5 * x.get(i, 1))
            .collect();
        for (name, clf, _, f) in estimators() {
            let mut m = f();
            let (xx, y) = if name == "IsotonicRegression" {
                (x.select_cols(&[0]), &yr)
            } else if name == "CategoricalNB" {
                (x.map(f64::floor), &yc)
            } else {
                (x.clone(), if clf { &yc } else { &yr })
            };
            m.fit(&xx, y).unwrap_or_else(|e| panic!("{name}: {e}"));
            let p = m.predict(&xx).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(p.len(), 80, "{name}");
            assert!(p.iter().all(|v| v.is_finite()), "{name}");
        }
        let m = make_estimator(
            "randomforestclassifier",
            &params! { "n_estimators" => 7usize },
        )
        .unwrap();
        assert_eq!(m.get_params()["n_estimators"], 7usize.into());
        assert!(make_estimator("Nope", &Params::new()).is_err());
        for (name, f) in transformers() {
            let mut t = f();
            t.fit_transform(&x, Some(&yc))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }
    /// Every model persists through the DSMF state format and reproduces its predictions exactly.
    /// The universal invariant is that save → load → save yields byte-identical artifacts.
    #[test]
    fn every_model_roundtrips_through_dsmf() {
        use dsml_core::Clusterer;
        use dsml_serialization::state_codec::*;
        use dsml_serialization::ModelArtifact;
        register_persistence();
        let mut rng = Rng::new(1);
        let x = Matrix::from_fn(90, 3, |_, _| rng.uniform(0.1, 3.0));
        let yc: Vec<f64> = (0..90)
            .map(|i| f64::from(u8::from(x.get(i, 0) + 0.3 * x.get(i, 2) > 1.8)))
            .collect();
        let y3: Vec<f64> = (0..90)
            .map(|i| (x.get(i, 0) as usize).min(2) as f64)
            .collect();
        let yr: Vec<f64> = (0..90)
            .map(|i| 1.0 + x.get(i, 0) + 0.5 * x.get(i, 1))
            .collect();
        let bytes = |a: &ModelArtifact| ModelArtifact::from_bytes(&a.to_bytes()).unwrap();

        let check_est = |name: &str, m: &dyn Estimator, xx: &Matrix| {
            let a = estimator_to_artifact(m).unwrap_or_else(|e| panic!("{name}: save: {e}"));
            let loaded =
                estimator_from_artifact(&bytes(&a)).unwrap_or_else(|e| panic!("{name}: load: {e}"));
            assert_eq!(loaded.name(), m.name(), "{name}");
            let (p1, p2) = (m.predict(xx).unwrap(), loaded.predict(xx).unwrap());
            assert!(
                p1.iter().zip(&p2).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{name}: predictions differ after reload"
            );
            if let (Ok(a1), Ok(a2)) = (m.predict_proba(xx), loaded.predict_proba(xx)) {
                assert_eq!(a1, a2, "{name}: probabilities differ");
            }
            let again = estimator_to_artifact(loaded.as_ref()).unwrap();
            assert_eq!(
                without_timestamp(again.to_bytes()),
                without_timestamp(a.to_bytes()),
                "{name}: artifact not byte-stable"
            );
        };

        let mut n = 0;
        for (name, clf, _, f) in estimators() {
            let mut m = f();
            let (xx, y) = if name == "IsotonicRegression" {
                (x.select_cols(&[0]), &yr)
            } else if name == "CategoricalNB" {
                (x.map(f64::floor), &yc)
            } else {
                (x.clone(), if clf { &y3 } else { &yr })
            };
            m.fit(&xx, y).unwrap_or_else(|e| panic!("{name}: {e}"));
            check_est(name, m.as_ref(), &xx);
            n += 1;
        }

        // meta-estimators holding nested models
        let lr = || -> Box<dyn Estimator> { Box::new(linear::LogisticRegression::default()) };
        let dt = || -> Box<dyn Estimator> { Box::new(tree::DecisionTreeClassifier::default()) };
        let mut metas: Vec<(&str, Box<dyn Estimator>, bool)> = vec![
            (
                "Bagging",
                Box::new(ensemble::BaggingModel::new(dt(), 5)),
                true,
            ),
            (
                "Voting",
                Box::new(ensemble::VotingModel::classifier(
                    vec![("lr".into(), lr()), ("dt".into(), dt())],
                    "soft",
                )),
                true,
            ),
            (
                "Stacking",
                Box::new(ensemble::StackingModel::new(
                    vec![("lr".into(), lr()), ("dt".into(), dt())],
                    lr(),
                )),
                true,
            ),
            (
                "Pipeline",
                Box::new(
                    pipeline::Pipeline::new(lr())
                        .step("scale", Box::new(preprocessing::StandardScaler::new())),
                ),
                true,
            ),
            (
                "TTR",
                Box::new(pipeline::TransformedTargetRegressor::new(
                    Box::new(linear::Ridge::default()),
                    f64::ln_1p,
                    f64::exp_m1,
                )),
                false,
            ),
            (
                "Calibrated",
                Box::new(calibration::CalibratedClassifierCV::new(lr(), "sigmoid", 3)),
                true,
            ),
            (
                "OvR",
                Box::new(calibration::OneVsRestClassifier::new(lr())),
                true,
            ),
            (
                "OvO",
                Box::new(calibration::OneVsOneClassifier::new(lr())),
                true,
            ),
            (
                "Grid",
                Box::new(model_selection::GridSearchCV::new(
                    Box::new(linear::Ridge::default()),
                    dsml_core::params::param_grid(&[("alpha", vec![0.1.into(), 1.0.into()])]),
                )),
                false,
            ),
        ];
        for (name, m, clf) in metas.iter_mut() {
            m.fit(&x, if *clf { &y3 } else { &yr })
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            check_est(name, m.as_ref(), &x);
            n += 1;
        }

        // transformers
        let mut ts: Vec<(String, Box<dyn Transformer>)> = transformers()
            .into_iter()
            .map(|(n, f)| (n.to_string(), f()))
            .collect();
        ts.push((
            "ColumnTransformer".into(),
            Box::new(
                pipeline::ColumnTransformer::new(pipeline::Remainder::Passthrough).add(
                    "s",
                    Box::new(preprocessing::StandardScaler::new()),
                    vec![0, 1],
                ),
            ),
        ));
        ts.push((
            "FeatureUnion".into(),
            Box::new(
                pipeline::FeatureUnion::default()
                    .add("pca", Box::new(decomposition::PCA::new(2)))
                    .add("mm", Box::new(preprocessing::MinMaxScaler::default())),
            ),
        ));
        ts.push(("RFE".into(), Box::new(feature_selection::RFE::new(lr(), 2))));
        ts.push((
            "SelectFromModel".into(),
            Box::new(feature_selection::SelectFromModel::new(dt(), "mean")),
        ));
        ts.push((
            "SelectKBest".into(),
            Box::new(feature_selection::SelectKBest::new("f_classif", 2)),
        ));
        ts.push((
            "FunctionTransformer".into(),
            Box::new(preprocessing::FunctionTransformer::log1p()),
        ));
        for (name, t) in ts.iter_mut() {
            t.fit(&x, Some(&yc))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let a =
                transformer_to_artifact(t.as_ref()).unwrap_or_else(|e| panic!("{name}: save: {e}"));
            let l = transformer_from_artifact(&bytes(&a))
                .unwrap_or_else(|e| panic!("{name}: load: {e}"));
            assert_eq!(t.transform(&x).unwrap(), l.transform(&x).unwrap(), "{name}");
            assert_eq!(
                without_timestamp(transformer_to_artifact(l.as_ref()).unwrap().to_bytes()),
                without_timestamp(a.to_bytes()),
                "{name}"
            );
            n += 1;
        }

        // clusterers
        let cls: Vec<Box<dyn Clusterer>> = vec![
            Box::new(cluster::KMeans::new(3)),
            Box::new(cluster::MiniBatchKMeans::new(3)),
            Box::new(cluster::Dbscan::new(0.4, 4)),
            Box::new(cluster::Optics::new(5)),
            Box::new(cluster::Hdbscan::new(5)),
            Box::new(cluster::MeanShift::default()),
            Box::new(cluster::AgglomerativeClustering::new(3, "ward")),
            Box::new(cluster::SpectralClustering::new(3)),
            Box::new(cluster::Birch::new(0.5, Some(3))),
            Box::new(cluster::GaussianMixture::new(3)),
            Box::new(cluster::AffinityPropagation::default()),
        ];
        for mut c in cls {
            let name = c.name();
            c.fit_predict(&x).unwrap_or_else(|e| panic!("{name}: {e}"));
            let a =
                clusterer_to_artifact(c.as_ref()).unwrap_or_else(|e| panic!("{name}: save: {e}"));
            let l =
                clusterer_from_artifact(&bytes(&a)).unwrap_or_else(|e| panic!("{name}: load: {e}"));
            if let Ok(p) = c.predict(&x) {
                assert_eq!(p, l.predict(&x).unwrap(), "{name}");
            }
            assert_eq!(
                without_timestamp(clusterer_to_artifact(l.as_ref()).unwrap().to_bytes()),
                without_timestamp(a.to_bytes()),
                "{name}"
            );
            n += 1;
        }

        // standalone models (no trait object): generic Stateful helpers
        let mut iso = anomaly::IsolationForest::default();
        iso.fit(&x).unwrap();
        let a = save_stateful(&iso, "IsolationForest").unwrap();
        let l: anomaly::IsolationForest = load_stateful(&bytes(&a), "IsolationForest").unwrap();
        assert_eq!(iso.score_samples(&x).unwrap(), l.score_samples(&x).unwrap());
        assert!(load_stateful::<anomaly::IsolationForest>(&a, "KMeans").is_err());
        assert!(n >= 86, "covered {n} models");
    }
}
