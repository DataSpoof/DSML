//! ONNX export checks.
//!
//! * `export_then_import_round_trip` (always runs): every exportable model and transformer is
//!   exported, run by DSML's own ONNX interpreter, and compared with DSML's predictions.
//! * `export_models_for_onnxruntime`: when `DSML_INTEROP_DIR` is set, writes the exports plus
//!   inputs and DSML's own outputs, so `scripts/interop.py check-dsml` can run them in
//!   onnxruntime and compare.

use dsml::onnx::{export_onnx, export_transformer_onnx, SUPPORTED, SUPPORTED_TRANSFORMERS};
use dsml::serialization::onnx_runtime::{OTensor, OnnxModel};
use dsml_core::{Estimator, Matrix, ParamValue, Transformer};

fn f32_bytes(v: impl IntoIterator<Item = f64>) -> Vec<u8> {
    v.into_iter()
        .flat_map(|x| (x as f32).to_le_bytes())
        .collect()
}

/// One fitted model per export case: (tag, model).
fn fitted_models() -> Vec<(String, Box<dyn Estimator>)> {
    let (x, y) = dsml::data::datasets::make_classification(240, 5, 3, 3, 1.0, 7);
    let (xb, yb) = dsml::data::datasets::make_classification(240, 5, 3, 2, 1.0, 8);
    // positive targets so the log-link GLMs (Poisson, Gamma, Tweedie) apply
    let yr: Vec<f64> = x
        .rows_iter()
        .map(|r| (0.4 * r[0] - 0.2 * r[1] * r[2]).exp() + 0.1)
        .collect();
    let mut out = vec![];
    let mut variants: Vec<(String, &str, Vec<(&str, ParamValue)>)> = vec![];
    for &name in SUPPORTED {
        variants.push((name.to_string(), name, vec![]));
    }
    variants.push((
        "SGDClassifier_log".into(),
        "SGDClassifier",
        vec![("loss", ParamValue::Str("log_loss".into()))],
    ));
    for (tag, name, extra) in variants {
        for binary in [false, true] {
            let mut m: Box<dyn Estimator> = if name == "Pipeline" {
                use dsml::learn::{decomposition::PCA, pipeline::Pipeline, preprocessing};
                let inner =
                    dsml::make_estimator("LogisticRegression", &Default::default()).unwrap();
                Box::new(
                    Pipeline::new(inner)
                        .step("scale", Box::new(preprocessing::StandardScaler::default()))
                        .step("pca", Box::new(PCA::new(4)))
                        .step("minmax", Box::new(preprocessing::MinMaxScaler::default())),
                )
            } else if name == "TweedieRegressor" {
                Box::new(dsml::learn::linear::GlmRegressor::tweedie(1.5, 1.0))
            } else {
                dsml::make_estimator(name, &Default::default()).unwrap()
            };
            for (k, v) in [
                ("n_estimators", ParamValue::Int(10)),
                ("max_iter", ParamValue::Int(200)),
            ] {
                let _ = m.set_params(&[(k.to_string(), v)].into_iter().collect());
            }
            for (k, v) in &extra {
                m.set_params(&[(k.to_string(), v.clone())].into_iter().collect())
                    .unwrap();
            }
            if !m.is_classifier() && binary {
                continue;
            }
            let (xs, ys) = if !m.is_classifier() {
                (&x, &yr)
            } else if binary {
                (&xb, &yb)
            } else {
                (&x, &y)
            };
            m.fit(xs, ys).unwrap_or_else(|e| panic!("{tag}: {e}"));
            out.push((format!("{tag}{}", if binary { "_binary" } else { "" }), m));
        }
    }
    out
}

fn fitted_transformers() -> Vec<(String, Box<dyn Transformer>)> {
    use dsml::learn::{decomposition::PCA, preprocessing};
    let (x, _) = dsml::data::datasets::make_classification(240, 5, 3, 3, 1.0, 9);
    let mut pca_w = PCA::new(3);
    pca_w.whiten = true;
    let mut mm = preprocessing::MinMaxScaler::default();
    mm.clip = true;
    let mut ts: Vec<(String, Box<dyn Transformer>)> = vec![
        (
            "StandardScaler".into(),
            Box::new(preprocessing::StandardScaler::default()),
        ),
        ("MinMaxScaler_clip".into(), Box::new(mm)),
        (
            "MaxAbsScaler".into(),
            Box::new(preprocessing::MaxAbsScaler::default()),
        ),
        (
            "RobustScaler".into(),
            Box::new(preprocessing::RobustScaler::default()),
        ),
        ("PCA".into(), Box::new(PCA::new(3))),
        ("PCA_whiten".into(), Box::new(pca_w)),
    ];
    for (_, t) in ts.iter_mut() {
        t.fit(&x, None).unwrap();
    }
    assert_eq!(ts.len(), SUPPORTED_TRANSFORMERS.len() + 1);
    ts
}

fn test_input() -> Matrix {
    // rounded to float32 so DSML and ONNX runtimes see identical values
    Matrix::from_fn(50, 5, |i, j| {
        ((i as f64 * 0.37 + j as f64 * 1.3).sin() * 2.5) as f32 as f64
    })
}

fn max_rel(a: &[f64], b: &[f64]) -> f64 {
    let scale = a.iter().fold(1e-9, |m: f64, v| m.max(v.abs()));
    a.iter()
        .zip(b)
        .map(|(p, q)| (p - q).abs())
        .fold(0.0, f64::max)
        / scale
}

#[test]
fn export_then_import_round_trip() {
    let test = test_input();
    let xin: Vec<f32> = test.as_slice().iter().map(|&v| v as f32).collect();
    let run = |bytes: &[u8], tag: &str| {
        OnnxModel::from_bytes(bytes)
            .unwrap()
            .run(&[("X", OTensor::f32(vec![50, 5], &xin).unwrap())])
            .unwrap_or_else(|e| panic!("{tag}: {e}"))
    };
    let mut checked = 0;
    for (tag, m) in fitted_models() {
        let out = run(&export_onnx(m.as_ref()).unwrap(), &tag);
        let want = m.predict(&test).unwrap();
        if m.is_classifier() {
            if let Ok(p) = m.predict_proba(&test) {
                let got_p = &out["probabilities"].data;
                let perr = max_rel(p.as_slice(), got_p);
                assert!(perr < 1e-4, "{tag}: max |dp| {perr}");
            } else {
                assert!(out.contains_key("scores"), "{tag}");
            }
            let got: Vec<f64> = out["label"].data.clone();
            let want: Vec<f64> = want.iter().map(|&v| v as f32 as f64).collect();
            assert_eq!(got, want, "{tag}: labels");
        } else {
            let err = max_rel(&want, &out["variable"].data);
            assert!(err < 1e-4, "{tag}: rel err {err}");
        }
        checked += 1;
    }
    for (tag, t) in fitted_transformers() {
        let out = run(&export_transformer_onnx(t.as_ref()).unwrap(), &tag);
        let want = t.transform(&test).unwrap();
        assert_eq!(
            out["variable"].shape,
            vec![want.nrows(), want.ncols()],
            "{tag}"
        );
        let err = max_rel(want.as_slice(), &out["variable"].data);
        assert!(err < 1e-4, "{tag}: rel err {err}");
        checked += 1;
    }
    eprintln!("{checked} exports round-tripped through the ONNX interpreter");
}

#[test]
fn export_models_for_onnxruntime() {
    let Ok(dir) = std::env::var("DSML_INTEROP_DIR") else {
        return;
    };
    let dir = std::path::Path::new(&dir).join("onnx");
    std::fs::create_dir_all(&dir).unwrap();
    let test = test_input();
    std::fs::write(
        dir.join("X.f32"),
        f32_bytes(test.as_slice().iter().copied()),
    )
    .unwrap();
    let mut manifest = String::new();
    for (tag, m) in fitted_models() {
        std::fs::write(
            dir.join(format!("{tag}.onnx")),
            export_onnx(m.as_ref()).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.join(format!("{tag}.pred")),
            f32_bytes(m.predict(&test).unwrap()),
        )
        .unwrap();
        let kind = if m.is_classifier() {
            if let Ok(p) = m.predict_proba(&test) {
                std::fs::write(
                    dir.join(format!("{tag}.proba")),
                    f32_bytes(p.as_slice().iter().copied()),
                )
                .unwrap();
                "1"
            } else {
                "2" // label + scores, no probabilities
            }
        } else {
            "0"
        };
        manifest += &format!("{tag} {kind}\n");
    }
    for (tag, t) in fitted_transformers() {
        std::fs::write(
            dir.join(format!("{tag}.onnx")),
            export_transformer_onnx(t.as_ref()).unwrap(),
        )
        .unwrap();
        let z = t.transform(&test).unwrap();
        std::fs::write(
            dir.join(format!("{tag}.pred")),
            f32_bytes(z.as_slice().iter().copied()),
        )
        .unwrap();
        manifest += &format!("{tag} 3\n");
    }
    std::fs::write(dir.join("manifest.txt"), manifest).unwrap();
}
