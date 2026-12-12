//! Classical ML in the scikit-learn style: pipeline, cross-validation, persistence.
//! Run: `cargo run --release -p dsml --example quickstart`

use dsml::learn::ensemble::RandomForestClassifier;
use dsml::learn::preprocessing::StandardScaler;
use dsml::prelude::*;
use dsml::security::Signer;

fn main() -> Result<()> {
    let (x, y) = dsml::data::datasets::make_classification(1000, 10, 6, 3, 1.2, 42);
    let split = train_test_split(&x, &y, 0.25, true, Some(0))?;

    // pipeline: scaler -> model, hyper-parameters addressed as step__param
    let mut pipe = Pipeline::new(Box::new(RandomForestClassifier::default()))
        .step("scale", Box::new(StandardScaler::new()));
    pipe.set_params(&params! { "model__n_estimators" => 100usize })?;
    let cv = cross_val_score(&pipe, &split.x_train, &split.y_train, 5, "accuracy")?;
    println!("5-fold CV accuracy: {:.3} ± {:.3}", mean(&cv), std(&cv));

    pipe.fit(&split.x_train, &split.y_train)?;
    println!(
        "held-out accuracy:  {:.3}",
        pipe.score(&split.x_test, &split.y_test)?
    );

    // signed, declarative model artifact (no pickle-style code execution on load)
    let mut rf = RandomForestClassifier::default();
    rf.fit(&split.x_train, &split.y_train)?;
    let signer = Signer::new("example-key", b"an-example-signing-key-of-32-bytes!!")?;
    let path = std::env::temp_dir().join("dsml_quickstart.dsmf");
    rf.save_signed(&path, &signer)?;
    let restored = RandomForestClassifier::load_verified(&path, &signer)?;
    assert_eq!(restored.predict(&split.x_test)?, rf.predict(&split.x_test)?);
    println!("signed artifact round-trip OK: {}", path.display());
    Ok(())
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}
fn std(v: &[f64]) -> f64 {
    let m = mean(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
}
