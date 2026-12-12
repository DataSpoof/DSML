//! End-to-end tests of the `dsml` binary: signed fit → verified predict, tamper detection,
//! ONNX export and argument validation.

use std::path::{Path, PathBuf};
use std::process::Command;

fn dsml() -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_dsml"));
    for v in [
        "DSML_ED25519_SEED_FILE",
        "DSML_ED25519_PUBLIC",
        "DSML_SIGNING_KEY",
        "DSML_KEY_ID",
    ] {
        c.env_remove(v);
    }
    c
}

fn run(c: &mut Command) -> (bool, String) {
    let out = c.output().expect("run dsml");
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

fn workdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("dsml_cli_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_data(d: &Path) {
    let mut rng = dsml_core::Rng::new(0);
    let mut train = String::from("a,b,c,label\n");
    for _ in 0..300 {
        let (a, b, c) = (rng.normal(), rng.normal(), rng.normal());
        train += &format!("{a},{b},{c},{}\n", u8::from(a + 0.5 * b - c > 0.0));
    }
    std::fs::write(d.join("train.csv"), train).unwrap();
    std::fs::write(d.join("new.csv"), "a,b,c\n1.0,0.0,0.0\n-1.0,0.0,0.0\n").unwrap();
}

#[test]
fn signed_fit_verified_predict_and_tamper_detection() {
    let d = workdir("sign");
    write_data(&d);
    let seed = d.join("pub.seed");
    let (ok, out) = run(dsml().args(["keygen", "--out"]).arg(&seed));
    assert!(ok, "{out}");
    let (ok, out) = run(dsml()
        .env("DSML_ED25519_SEED_FILE", &seed)
        .args(["fit", "--model", "LogisticRegression", "--train"])
        .arg(d.join("train.csv"))
        .args(["--target", "label", "--out"])
        .arg(d.join("m.dsmf"))
        .arg("--sign"));
    assert!(ok && out.contains("\"signed\":true"), "{out}");
    let predict = |env: bool| {
        let mut c = dsml();
        if env {
            c.env("DSML_ED25519_SEED_FILE", &seed);
        }
        c.args(["predict", "--artifact"])
            .arg(d.join("m.dsmf"))
            .arg("--data")
            .arg(d.join("new.csv"))
            .arg("--verify");
        run(&mut c)
    };
    let (ok, out) = predict(true);
    assert!(ok && out.contains("\"predictions\":[1,0]"), "{out}");
    // verifying without a key is an error, not a silent skip
    let (ok, _) = predict(false);
    assert!(!ok);
    // a tampered artifact fails verification
    let path = d.join("m.dsmf");
    let mut bytes = std::fs::read(&path).unwrap();
    let n = bytes.len();
    bytes[n / 2] ^= 1;
    std::fs::write(&path, bytes).unwrap();
    let (ok, out) = predict(true);
    assert!(!ok, "tampered artifact was accepted: {out}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn boolean_flags_reject_values() {
    let d = workdir("flags");
    write_data(&d);
    let (ok, out) = run(dsml()
        .args(["fit", "--model", "LogisticRegression", "--train"])
        .arg(d.join("train.csv"))
        .args(["--target", "label", "--out"])
        .arg(d.join("m.dsmf")));
    assert!(ok, "{out}");
    // `--verify key.seed` must not be read as `verify = key.seed` (which skipped verification)
    let (ok, out) = run(dsml()
        .args(["predict", "--artifact"])
        .arg(d.join("m.dsmf"))
        .arg("--data")
        .arg(d.join("new.csv"))
        .args(["--verify", "key.seed"]));
    assert!(!ok && out.contains("takes no value"), "{out}");
    let (ok, out) = run(dsml()
        .args(["fit", "--model", "LogisticRegression", "--train"])
        .arg(d.join("train.csv"))
        .args(["--target", "label", "--out"])
        .arg(d.join("m2.dsmf"))
        .args(["--sign", "key.seed"]));
    assert!(!ok && out.contains("takes no value"), "{out}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn export_onnx_and_reimport() {
    let d = workdir("onnx");
    write_data(&d);
    let (ok, out) = run(dsml()
        .args([
            "fit",
            "--model",
            "RandomForestClassifier",
            "--params",
            r#"{"n_estimators":5}"#,
            "--train",
        ])
        .arg(d.join("train.csv"))
        .args(["--target", "label", "--out"])
        .arg(d.join("rf.dsmf")));
    assert!(ok, "{out}");
    let (ok, out) = run(dsml()
        .args(["export-onnx", "--artifact"])
        .arg(d.join("rf.dsmf"))
        .arg("--out")
        .arg(d.join("rf.onnx")));
    assert!(ok, "{out}");
    let m = dsml_serialization::onnx_runtime::OnnxModel::from_file(d.join("rf.onnx")).unwrap();
    assert!(!m.outputs.is_empty());
    let _ = std::fs::remove_dir_all(&d);
}
