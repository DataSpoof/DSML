//! GGUF interop with llama.cpp's Python `gguf` package (see `scripts/interop.py`).
//! `DSML_INTEROP_DIR`: write `dsml.gguf`. `DSML_INTEROP_REF_DIR`: read `ref.gguf`.
//! Without the variables these tests do nothing.

use dsml_serialization::gguf::{read_gguf_file, write_gguf, GgmlType, GgufValue};
use std::collections::BTreeMap;

fn weights() -> Vec<f32> {
    (0..4 * 64).map(|i| ((i as f32) * 0.37).sin()).collect()
}

#[test]
fn export_for_python_gguf() {
    let Ok(dir) = std::env::var("DSML_INTEROP_DIR") else {
        return;
    };
    let mut md = BTreeMap::new();
    md.insert(
        "general.architecture".to_string(),
        GgufValue::Str("dsml-test".into()),
    );
    md.insert("dsml.answer".to_string(), GgufValue::U32(42));
    let mut t = BTreeMap::new();
    t.insert("w_f32".to_string(), (vec![4, 64], weights(), GgmlType::F32));
    t.insert(
        "w_q8_0".to_string(),
        (vec![4, 64], weights(), GgmlType::Q8_0),
    );
    t.insert(
        "w_q4_0".to_string(),
        (vec![4, 64], weights(), GgmlType::Q4_0),
    );
    std::fs::write(
        std::path::Path::new(&dir).join("dsml.gguf"),
        write_gguf(&md, &t).unwrap(),
    )
    .unwrap();
}

#[test]
fn import_python_gguf() {
    let Ok(dir) = std::env::var("DSML_INTEROP_REF_DIR") else {
        return;
    };
    let g = read_gguf_file(std::path::Path::new(&dir).join("ref.gguf")).unwrap();
    assert_eq!(
        g.metadata["general.architecture"].as_str(),
        Some("ref-test")
    );
    assert_eq!(g.metadata["ref.count"].as_f64(), Some(7.0));
    let w = weights();
    // F32 tensors are copied bit for bit, but the expected values come from Rust's `f32::sin`
    // while the file holds numpy's vectorised float32 `sin`, which may differ by one ulp.
    for (name, tol) in [("w_f32", 1.2e-7f32), ("w_f16", 1e-3), ("w_q8_0", 0.01)] {
        let t = &g.tensors[name];
        assert_eq!(t.shape, vec![4, 64], "{name}");
        let err = w
            .iter()
            .zip(&t.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(err <= tol, "{name}: {err}");
    }
}

/// Reads a checkpoint written by `torch.save` (see `scripts/interop.py`).
#[test]
fn import_torch_checkpoint() {
    let Ok(dir) = std::env::var("DSML_INTEROP_REF_DIR") else {
        return;
    };
    for file in ["ref.pt", "ref_legacy.pt"] {
        let path = std::path::Path::new(&dir).join(file);
        if file == "ref_legacy.pt" && !path.exists() {
            continue; // reference directory written before legacy files were added
        }
        check_torch(&dsml_serialization::torch::load_torch_file(path).unwrap());
    }
}

fn check_torch(t: &std::collections::BTreeMap<String, dsml_serialization::safetensors::Tensor>) {
    let w = &t["layer.weight"];
    assert_eq!(w.shape, vec![4, 3]);
    // transpose of arange(12).reshape(3, 4)
    let want: Vec<f32> = (0..4)
        .flat_map(|r| (0..3).map(move |c| (c * 4 + r) as f32))
        .collect();
    assert_eq!(w.data, want);
    assert_eq!(t["layer.bias"].data, vec![0.5, -1.5, 2.0]);
    assert_eq!(t["half"].data, vec![1.0, 2.5]);
    assert_eq!(t["nested.ids"].data, vec![3.0, -4.0]);
}
