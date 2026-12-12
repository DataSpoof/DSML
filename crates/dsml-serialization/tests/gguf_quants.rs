//! Every quantised ggml block type, dequantised by DSML and by gguf-py (`scripts/gguf_ref.py`).
//! Run with `DSML_GGUF_DIR=<dir>`; without the variable this test does nothing.

use dsml_core::Json;

#[test]
fn every_quant_type_matches_gguf_py() {
    let Ok(dir) = std::env::var("DSML_GGUF_DIR") else {
        eprintln!("DSML_GGUF_DIR not set; skipping");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let g = dsml_serialization::gguf::read_gguf_file(dir.join("quants.gguf")).unwrap();
    let exp = Json::parse(&std::fs::read_to_string(dir.join("quants.json")).unwrap()).unwrap();
    let names: Vec<String> = exp.as_object().unwrap().keys().cloned().collect();
    assert!(names.len() >= 20, "only {} types", names.len());
    for name in names {
        let want = exp.req_vec_f64(&name).unwrap();
        let t = g
            .tensors
            .get(&name)
            .unwrap_or_else(|| panic!("tensor {name} missing"));
        assert_eq!(t.data.len(), want.len(), "{name}: length");
        assert_eq!(t.shape[0], 3, "{name}: rows");
        let mut worst = 0f64;
        for (i, (&g, &w)) in t.data.iter().zip(&want).enumerate() {
            let err = (g as f64 - w).abs() / (1.0 + w.abs());
            assert!(err < 1e-5, "{name}[{i}]: dsml {g}, gguf-py {w}");
            worst = worst.max(err);
        }
        eprintln!(
            "{name}: {} values, max relative error {worst:.2e}",
            want.len()
        );
    }
}
