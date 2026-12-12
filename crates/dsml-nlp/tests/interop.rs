//! Hugging Face `tokenizers` interop (see `scripts/interop.py`): the reference library trains
//! byte-level BPE, BERT WordPiece and Unigram tokenizers, saves `tokenizer.json` files and the ids it
//! produces; DSML must produce identical ids. Runs only when `DSML_INTEROP_REF_DIR` is set.

use dsml_core::Json;
use dsml_nlp::hf_tokenizer::HfTokenizer;

#[test]
fn matches_reference_tokenizers() {
    let Ok(dir) = std::env::var("DSML_INTEROP_REF_DIR") else {
        return;
    };
    let dir = std::path::Path::new(&dir);
    let exp =
        Json::parse(&std::fs::read_to_string(dir.join("tok_expected.json")).unwrap()).unwrap();
    let samples: Vec<String> = exp
        .get("samples")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect();
    for (name, ids) in exp.get("ids").unwrap().as_object().unwrap() {
        let tok = HfTokenizer::from_file(dir.join(format!("tok_{name}.json")))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        for (s, want) in samples.iter().zip(ids.as_array().unwrap()) {
            let want: Vec<u32> = want
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as u32)
                .collect();
            assert_eq!(tok.encode(s, true).unwrap(), want, "{name} on {s:?}");
        }
    }
}
