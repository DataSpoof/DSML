//! Domain models (LLM, time series, probabilistic, generative) persist through the same
//! declarative DSMF state format as the classical estimators.

use dsml::serialization::state_codec::{load_stateful, save_stateful};
use dsml::serialization::ModelArtifact;

fn reload<T: dsml::core::Stateful>(v: &T, ty: &str) -> T {
    let a = save_stateful(v, ty).expect("save");
    let bytes = a.to_bytes();
    let back: T =
        load_stateful(&ModelArtifact::from_bytes(&bytes).expect("parse"), ty).expect("load");
    // everything the file stores except its creation time, which differs when the clock ticks
    // over between the two saves
    let b = save_stateful(&back, ty).unwrap();
    assert_eq!(b.model_type, a.model_type);
    assert_eq!(b.schema_version, a.schema_version);
    assert_eq!(
        b.metadata.to_string_compact(),
        a.metadata.to_string_compact(),
        "{ty}: metadata changed"
    );
    assert!(b.tensors == a.tensors, "{ty}: tensors changed");
    assert_eq!(b.strings, a.strings, "{ty}: strings changed");
    back
}

#[test]
fn gpt_weights_roundtrip() {
    let gpt = dsml::llm::model::Gpt::new(dsml::llm::model::GptConfig::tiny(32), 7);
    let _ = reload(&gpt, "Gpt");
}

#[test]
fn arima_hmm_ngram_roundtrip() {
    let y: Vec<f64> = (0..120)
        .map(|t| 10.0 + 0.3 * t as f64 + (t as f64 * 0.7).sin())
        .collect();
    let ar = dsml::timeseries::arima::Arima::fit(&y, 1, 1, 0).unwrap();
    assert_eq!(reload(&ar, "Arima").forecast(5), ar.forecast(5));

    let hmm = dsml::probabilistic::hmm::Hmm::new(
        vec![0.6, 0.4],
        vec![vec![0.7, 0.3], vec![0.2, 0.8]],
        vec![vec![0.9, 0.1], vec![0.2, 0.8]],
    )
    .unwrap();
    let obs = [0usize, 1, 1, 0, 1];
    assert_eq!(
        reload(&hmm, "Hmm").log_likelihood(&obs).unwrap(),
        hmm.log_likelihood(&obs).unwrap()
    );

    let mut lm = dsml::generative::ngram::NGramLm::new(2);
    let s: Vec<Vec<String>> = vec![
        "the cat sat".split(' ').map(String::from).collect(),
        "the dog sat".split(' ').map(String::from).collect(),
    ];
    lm.fit(&s);
    let back = reload(&lm, "NGramLm");
    assert_eq!(back.perplexity(&s), lm.perplexity(&s));
    // a tampered type name is rejected
    assert!(load_stateful::<dsml::timeseries::arima::Arima>(
        &save_stateful(&lm, "NGramLm").unwrap(),
        "Arima"
    )
    .is_err());
}
