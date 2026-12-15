//! Kafka streaming inference.
//!
//! [`run`] consumes JSON feature records (`{"id": "...", "features": {"col": 1.5, ...}}` or
//! `{"id": "...", "row": [1.5, ...]}`) from an input topic, scores them in micro-batches with a
//! DSML model, and publishes `{"id", "prediction", "model", "version"}` to an output topic.
//! Offsets are committed only after the predictions are delivered (at-least-once). Records
//! that fail to parse go to an optional dead-letter topic instead of stopping the stream.
//!
//! Security: pass `security.protocol=SASL_SSL` / `SSL` and the SASL or mTLS settings through
//! [`KafkaConfig::client`]; they go straight to librdkafka.

use dsml::backend::{MLBackend, RustBackend};
use dsml_core::{DsmlError, Matrix, Result};
use rdkafka::config::ClientConfig;
use rdkafka::consumer::{BaseConsumer, CommitMode, Consumer};
use rdkafka::message::Message;
use rdkafka::producer::{BaseRecord, Producer, ThreadedProducer};
use serde_json::{json, Value};
use std::time::Duration;

/// Settings for [`run`].
pub struct KafkaConfig {
    /// librdkafka settings (`bootstrap.servers`, `group.id`, security options, ...).
    pub client: Vec<(String, String)>,
    pub input_topic: String,
    pub output_topic: String,
    pub dead_letter_topic: Option<String>,
    pub batch: usize,
    pub model_name: String,
    pub model_version: u32,
}

/// One parsed input record.
#[derive(Debug, PartialEq)]
pub struct Record {
    pub id: String,
    pub row: Vec<f64>,
}

/// Parse a record; `features` gives the model's column order for the named form.
pub fn parse_record(payload: &[u8], features: Option<&[String]>) -> Result<Record> {
    let v: Value = serde_json::from_slice(payload)
        .map_err(|e| DsmlError::invalid(format!("not JSON: {e}")))?;
    let id = match &v["id"] {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        _ => return Err(DsmlError::invalid("record has no id")),
    };
    let num = |x: &Value| -> Result<f64> {
        match x {
            Value::Number(n) => n.as_f64().ok_or_else(|| DsmlError::invalid("bad number")),
            Value::Null => Ok(f64::NAN),
            _ => Err(DsmlError::invalid("feature values must be numbers")),
        }
    };
    let row = if let Some(arr) = v["row"].as_array() {
        arr.iter().map(num).collect::<Result<Vec<_>>>()?
    } else if let (Some(obj), Some(names)) = (v["features"].as_object(), features) {
        names
            .iter()
            .map(|n| {
                obj.get(n)
                    .ok_or_else(|| DsmlError::invalid(format!("missing feature '{n}'")))
                    .and_then(num)
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        return Err(DsmlError::invalid("record needs \"row\" or \"features\""));
    };
    Ok(Record { id, row })
}

/// Output payload for one prediction.
pub fn result_payload(id: &str, prediction: f64, model: &str, version: u32) -> String {
    json!({"id": id, "prediction": prediction, "model": model, "version": version}).to_string()
}

/// Consume, predict and produce until `stop` returns true.
pub fn run(model: &RustBackend, cfg: &KafkaConfig, stop: &dyn Fn() -> bool) -> Result<u64> {
    let kerr = |e: rdkafka::error::KafkaError| DsmlError::Io(format!("kafka: {e}"));
    let mut cc = ClientConfig::new();
    for (k, v) in &cfg.client {
        cc.set(k, v);
    }
    cc.set("enable.auto.commit", "false");
    let consumer: BaseConsumer = cc.create().map_err(kerr)?;
    consumer.subscribe(&[&cfg.input_topic]).map_err(kerr)?;
    let mut pc = ClientConfig::new();
    for (k, v) in cfg
        .client
        .iter()
        .filter(|(k, _)| !k.starts_with("group.") && k != "auto.offset.reset")
    {
        pc.set(k, v);
    }
    pc.set("enable.idempotence", "true");
    let producer: ThreadedProducer<_> = pc.create().map_err(kerr)?;
    let features = model.feature_names.clone();
    let mut done = 0u64;
    while !stop() {
        let mut batch: Vec<Record> = vec![];
        while batch.len() < cfg.batch.max(1) {
            match consumer.poll(Duration::from_millis(if batch.is_empty() {
                200
            } else {
                5
            })) {
                None => break,
                Some(Err(e)) => return Err(kerr(e)),
                Some(Ok(m)) => {
                    match parse_record(m.payload().unwrap_or(&[]), features.as_deref()) {
                        Ok(r) => batch.push(r),
                        Err(e) => {
                            if let Some(dl) = &cfg.dead_letter_topic {
                                let body = json!({"error": e.to_string(), "partition": m.partition(), "offset": m.offset()}).to_string();
                                let _ = producer.send(BaseRecord::<(), str>::to(dl).payload(&body));
                            }
                        }
                    }
                }
            }
        }
        if batch.is_empty() {
            continue;
        }
        let width = batch[0].row.len();
        let (good, bad): (Vec<Record>, Vec<Record>) =
            batch.into_iter().partition(|r| r.row.len() == width);
        let x = Matrix::from_rows(good.iter().map(|r| r.row.clone()).collect())?;
        let preds = model.predict(&x)?;
        for (r, p) in good.iter().zip(preds) {
            let body = result_payload(&r.id, p, &cfg.model_name, cfg.model_version);
            producer
                .send(BaseRecord::to(&cfg.output_topic).key(&r.id).payload(&body))
                .map_err(|(e, _)| kerr(e))?;
        }
        for r in bad {
            if let Some(dl) = &cfg.dead_letter_topic {
                let body =
                    json!({"id": r.id, "error": "row width differs from the batch"}).to_string();
                let _ = producer.send(BaseRecord::<str, str>::to(dl).key(&r.id).payload(&body));
            }
        }
        producer.flush(Duration::from_secs(30)).map_err(kerr)?;
        consumer
            .commit_consumer_state(CommitMode::Sync)
            .map_err(kerr)?;
        done += good.len() as u64;
    }
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_row_and_named_records_and_rejects_bad_ones() {
        let names = vec!["a".to_string(), "b".to_string()];
        assert_eq!(
            parse_record(br#"{"id": 7, "row": [1, 2.5]}"#, None).unwrap(),
            Record {
                id: "7".into(),
                row: vec![1.0, 2.5]
            }
        );
        let r = parse_record(
            br#"{"id": "x", "features": {"b": 2, "a": null}}"#,
            Some(&names),
        )
        .unwrap();
        assert!(r.row[0].is_nan() && r.row[1] == 2.0);
        assert!(parse_record(br#"{"id": "x", "features": {"a": 1}}"#, Some(&names)).is_err());
        assert!(parse_record(br#"{"row": [1]}"#, None).is_err());
        assert!(parse_record(b"not json", None).is_err());
        assert!(parse_record(br#"{"id": "x", "row": ["s"]}"#, None).is_err());
        assert_eq!(
            result_payload("x", 1.5, "m", 2),
            r#"{"id":"x","model":"m","prediction":1.5,"version":2}"#
        );
    }
}
