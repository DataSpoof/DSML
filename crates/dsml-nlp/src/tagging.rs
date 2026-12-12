//! Averaged-perceptron sequence tagger (Collins 2002) with greedy left-to-right decoding.
//! Works for POS tagging, chunking or BIO-encoded named-entity recognition.

use std::collections::HashMap;

#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct PerceptronTagger {
    pub tags: Vec<String>,
    weights: HashMap<String, Vec<f32>>,
    totals: HashMap<String, Vec<f32>>,
    stamps: HashMap<String, Vec<usize>>,
    step: usize,
}

fn features(words: &[String], i: usize, prev: &str, prev2: &str) -> Vec<String> {
    let w = &words[i];
    let lw = w.to_lowercase();
    let suf3: String = lw
        .chars()
        .rev()
        .take(3)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let pre1: String = lw.chars().take(1).collect();
    let get = |j: isize| -> String {
        if j < 0 || j as usize >= words.len() {
            "<s>".into()
        } else {
            words[j as usize].to_lowercase()
        }
    };
    let shape: String = w
        .chars()
        .map(|c| {
            if c.is_uppercase() {
                'X'
            } else if c.is_lowercase() {
                'x'
            } else if c.is_ascii_digit() {
                'd'
            } else {
                c
            }
        })
        .collect();
    let i = i as isize;
    vec![
        "bias".into(),
        format!("w={lw}"),
        format!("suf3={suf3}"),
        format!("pre1={pre1}"),
        format!("shape={}", shape.chars().take(4).collect::<String>()),
        format!(
            "cap={}",
            w.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
        ),
        format!("p={prev}"),
        format!("p2={prev}|{prev2}"),
        format!("p+w={prev}|{lw}"),
        format!("w-1={}", get(i - 1)),
        format!("w+1={}", get(i + 1)),
        format!("w-2={}", get(i - 2)),
        format!("w+2={}", get(i + 2)),
    ]
}

impl PerceptronTagger {
    fn tag_id(&mut self, t: &str) -> usize {
        match self.tags.iter().position(|x| x == t) {
            Some(i) => i,
            None => {
                self.tags.push(t.into());
                for v in self.weights.values_mut().chain(self.totals.values_mut()) {
                    v.push(0.0);
                }
                for v in self.stamps.values_mut() {
                    v.push(0);
                }
                self.tags.len() - 1
            }
        }
    }
    fn predict_feats(&self, feats: &[String]) -> usize {
        let mut scores = vec![0.0f32; self.tags.len()];
        for f in feats {
            if let Some(w) = self.weights.get(f) {
                scores.iter_mut().zip(w).for_each(|(s, v)| *s += v);
            }
        }
        scores
            .iter()
            .enumerate()
            .fold(
                (0, f32::NEG_INFINITY),
                |b, (i, v)| if *v > b.1 { (i, *v) } else { b },
            )
            .0
    }
    fn update(&mut self, truth: usize, guess: usize, feats: &[String]) {
        self.step += 1;
        if truth == guess {
            return;
        }
        let k = self.tags.len();
        for f in feats {
            let w = self
                .weights
                .entry(f.clone())
                .or_insert_with(|| vec![0.0; k]);
            let tot = self.totals.entry(f.clone()).or_insert_with(|| vec![0.0; k]);
            let st = self.stamps.entry(f.clone()).or_insert_with(|| vec![0; k]);
            for (c, delta) in [(truth, 1.0), (guess, -1.0)] {
                tot[c] += (self.step - st[c]) as f32 * w[c];
                st[c] = self.step;
                w[c] += delta;
            }
        }
    }
    /// Train on (words, tags) sentences for `epochs` passes (deterministic shuffle).
    pub fn train(&mut self, data: &[(Vec<String>, Vec<String>)], epochs: usize, seed: u64) {
        for (_, t) in data {
            for x in t {
                self.tag_id(x);
            }
        }
        let mut rng = dsml_core::Rng::new(seed);
        let mut order: Vec<usize> = (0..data.len()).collect();
        for _ in 0..epochs {
            rng.shuffle(&mut order);
            for &si in &order {
                let (ws, ts) = &data[si];
                let (mut p, mut p2) = ("<s>".to_string(), "<s>".to_string());
                for i in 0..ws.len() {
                    let f = features(ws, i, &p, &p2);
                    let g = self.predict_feats(&f);
                    let truth = self
                        .tags
                        .iter()
                        .position(|x| *x == ts[i])
                        .expect("registered");
                    self.update(truth, g, &f);
                    p2 = p;
                    p = ts[i].clone();
                }
            }
        }
        // average
        let step = self.step;
        for (f, w) in self.weights.iter_mut() {
            let tot = &self.totals[f];
            let st = &self.stamps[f];
            for c in 0..w.len() {
                let t = tot[c] + (step - st[c]) as f32 * w[c];
                w[c] = t / step.max(1) as f32;
            }
        }
    }
    pub fn tag(&self, words: &[String]) -> Vec<String> {
        let (mut p, mut p2) = ("<s>".to_string(), "<s>".to_string());
        let mut out = vec![];
        for i in 0..words.len() {
            let t = self.tags[self.predict_feats(&features(words, i, &p, &p2))].clone();
            p2 = p;
            p = t.clone();
            out.push(t);
        }
        out
    }
}

/// Group BIO tags into (entity type, start, end-exclusive) spans.
pub fn bio_spans(tags: &[String]) -> Vec<(String, usize, usize)> {
    let mut out = vec![];
    let mut cur: Option<(String, usize)> = None;
    for (i, t) in tags.iter().enumerate() {
        let (kind, ty) = t
            .split_once('-')
            .map(|(a, b)| (a, b.to_string()))
            .unwrap_or((t.as_str(), String::new()));
        let continues = kind == "I" && cur.as_ref().map(|c| c.0 == ty).unwrap_or(false);
        if !continues {
            if let Some((ty0, s)) = cur.take() {
                out.push((ty0, s, i));
            }
            if kind == "B" || kind == "I" {
                cur = Some((ty, i));
            }
        }
    }
    if let Some((ty0, s)) = cur {
        out.push((ty0, s, tags.len()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sent(s: &str) -> (Vec<String>, Vec<String>) {
        s.split(' ')
            .map(|p| {
                let (w, t) = p.split_once('/').unwrap();
                (w.to_string(), t.to_string())
            })
            .unzip()
    }
    #[test]
    fn learns_simple_pos_and_ner() {
        let train: Vec<_> = [
            "the/DT dog/NN runs/VBZ fast/RB",
            "a/DT cat/NN sleeps/VBZ quietly/RB",
            "the/DT bird/NN sings/VBZ loudly/RB",
            "a/DT dog/NN eats/VBZ slowly/RB",
            "the/DT cat/NN runs/VBZ quickly/RB",
            "a/DT horse/NN jumps/VBZ high/RB",
        ]
        .iter()
        .map(|s| sent(s))
        .collect();
        let mut t = PerceptronTagger::default();
        t.train(&train, 10, 0);
        let ws: Vec<String> = "the horse sleeps fast"
            .split(' ')
            .map(String::from)
            .collect();
        assert_eq!(t.tag(&ws), vec!["DT", "NN", "VBZ", "RB"]);
        let ner: Vec<_> = [
            "John/B-PER Smith/I-PER visited/O Paris/B-LOC",
            "Mary/B-PER went/O to/O London/B-LOC",
            "Alice/B-PER Brown/I-PER likes/O Berlin/B-LOC",
            "Bob/B-PER saw/O Rome/B-LOC",
        ]
        .iter()
        .map(|s| sent(s))
        .collect();
        let mut n = PerceptronTagger::default();
        n.train(&ner, 20, 0);
        let tags = n.tag(
            &"Mary Smith visited Rome"
                .split(' ')
                .map(String::from)
                .collect::<Vec<_>>(),
        );
        let spans = bio_spans(&tags);
        assert!(spans.iter().any(|s| s.0 == "LOC" && s.1 == 3), "{tags:?}");
        assert_eq!(
            bio_spans(&["B-PER".into(), "I-PER".into(), "O".into(), "B-LOC".into()]),
            vec![("PER".into(), 0, 2), ("LOC".into(), 3, 4)]
        );
    }
}
