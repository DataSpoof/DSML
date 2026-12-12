//! Text classification: TF-IDF features + a DSML linear model (logistic regression by default).

use dsml_core::{Estimator, Result};
use dsml_learn::linear::LogisticRegression;
use dsml_learn::text::TfidfVectorizer;

#[derive(Clone, dsml_derive::State)]
pub struct TextClassifier {
    pub vectorizer: TfidfVectorizer,
    pub model: Box<dyn Estimator>,
    pub labels: Vec<String>,
}
impl Default for TextClassifier {
    fn default() -> Self {
        let mut v = TfidfVectorizer::new();
        v.counter.ngram_range = (1, 2);
        v.sublinear_tf = true;
        TextClassifier {
            vectorizer: v,
            model: Box::new(LogisticRegression::new().with_c(10.0)),
            labels: vec![],
        }
    }
}
impl TextClassifier {
    pub fn fit(&mut self, docs: &[String], labels: &[String]) -> Result<()> {
        let mut uniq = labels.to_vec();
        uniq.sort();
        uniq.dedup();
        self.labels = uniq;
        let y: Vec<f64> = labels
            .iter()
            .map(|l| self.labels.binary_search(l).expect("seen") as f64)
            .collect();
        let x = self.vectorizer.fit_transform(docs)?;
        self.model.fit(&x, &y)
    }
    pub fn predict(&self, docs: &[String]) -> Result<Vec<String>> {
        let x = self.vectorizer.transform(docs)?;
        Ok(self
            .model
            .predict(&x)?
            .into_iter()
            .map(|c| self.labels[c as usize].clone())
            .collect())
    }
    /// (label, probability) per document, sorted by probability.
    pub fn predict_proba(&self, docs: &[String]) -> Result<Vec<Vec<(String, f64)>>> {
        let x = self.vectorizer.transform(docs)?;
        let p = self.model.predict_proba(&x)?;
        Ok((0..p.nrows())
            .map(|r| {
                let mut v: Vec<(String, f64)> = self
                    .model
                    .classes()
                    .iter()
                    .enumerate()
                    .map(|(j, c)| (self.labels[*c as usize].clone(), p.get(r, j)))
                    .collect();
                v.sort_by(|a, b| b.1.partial_cmp(&a.1).expect("finite"));
                v
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn spam_vs_ham() {
        let spam = [
            "win a free prize now",
            "free money click here",
            "claim your free reward today",
            "cheap loans win cash now",
            "you won a free iphone click",
        ];
        let ham = [
            "meeting moved to monday",
            "please review the attached report",
            "lunch with the team tomorrow",
            "the project deadline is friday",
            "can you send the slides",
        ];
        let docs: Vec<String> = spam
            .iter()
            .chain(ham.iter())
            .map(|s| s.to_string())
            .collect();
        let labels: Vec<String> = (0..10)
            .map(|i| if i < 5 { "spam" } else { "ham" }.to_string())
            .collect();
        let mut c = TextClassifier::default();
        c.fit(&docs, &labels).unwrap();
        let p = c
            .predict(&[
                "free cash prize".to_string(),
                "send the report monday".to_string(),
            ])
            .unwrap();
        assert_eq!(p, vec!["spam", "ham"]);
        assert_eq!(
            c.predict_proba(&["free prize".to_string()]).unwrap()[0][0].0,
            "spam"
        );
    }
}
