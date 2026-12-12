//! Lexicon-based sentiment with negation, intensifiers and "but" contrast handling.
//! A transparent baseline; for domain-specific accuracy train [`crate::classify::TextClassifier`].

use crate::text::words;

const POS: &[(&str, f64)] = &[
    ("good", 1.9),
    ("great", 3.1),
    ("excellent", 3.2),
    ("amazing", 2.8),
    ("love", 3.2),
    ("like", 1.5),
    ("happy", 2.7),
    ("nice", 1.8),
    ("best", 3.2),
    ("wonderful", 2.7),
    ("awesome", 3.1),
    ("fantastic", 2.6),
    ("enjoy", 2.2),
    ("perfect", 2.7),
    ("fast", 1.1),
    ("easy", 1.9),
    ("helpful", 1.9),
    ("recommend", 1.5),
    ("beautiful", 2.9),
    ("fun", 2.3),
    ("pleased", 1.9),
    ("reliable", 1.6),
    ("clean", 1.7),
    ("satisfied", 1.8),
];
const NEG: &[(&str, f64)] = &[
    ("bad", -2.5),
    ("terrible", -2.1),
    ("awful", -2.0),
    ("hate", -2.7),
    ("worst", -3.1),
    ("poor", -2.1),
    ("sad", -2.1),
    ("horrible", -2.5),
    ("boring", -1.3),
    ("slow", -1.0),
    ("broken", -1.8),
    ("disappointing", -2.2),
    ("disappointed", -2.1),
    ("angry", -2.3),
    ("ugly", -2.3),
    ("useless", -1.8),
    ("waste", -1.8),
    ("problem", -1.7),
    ("difficult", -1.5),
    ("buggy", -1.8),
    ("crash", -1.9),
    ("refund", -1.0),
    ("annoying", -1.7),
    ("dirty", -1.9),
];
const NEGATIONS: &[&str] = &[
    "not", "no", "never", "dont", "don't", "isnt", "isn't", "wasnt", "wasn't", "cannot", "can't",
    "didnt", "didn't", "nothing", "hardly", "without",
];
const BOOST: &[(&str, f64)] = &[
    ("very", 0.293),
    ("really", 0.293),
    ("extremely", 0.293),
    ("so", 0.293),
    ("incredibly", 0.293),
    ("absolutely", 0.293),
    ("slightly", -0.293),
    ("somewhat", -0.293),
    ("barely", -0.293),
];

#[derive(Clone, Debug, PartialEq)]
pub struct Sentiment {
    /// Normalised score in [−1, 1].
    pub compound: f64,
    pub label: &'static str,
}

pub fn polarity(text: &str) -> Sentiment {
    let toks = words(text);
    let mut scores = vec![];
    let mut but_at = None;
    for (i, t) in toks.iter().enumerate() {
        if t == "but" {
            but_at = Some(scores.len());
        }
        let base = POS.iter().chain(NEG).find(|(w, _)| w == t).map(|p| p.1);
        if let Some(mut v) = base {
            for back in 1..=3 {
                if i < back {
                    break;
                }
                let prev = toks[i - back].as_str();
                if let Some((_, b)) = BOOST.iter().find(|(w, _)| *w == prev) {
                    v += b * v.signum() * if back == 1 { 1.0 } else { 0.95 };
                }
                if NEGATIONS.contains(&prev) {
                    v *= -0.74;
                }
            }
            scores.push(v);
        }
    }
    if let Some(b) = but_at {
        for (i, s) in scores.iter_mut().enumerate() {
            *s *= if i < b { 0.5 } else { 1.5 };
        }
    }
    let excl = text.matches('!').count().min(4) as f64 * 0.292;
    let mut sum: f64 = scores.iter().sum();
    sum += sum.signum() * excl;
    let compound = sum / (sum * sum + 15.0).sqrt();
    let label = if compound >= 0.05 {
        "positive"
    } else if compound <= -0.05 {
        "negative"
    } else {
        "neutral"
    };
    Sentiment { compound, label }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn polarity_rules() {
        assert_eq!(polarity("This product is really great!").label, "positive");
        assert_eq!(polarity("This is not good").label, "negative");
        assert_eq!(
            polarity("The food was bad but the service was excellent").label,
            "positive"
        );
        assert_eq!(polarity("The table is brown").label, "neutral");
        assert!(polarity("very good").compound > polarity("good").compound);
    }
}
