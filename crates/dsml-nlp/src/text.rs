//! Normalisation and tokenisation.

pub use dsml_learn::text::ENGLISH_STOP_WORDS;

/// Lowercase, collapse whitespace, and fold common Latin accents to ASCII.
pub fn normalize(s: &str) -> String {
    let folded: String = s
        .to_lowercase()
        .chars()
        .map(|c| match c {
            'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' => 'a',
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' => 'i',
            'ó' | 'ò' | 'ô' | 'ö' | 'õ' => 'o',
            'ú' | 'ù' | 'û' | 'ü' => 'u',
            'ç' => 'c',
            'ñ' => 'n',
            '\u{2019}' | '\u{2018}' => '\'',
            '\u{201c}' | '\u{201d}' => '"',
            c => c,
        })
        .collect::<String>();
    folded.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Word tokens: runs of alphanumerics (keeping internal apostrophes / hyphens) and
/// individual punctuation marks.
pub fn word_tokenize(s: &str) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = vec![];
    let mut cur = String::new();
    for (i, &c) in chars.iter().enumerate() {
        let joiner = (c == '\'' || c == '-')
            && !cur.is_empty()
            && chars
                .get(i + 1)
                .map(|n| n.is_alphanumeric())
                .unwrap_or(false);
        if c.is_alphanumeric() || joiner {
            cur.push(c);
        } else {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            if !c.is_whitespace() {
                out.push(c.to_string());
            }
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Lowercased word tokens without punctuation.
pub fn words(s: &str) -> Vec<String> {
    let mut out = vec![];
    for_each_word(s, |w| out.push(w.to_string()));
    out
}

/// Call `f` with each of the [`words`] of `s`, without a new string for each one if the text is
/// plain ASCII.
pub(crate) fn for_each_word(s: &str, mut f: impl FnMut(&str)) {
    if !s.is_ascii() {
        for t in word_tokenize(&normalize(s)) {
            if t.chars().any(|c| c.is_alphanumeric()) {
                f(&t);
            }
        }
        return;
    }
    let s = s.to_ascii_lowercase();
    let b = s.as_bytes();
    let in_word = |i: usize| b.get(i).is_some_and(|c| c.is_ascii_alphanumeric());
    let mut i = 0;
    while i < b.len() {
        if !in_word(i) {
            i += 1;
            continue;
        }
        let start = i;
        while in_word(i) || (matches!(b.get(i), Some(b'\'' | b'-')) && in_word(i + 1)) {
            i += 1;
        }
        f(&s[start..i]);
    }
}

const ABBREV: &[&str] = &[
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "inc", "ltd",
    "co",
];

/// Sentence splitter on `.`, `!`, `?` that respects common abbreviations and decimals.
pub fn sentences(s: &str) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = vec![];
    let mut start = 0;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '.' || c == '!' || c == '?' {
            let prev_word: String = chars[start..i]
                .iter()
                .collect::<String>()
                .split_whitespace()
                .last()
                .unwrap_or("")
                .to_lowercase();
            let next = chars.get(i + 1).copied();
            let decimal = c == '.' && next.map(|n| n.is_ascii_digit()).unwrap_or(false);
            let abbrev = c == '.' && ABBREV.contains(&prev_word.trim_end_matches('.'));
            if !decimal && !abbrev && next.map(|n| n.is_whitespace()).unwrap_or(true) {
                let mut j = i + 1;
                while j < chars.len() && (chars[j] == '"' || chars[j] == '\'' || chars[j] == ')') {
                    j += 1;
                }
                let sent: String = chars[start..j]
                    .iter()
                    .collect::<String>()
                    .trim()
                    .to_string();
                if !sent.is_empty() {
                    out.push(sent);
                }
                start = j;
                i = j;
                continue;
            }
        }
        i += 1;
    }
    let rest: String = chars[start..].iter().collect::<String>().trim().to_string();
    if !rest.is_empty() {
        out.push(rest);
    }
    out
}

pub fn remove_stopwords(tokens: &[String]) -> Vec<String> {
    tokens
        .iter()
        .filter(|t| !ENGLISH_STOP_WORDS.contains(&t.as_str()))
        .cloned()
        .collect()
}

pub fn ngrams(tokens: &[String], n: usize) -> Vec<String> {
    tokens.windows(n.max(1)).map(|w| w.join(" ")).collect()
}

pub fn char_ngrams(s: &str, n: usize) -> Vec<String> {
    let c: Vec<char> = s.chars().collect();
    c.windows(n.max(1)).map(|w| w.iter().collect()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ascii_words_match_the_general_rules() {
        let mut rng = dsml_core::Rng::new(5);
        let letters = b"aZ9'- .\t\n_\x0b\x1c\"";
        for _ in 0..3000 {
            let n = (rng.next_f64() * 14.0) as usize;
            let pick = |_| letters[(rng.next_f64() * letters.len() as f64) as usize] as char;
            let s: String = (0..n).map(pick).collect();
            let want: Vec<String> = word_tokenize(&normalize(&s))
                .into_iter()
                .filter(|t| t.chars().any(|c| c.is_alphanumeric()))
                .collect();
            assert_eq!(words(&s), want, "{s:?}");
        }
    }
    #[test]
    fn tokenisation() {
        assert_eq!(normalize("  Café   DÉJÀ vu "), "cafe deja vu");
        assert_eq!(
            word_tokenize("Don't stop, state-of-the-art!"),
            vec!["Don't", "stop", ",", "state-of-the-art", "!"]
        );
        let s = sentences("Dr. Smith paid $3.50 today. He left! Did she? Yes.");
        assert_eq!(
            s,
            vec![
                "Dr. Smith paid $3.50 today.",
                "He left!",
                "Did she?",
                "Yes."
            ]
        );
        assert_eq!(ngrams(&words("a b c"), 2), vec!["a b", "b c"]);
        assert_eq!(
            remove_stopwords(&words("the cat and the hat")),
            vec!["cat", "hat"]
        );
    }
}
