//! The Porter stemming algorithm (M.F. Porter, 1980), ASCII lowercase words.

fn is_cons(w: &[u8], i: usize) -> bool {
    match w[i] {
        b'a' | b'e' | b'i' | b'o' | b'u' => false,
        b'y' => i == 0 || !is_cons(w, i - 1),
        _ => true,
    }
}

/// m() — number of VC sequences in w[..len].
fn measure(w: &[u8], len: usize) -> usize {
    let mut n = 0;
    let mut i = 0;
    while i < len && is_cons(w, i) {
        i += 1;
    }
    loop {
        while i < len && !is_cons(w, i) {
            i += 1;
        }
        if i >= len {
            return n;
        }
        while i < len && is_cons(w, i) {
            i += 1;
        }
        n += 1;
    }
}

fn has_vowel(w: &[u8], len: usize) -> bool {
    (0..len).any(|i| !is_cons(w, i))
}

fn double_cons(w: &[u8], len: usize) -> bool {
    len >= 2 && w[len - 1] == w[len - 2] && is_cons(w, len - 1)
}

/// cvc(i): consonant-vowel-consonant ending, last not w, x, y.
fn cvc(w: &[u8], len: usize) -> bool {
    len >= 3
        && is_cons(w, len - 1)
        && !is_cons(w, len - 2)
        && is_cons(w, len - 3)
        && !matches!(w[len - 1], b'w' | b'x' | b'y')
}

fn ends(w: &[u8], s: &str) -> bool {
    w.ends_with(s.as_bytes())
}

/// Replace suffix `s` by `r` if the stem's measure satisfies `cond`.
fn rule(w: &mut Vec<u8>, s: &str, r: &str, cond: impl Fn(&[u8], usize) -> bool) -> bool {
    if ends(w, s) {
        let stem = w.len() - s.len();
        if cond(w, stem) {
            w.truncate(stem);
            w.extend_from_slice(r.as_bytes());
        }
        return true;
    }
    false
}

/// Stem a single lowercase word. Non-ASCII or very short words are returned unchanged.
pub fn porter_stem(word: &str) -> String {
    if word.len() <= 2 || !word.is_ascii() {
        return word.to_string();
    }
    let mut w = word.as_bytes().to_vec();
    // Step 1a
    if ends(&w, "sses") || ends(&w, "ies") {
        w.truncate(w.len() - 2);
    } else if ends(&w, "ss") {
    } else if ends(&w, "s") {
        w.pop();
    }
    // Step 1b
    let mut extra = false;
    if ends(&w, "eed") {
        if measure(&w, w.len() - 3) > 0 {
            w.pop();
        }
    } else if ends(&w, "ed") && has_vowel(&w, w.len() - 2) {
        w.truncate(w.len() - 2);
        extra = true;
    } else if ends(&w, "ing") && has_vowel(&w, w.len() - 3) {
        w.truncate(w.len() - 3);
        extra = true;
    }
    if extra {
        if ends(&w, "at") || ends(&w, "bl") || ends(&w, "iz") {
            w.push(b'e');
        } else if double_cons(&w, w.len()) && !matches!(w[w.len() - 1], b'l' | b's' | b'z') {
            w.pop();
        } else if measure(&w, w.len()) == 1 && cvc(&w, w.len()) {
            w.push(b'e');
        }
    }
    // Step 1c
    if ends(&w, "y") && has_vowel(&w, w.len() - 1) {
        let l = w.len();
        w[l - 1] = b'i';
    }
    let m0 = |w: &[u8], l: usize| measure(w, l) > 0;
    // Step 2
    for (s, r) in [
        ("ational", "ate"),
        ("tional", "tion"),
        ("enci", "ence"),
        ("anci", "ance"),
        ("izer", "ize"),
        ("bli", "ble"),
        ("alli", "al"),
        ("entli", "ent"),
        ("eli", "e"),
        ("ousli", "ous"),
        ("ization", "ize"),
        ("ation", "ate"),
        ("ator", "ate"),
        ("alism", "al"),
        ("iveness", "ive"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("aliti", "al"),
        ("iviti", "ive"),
        ("biliti", "ble"),
        ("logi", "log"),
    ] {
        if rule(&mut w, s, r, m0) {
            break;
        }
    }
    // Step 3
    for (s, r) in [
        ("icate", "ic"),
        ("ative", ""),
        ("alize", "al"),
        ("iciti", "ic"),
        ("ical", "ic"),
        ("ful", ""),
        ("ness", ""),
    ] {
        if rule(&mut w, s, r, m0) {
            break;
        }
    }
    // Step 4
    let m1 = |w: &[u8], l: usize| measure(w, l) > 1;
    for s in [
        "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement", "ment", "ent", "ion",
        "ou", "ism", "ate", "iti", "ous", "ive", "ize",
    ] {
        if ends(&w, s) {
            let stem = w.len() - s.len();
            let ok = if s == "ion" {
                stem > 0 && matches!(w[stem - 1], b's' | b't') && m1(&w, stem)
            } else {
                m1(&w, stem)
            };
            if ok {
                w.truncate(stem);
            }
            break;
        }
    }
    // Step 5a
    if ends(&w, "e") {
        let l = w.len() - 1;
        let m = measure(&w, l);
        if m > 1 || (m == 1 && !cvc(&w, l)) {
            w.pop();
        }
    }
    // Step 5b
    if measure(&w, w.len()) > 1 && double_cons(&w, w.len()) && w[w.len() - 1] == b'l' {
        w.pop();
    }
    String::from_utf8(w).unwrap_or_else(|_| word.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn porter_reference_cases() {
        for (a, b) in [
            ("caresses", "caress"),
            ("ponies", "poni"),
            ("cats", "cat"),
            ("feed", "feed"),
            ("agreed", "agre"),
            ("plastered", "plaster"),
            ("motoring", "motor"),
            ("sing", "sing"),
            ("conflated", "conflat"),
            ("troubled", "troubl"),
            ("sized", "size"),
            ("hopping", "hop"),
            ("falling", "fall"),
            ("filing", "file"),
            ("happy", "happi"),
            ("relational", "relat"),
            ("conditional", "condit"),
            ("rational", "ration"),
            ("generalization", "gener"),
            ("hopefulness", "hope"),
            ("triplicate", "triplic"),
            ("electrical", "electr"),
            ("revival", "reviv"),
            ("adjustment", "adjust"),
            ("adoption", "adopt"),
            ("controlling", "control"),
            ("generously", "gener"),
            ("running", "run"),
        ] {
            assert_eq!(porter_stem(a), b, "{a}");
        }
    }
}
