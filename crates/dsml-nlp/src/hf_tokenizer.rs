//! Import Hugging Face `tokenizers` files (`tokenizer.json`) and run them natively.
//!
//! Supported components (anything else is rejected with an `Unsupported` error naming it):
//!
//! * **models:**
//!   * `BPE` (merges as `"a b"` strings or `["a","b"]` pairs; `unk_token`,
//!     `continuing_subword_prefix`, `end_of_word_suffix`, `byte_fallback`, `ignore_merges`);
//!   * `WordPiece`;
//!   * `Unigram` (Viterbi segmentation).
//! * **normalizers:** `BertNormalizer`, `Lowercase`, `Strip`, `Replace` (plain-string patterns),
//!   `Prepend`, `NFC`/`NFKC` (treated as identity, so input is assumed already composed),
//!   `StripAccents`/`NFD` (accent stripping for Latin letters), `Sequence`.
//! * **pre-tokenizers:** `ByteLevel` (GPT-2 split rules), `BertPreTokenizer`, `Whitespace`,
//!   `WhitespaceSplit`, `Punctuation`, `Metaspace`, `Digits`, `Sequence`.
//! * **post-processors:** `TemplateProcessing`, `BertProcessing`, `RobertaProcessing`, `ByteLevel`,
//!   `Sequence`.
//! * **decoders:** `ByteLevel`, `WordPiece`, `Metaspace`, `BPEDecoder`, `ByteFallback`, `Fuse`,
//!   `Strip`, `Replace`, `Sequence`.
//! * **added tokens:** matched literally before the rest of the pipeline.
//!
//! Character classes follow Rust's `char::is_alphabetic` / `is_numeric` / `is_whitespace`. These
//! agree with the regex `\p{L}`, `\p{N}` and `\s` classes the reference implementation uses on all
//! common text; rare combining marks may differ.

use dsml_core::json::JsonLimits;
use dsml_core::{DsmlError, Json, Result};
use std::collections::{BTreeMap, HashMap};

fn unsupported(what: &str, ty: &str) -> DsmlError {
    DsmlError::unsupported(format!(
        "tokenizer.json {what} type `{ty}` is not supported"
    ))
}

fn bad(msg: impl std::fmt::Display) -> DsmlError {
    DsmlError::serialization(format!("invalid tokenizer.json: {msg}"))
}

/// GPT-2 byte ↔ unicode table.
fn bytes_to_unicode() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        map[b as usize] = if printable {
            char::from_u32(b).expect("latin-1")
        } else {
            n += 1;
            char::from_u32(255 + n).expect("bmp")
        };
    }
    map
}

fn strip_accent(c: char) -> Option<char> {
    // Latin-1 Supplement and Latin Extended-A letters with diacritics -> base letter
    const SRC: &str = "ÀÁÂÃÄÅàáâãäåÇçÈÉÊËèéêëÌÍÎÏìíîïÑñÒÓÔÕÖØòóôõöøÙÚÛÜùúûüÝýÿĀāĂăĄąĆćĈĉĊċČčĎďĒēĔĕĖėĘęĚěĜĝĞğĠġĢģĤĥĨĩĪīĬĭĮįİĴĵĶķĹĺĻļĽľŃńŅņŇňŌōŎŏŐőŔŕŖŗŘřŚśŜŝŞşŠšŢţŤťŨũŪūŬŭŮůŰűŲųŴŵŶŷŸŹźŻżŽž";
    const DST: &str = "AAAAAAaaaaaaCcEEEEeeeeIIIIiiiiNnOOOOOOooooooUUUUuuuuYyyAaAaAaCcCcCcCcDdEeEeEeEeEeGgGgGgGgHhIiIiIiIiIJjKkLlLlLlNnNnNnOoOoOoRrRrRrSsSsSsSsTtTtUuUuUuUuUuUuWwYyYZzZzZz";
    SRC.chars()
        .position(|s| s == c)
        .and_then(|i| DST.chars().nth(i))
}

fn is_combining(c: char) -> bool {
    ('\u{0300}'..='\u{036F}').contains(&c)
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}

fn is_punct(c: char) -> bool {
    c.is_ascii_punctuation()
        || (!c.is_alphanumeric()
            && !c.is_whitespace()
            && !c.is_control()
            && (c as u32) > 127
            && !is_cjk(c)
            && !is_combining(c))
}

#[derive(Clone, Debug)]
enum Normalizer {
    Bert {
        clean: bool,
        chinese: bool,
        strip_accents: bool,
        lowercase: bool,
    },
    Lowercase,
    StripAccents,
    Strip {
        left: bool,
        right: bool,
    },
    Replace {
        pattern: String,
        content: String,
    },
    Prepend(String),
    Identity,
    Seq(Vec<Normalizer>),
}

impl Normalizer {
    fn parse(j: &Json) -> Result<Normalizer> {
        let ty = j.req_str("type")?;
        let flag = |k: &str, d: bool| j.get(k).and_then(Json::as_bool).unwrap_or(d);
        Ok(match ty {
            "BertNormalizer" => {
                let lowercase = flag("lowercase", true);
                let strip_accents = match j.get("strip_accents") {
                    Some(Json::Bool(b)) => *b,
                    _ => lowercase,
                };
                Normalizer::Bert {
                    clean: flag("clean_text", true),
                    chinese: flag("handle_chinese_chars", true),
                    strip_accents,
                    lowercase,
                }
            }
            "Lowercase" => Normalizer::Lowercase,
            "StripAccents" | "NFD" | "NFKD" => Normalizer::StripAccents,
            "NFC" | "NFKC" => Normalizer::Identity,
            "Strip" => Normalizer::Strip {
                left: flag("strip_left", true),
                right: flag("strip_right", true),
            },
            "Prepend" => Normalizer::Prepend(j.req_str("prepend")?.to_string()),
            "Replace" => {
                let pattern = j
                    .req("pattern")?
                    .get("String")
                    .and_then(Json::as_str)
                    .ok_or_else(|| {
                        DsmlError::unsupported("Replace normalizer with a regex pattern")
                    })?;
                Normalizer::Replace {
                    pattern: pattern.to_string(),
                    content: j.req_str("content")?.to_string(),
                }
            }
            "Sequence" => Normalizer::Seq(
                j.req("normalizers")?
                    .as_array()
                    .ok_or_else(|| bad("normalizers"))?
                    .iter()
                    .map(Normalizer::parse)
                    .collect::<Result<_>>()?,
            ),
            other => return Err(unsupported("normalizer", other)),
        })
    }
    fn apply(&self, s: &str) -> String {
        match self {
            Normalizer::Bert {
                clean,
                chinese,
                strip_accents,
                lowercase,
            } => {
                let mut out = String::with_capacity(s.len());
                for c in s.chars() {
                    if *clean
                        && (c == '\0'
                            || c == '\u{FFFD}'
                            || (c.is_control() && !matches!(c, '\t' | '\n' | '\r')))
                    {
                        continue;
                    }
                    let c = if *clean && c.is_whitespace() { ' ' } else { c };
                    if *chinese && is_cjk(c) {
                        out.push(' ');
                        out.push(c);
                        out.push(' ');
                    } else {
                        out.push(c);
                    }
                }
                if *lowercase {
                    out = out.to_lowercase();
                }
                if *strip_accents {
                    out = Normalizer::StripAccents.apply(&out);
                }
                out
            }
            Normalizer::Lowercase => s.to_lowercase(),
            Normalizer::StripAccents => s
                .chars()
                .filter(|c| !is_combining(*c))
                .map(|c| strip_accent(c).unwrap_or(c))
                .collect(),
            Normalizer::Strip { left, right } => {
                let t = if *left { s.trim_start() } else { s };
                (if *right { t.trim_end() } else { t }).to_string()
            }
            Normalizer::Replace { pattern, content } => s.replace(pattern.as_str(), content),
            Normalizer::Prepend(p) => {
                if s.is_empty() {
                    String::new()
                } else {
                    format!("{p}{s}")
                }
            }
            Normalizer::Identity => s.to_string(),
            Normalizer::Seq(v) => v.iter().fold(s.to_string(), |acc, n| n.apply(&acc)),
        }
    }
}

#[derive(Clone, Debug)]
enum PreTok {
    ByteLevel {
        add_prefix_space: bool,
        use_regex: bool,
    },
    Bert,
    Whitespace,
    WhitespaceSplit,
    Punctuation,
    Digits {
        individual: bool,
    },
    Metaspace {
        replacement: char,
        prepend: String,
        split: bool,
    },
    Seq(Vec<PreTok>),
}

#[derive(Clone, Copy, PartialEq)]
enum Class {
    Letter,
    Number,
    Space,
    Other,
}

fn class(c: char) -> Class {
    if c.is_whitespace() {
        Class::Space
    } else if c.is_alphabetic() {
        Class::Letter
    } else if c.is_numeric() {
        Class::Number
    } else {
        Class::Other
    }
}

/// GPT-2 pre-tokenisation regex, implemented by hand.
fn gpt2_split(s: &str) -> Vec<String> {
    let cs: Vec<char> = s.chars().collect();
    let n = cs.len();
    let mut out = vec![];
    let mut i = 0;
    while i < n {
        // contractions
        if cs[i] == '\'' {
            let rest: String = cs[i + 1..n.min(i + 3)].iter().collect();
            let m = ["re", "ve", "ll"]
                .iter()
                .find(|c| rest.starts_with(*c))
                .map(|c| c.len())
                .or_else(|| {
                    ["s", "t", "m", "d"]
                        .iter()
                        .find(|c| rest.starts_with(*c))
                        .map(|_| 1)
                });
            if let Some(len) = m {
                out.push(cs[i..i + 1 + len].iter().collect());
                i += 1 + len;
                continue;
            }
        }
        // " ?\p{L}+", " ?\p{N}+", " ?[^\s\p{L}\p{N}]+": an optional literal space, then a run
        let c = class(cs[i]);
        let (body, k) = if cs[i] == ' ' && i + 1 < n && class(cs[i + 1]) != Class::Space {
            (i + 1, class(cs[i + 1]))
        } else {
            (i, c)
        };
        if k != Class::Space {
            let mut j = body;
            while j < n && class(cs[j]) == k {
                j += 1;
            }
            out.push(cs[i..j].iter().collect());
            i = j;
            continue;
        }
        // whitespace run
        let mut j = i;
        while j < n && class(cs[j]) == Class::Space {
            j += 1;
        }
        if j < n && j - i > 1 {
            j -= 1; // \s+(?!\S): leave one space for the next token
        }
        out.push(cs[i..j].iter().collect());
        i = j;
    }
    out
}

impl PreTok {
    fn parse(j: &Json) -> Result<PreTok> {
        let ty = j.req_str("type")?;
        let flag = |k: &str, d: bool| j.get(k).and_then(Json::as_bool).unwrap_or(d);
        Ok(match ty {
            "ByteLevel" => PreTok::ByteLevel {
                add_prefix_space: flag("add_prefix_space", true),
                use_regex: flag("use_regex", true),
            },
            "BertPreTokenizer" => PreTok::Bert,
            "Whitespace" => PreTok::Whitespace,
            "WhitespaceSplit" => PreTok::WhitespaceSplit,
            "Punctuation" => PreTok::Punctuation,
            "Digits" => PreTok::Digits {
                individual: flag("individual_digits", false),
            },
            "Metaspace" => {
                let replacement = j
                    .get("replacement")
                    .and_then(Json::as_str)
                    .and_then(|s| s.chars().next())
                    .unwrap_or('▁');
                let scheme = j.get("prepend_scheme").and_then(Json::as_str).unwrap_or(
                    if flag("add_prefix_space", true) {
                        "always"
                    } else {
                        "never"
                    },
                );
                PreTok::Metaspace {
                    replacement,
                    prepend: scheme.to_string(),
                    split: flag("split", true),
                }
            }
            "Sequence" => PreTok::Seq(
                j.req("pretokenizers")?
                    .as_array()
                    .ok_or_else(|| bad("pretokenizers"))?
                    .iter()
                    .map(PreTok::parse)
                    .collect::<Result<_>>()?,
            ),
            other => return Err(unsupported("pre_tokenizer", other)),
        })
    }
    fn split(&self, pieces: Vec<String>, first: bool) -> Vec<String> {
        let byte_map = bytes_to_unicode();
        let mut out = vec![];
        for p in pieces {
            match self {
                PreTok::ByteLevel {
                    add_prefix_space,
                    use_regex,
                } => {
                    let s = if *add_prefix_space && !p.starts_with(' ') {
                        format!(" {p}")
                    } else {
                        p
                    };
                    let parts = if *use_regex { gpt2_split(&s) } else { vec![s] };
                    out.extend(
                        parts
                            .into_iter()
                            .map(|w| w.bytes().map(|b| byte_map[b as usize]).collect()),
                    );
                }
                PreTok::Bert
                | PreTok::Punctuation
                | PreTok::Whitespace
                | PreTok::WhitespaceSplit => {
                    let mut cur = String::new();
                    let mut cur_class: Option<bool> = None; // Whitespace: word vs non-word runs
                    for c in p.chars() {
                        if c.is_whitespace() && !matches!(self, PreTok::Punctuation) {
                            if !cur.is_empty() {
                                out.push(std::mem::take(&mut cur));
                            }
                            cur_class = None;
                            continue;
                        }
                        match self {
                            PreTok::Bert | PreTok::Punctuation if is_punct(c) => {
                                if !cur.is_empty() {
                                    out.push(std::mem::take(&mut cur));
                                }
                                out.push(c.to_string());
                            }
                            PreTok::Whitespace => {
                                let word = c.is_alphanumeric() || c == '_';
                                if cur_class.is_some_and(|w| w != word) && !cur.is_empty() {
                                    out.push(std::mem::take(&mut cur));
                                }
                                cur_class = Some(word);
                                cur.push(c);
                            }
                            _ => cur.push(c),
                        }
                    }
                    if !cur.is_empty() {
                        out.push(cur);
                    }
                }
                PreTok::Digits { individual } => {
                    let mut cur = String::new();
                    let mut digit_run = false;
                    for c in p.chars() {
                        let d = c.is_ascii_digit();
                        if d && *individual {
                            if !cur.is_empty() {
                                out.push(std::mem::take(&mut cur));
                            }
                            out.push(c.to_string());
                            continue;
                        }
                        if !cur.is_empty() && d != digit_run {
                            out.push(std::mem::take(&mut cur));
                        }
                        digit_run = d;
                        cur.push(c);
                    }
                    if !cur.is_empty() {
                        out.push(cur);
                    }
                }
                PreTok::Metaspace {
                    replacement,
                    prepend,
                    split,
                } => {
                    let mut s: String = p
                        .chars()
                        .map(|c| if c == ' ' { *replacement } else { c })
                        .collect();
                    let add = prepend == "always" || (prepend == "first" && first);
                    if add && !s.starts_with(*replacement) {
                        s.insert(0, *replacement);
                    }
                    if *split {
                        let mut cur = String::new();
                        for c in s.chars() {
                            if c == *replacement && !cur.is_empty() {
                                out.push(std::mem::take(&mut cur));
                            }
                            cur.push(c);
                        }
                        if !cur.is_empty() {
                            out.push(cur);
                        }
                    } else {
                        out.push(s);
                    }
                }
                PreTok::Seq(v) => out.extend(v.iter().fold(vec![p], |acc, t| t.split(acc, first))),
            }
        }
        out
    }
}

#[derive(Clone, Debug)]
enum Model {
    Bpe {
        vocab: HashMap<String, u32>,
        ranks: HashMap<(String, String), usize>,
        unk: Option<String>,
        prefix: String,
        suffix: String,
        byte_fallback: bool,
        ignore_merges: bool,
    },
    WordPiece {
        vocab: HashMap<String, u32>,
        unk: String,
        prefix: String,
        max_chars: usize,
    },
    Unigram {
        pieces: Vec<(String, f64)>,
        index: HashMap<String, u32>,
        unk_id: Option<u32>,
        max_len: usize,
    },
}

impl Model {
    fn parse(j: &Json) -> Result<Model> {
        let ty = j.get("type").and_then(Json::as_str).unwrap_or("BPE");
        let vocab_map = |j: &Json| -> Result<HashMap<String, u32>> {
            j.req("vocab")?
                .as_object()
                .ok_or_else(|| bad("vocab must be an object"))?
                .iter()
                .map(|(k, v)| Ok((k.clone(), v.as_f64().ok_or_else(|| bad("vocab id"))? as u32)))
                .collect()
        };
        let s = |k: &str| j.get(k).and_then(Json::as_str).map(str::to_string);
        Ok(match ty {
            "BPE" => {
                let mut ranks = HashMap::new();
                for (r, m) in j
                    .req("merges")?
                    .as_array()
                    .ok_or_else(|| bad("merges"))?
                    .iter()
                    .enumerate()
                {
                    let pair = match m {
                        Json::String(t) => {
                            let mut it = t.splitn(2, ' ');
                            (
                                it.next().unwrap_or("").to_string(),
                                it.next()
                                    .ok_or_else(|| bad("merge without a space"))?
                                    .to_string(),
                            )
                        }
                        Json::Array(a) if a.len() == 2 => (
                            a[0].as_str().unwrap_or("").to_string(),
                            a[1].as_str().unwrap_or("").to_string(),
                        ),
                        _ => return Err(bad("merge entries must be strings or pairs")),
                    };
                    ranks.entry(pair).or_insert(r);
                }
                Model::Bpe {
                    vocab: vocab_map(j)?,
                    ranks,
                    unk: s("unk_token"),
                    prefix: s("continuing_subword_prefix").unwrap_or_default(),
                    suffix: s("end_of_word_suffix").unwrap_or_default(),
                    byte_fallback: j
                        .get("byte_fallback")
                        .and_then(Json::as_bool)
                        .unwrap_or(false),
                    ignore_merges: j
                        .get("ignore_merges")
                        .and_then(Json::as_bool)
                        .unwrap_or(false),
                }
            }
            "WordPiece" => Model::WordPiece {
                vocab: vocab_map(j)?,
                unk: s("unk_token").unwrap_or_else(|| "[UNK]".into()),
                prefix: s("continuing_subword_prefix").unwrap_or_else(|| "##".into()),
                max_chars: j
                    .get("max_input_chars_per_word")
                    .and_then(Json::as_f64)
                    .unwrap_or(100.0) as usize,
            },
            "Unigram" => {
                let arr = j
                    .req("vocab")?
                    .as_array()
                    .ok_or_else(|| bad("Unigram vocab must be a list"))?;
                let pieces: Vec<(String, f64)> = arr
                    .iter()
                    .map(|e| {
                        let a = e
                            .as_array()
                            .filter(|a| a.len() == 2)
                            .ok_or_else(|| bad("Unigram vocab entry"))?;
                        Ok((
                            a[0].as_str().ok_or_else(|| bad("piece"))?.to_string(),
                            a[1].as_f64().ok_or_else(|| bad("score"))?,
                        ))
                    })
                    .collect::<Result<_>>()?;
                let index = pieces
                    .iter()
                    .enumerate()
                    .map(|(i, (p, _))| (p.clone(), i as u32))
                    .collect();
                let max_len = pieces
                    .iter()
                    .map(|(p, _)| p.chars().count())
                    .max()
                    .unwrap_or(1);
                Model::Unigram {
                    pieces,
                    index,
                    unk_id: j.get("unk_id").and_then(Json::as_f64).map(|v| v as u32),
                    max_len,
                }
            }
            other => return Err(unsupported("model", other)),
        })
    }

    fn tokenize(&self, word: &str, out: &mut Vec<u32>) -> Result<()> {
        match self {
            Model::Bpe {
                vocab,
                ranks,
                unk,
                prefix,
                suffix,
                byte_fallback,
                ignore_merges,
            } => {
                if *ignore_merges {
                    if let Some(&id) = vocab.get(word) {
                        out.push(id);
                        return Ok(());
                    }
                }
                let chars: Vec<char> = word.chars().collect();
                let n = chars.len();
                let mut sym: Vec<String> = chars
                    .iter()
                    .enumerate()
                    .map(|(i, c)| {
                        let mut s = if i > 0 {
                            format!("{prefix}{c}")
                        } else {
                            c.to_string()
                        };
                        if i + 1 == n {
                            s.push_str(suffix);
                        }
                        s
                    })
                    .collect();
                loop {
                    let best = (0..sym.len().saturating_sub(1))
                        .filter_map(|i| {
                            ranks
                                .get(&(sym[i].clone(), sym[i + 1].clone()))
                                .map(|r| (*r, i))
                        })
                        .min();
                    let Some((_, i)) = best else { break };
                    let right = sym.remove(i + 1);
                    let r = if prefix.is_empty() {
                        right.as_str()
                    } else {
                        right.strip_prefix(prefix.as_str()).unwrap_or(&right)
                    };
                    sym[i] = format!("{}{}", sym[i], r);
                }
                for s in sym {
                    if let Some(&id) = vocab.get(&s) {
                        out.push(id);
                    } else if *byte_fallback {
                        for b in s.bytes() {
                            out.push(
                                *vocab
                                    .get(&format!("<0x{b:02X}>"))
                                    .ok_or_else(|| bad("byte_fallback token missing from vocab"))?,
                            );
                        }
                    } else if let Some(u) = unk {
                        out.push(
                            *vocab
                                .get(u)
                                .ok_or_else(|| bad("unk_token missing from vocab"))?,
                        );
                    } else {
                        return Err(DsmlError::invalid(format!(
                            "token `{s}` is not in the vocabulary and no unk_token is set"
                        )));
                    }
                }
            }
            Model::WordPiece {
                vocab,
                unk,
                prefix,
                max_chars,
            } => {
                let chars: Vec<char> = word.chars().collect();
                let unk_id = *vocab
                    .get(unk)
                    .ok_or_else(|| bad("unk_token missing from vocab"))?;
                if chars.len() > *max_chars {
                    out.push(unk_id);
                    return Ok(());
                }
                let mut ids = vec![];
                let mut start = 0;
                while start < chars.len() {
                    let mut end = chars.len();
                    let mut found = None;
                    while start < end {
                        let mut s: String = chars[start..end].iter().collect();
                        if start > 0 {
                            s = format!("{prefix}{s}");
                        }
                        if let Some(&id) = vocab.get(&s) {
                            found = Some(id);
                            break;
                        }
                        end -= 1;
                    }
                    match found {
                        Some(id) => {
                            ids.push(id);
                            start = end;
                        }
                        None => {
                            out.push(unk_id);
                            return Ok(());
                        }
                    }
                }
                out.extend(ids);
            }
            Model::Unigram {
                pieces,
                index,
                unk_id,
                max_len,
            } => {
                let chars: Vec<char> = word.chars().collect();
                let n = chars.len();
                let unk_score = pieces.iter().map(|p| p.1).fold(f64::INFINITY, f64::min) - 10.0;
                let mut best = vec![(f64::NEG_INFINITY, 0usize, u32::MAX); n + 1];
                best[0].0 = 0.0;
                for end in 1..=n {
                    for len in 1..=(*max_len).min(end) {
                        let start = end - len;
                        if best[start].0 == f64::NEG_INFINITY {
                            continue;
                        }
                        let piece: String = chars[start..end].iter().collect();
                        let cand = match index.get(&piece) {
                            Some(&id) => Some((pieces[id as usize].1, id)),
                            None if len == 1 => unk_id.map(|u| (unk_score, u)),
                            None => None,
                        };
                        if let Some((score, id)) = cand {
                            let total = best[start].0 + score;
                            if total > best[end].0 {
                                best[end] = (total, start, id);
                            }
                        }
                    }
                }
                if best[n].0 == f64::NEG_INFINITY && n > 0 {
                    return Err(DsmlError::invalid(
                        "Unigram: text cannot be segmented and no unk_id is set",
                    ));
                }
                let mut ids = vec![];
                let mut e = n;
                while e > 0 {
                    ids.push(best[e].2);
                    e = best[e].1;
                }
                ids.reverse();
                // consecutive unknowns are fused into one, as the reference does
                let mut prev_unk = false;
                for id in ids {
                    let is_unk = Some(id) == *unk_id;
                    if !(is_unk && prev_unk) {
                        out.push(id);
                    }
                    prev_unk = is_unk;
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
enum TemplatePiece {
    Seq,
    Special(String),
}

#[derive(Clone, Debug)]
enum PostProcessor {
    None,
    Template {
        single: Vec<TemplatePiece>,
        specials: HashMap<String, Vec<u32>>,
    },
    Seq(Vec<PostProcessor>),
}

impl PostProcessor {
    fn parse(j: &Json) -> Result<PostProcessor> {
        let ty = j.req_str("type")?;
        Ok(match ty {
            "ByteLevel" => PostProcessor::None,
            "TemplateProcessing" => {
                let single = j
                    .req("single")?
                    .as_array()
                    .ok_or_else(|| bad("single"))?
                    .iter()
                    .map(|p| {
                        if let Some(s) = p.get("SpecialToken") {
                            Ok(TemplatePiece::Special(s.req_str("id")?.to_string()))
                        } else if p.get("Sequence").is_some() {
                            Ok(TemplatePiece::Seq)
                        } else {
                            Err(bad("template piece"))
                        }
                    })
                    .collect::<Result<_>>()?;
                let mut specials = HashMap::new();
                if let Some(o) = j.get("special_tokens").and_then(Json::as_object) {
                    for (k, v) in o {
                        let ids = v
                            .req("ids")?
                            .as_array()
                            .ok_or_else(|| bad("special ids"))?
                            .iter()
                            .map(|x| x.as_f64().unwrap_or(0.0) as u32)
                            .collect();
                        specials.insert(k.clone(), ids);
                    }
                }
                PostProcessor::Template { single, specials }
            }
            "BertProcessing" | "RobertaProcessing" => {
                let pair = |k: &str| -> Result<(String, u32)> {
                    let a = j
                        .req(k)?
                        .as_array()
                        .filter(|a| a.len() == 2)
                        .ok_or_else(|| bad(k))?;
                    Ok((
                        a[0].as_str().unwrap_or("").to_string(),
                        a[1].as_f64().unwrap_or(0.0) as u32,
                    ))
                };
                let (cls, cid) = pair("cls")?;
                let (sep, sid) = pair("sep")?;
                let specials = [(cls.clone(), vec![cid]), (sep.clone(), vec![sid])]
                    .into_iter()
                    .collect();
                PostProcessor::Template {
                    single: vec![
                        TemplatePiece::Special(cls),
                        TemplatePiece::Seq,
                        TemplatePiece::Special(sep),
                    ],
                    specials,
                }
            }
            "Sequence" => PostProcessor::Seq(
                j.req("processors")?
                    .as_array()
                    .ok_or_else(|| bad("processors"))?
                    .iter()
                    .map(PostProcessor::parse)
                    .collect::<Result<_>>()?,
            ),
            other => return Err(unsupported("post_processor", other)),
        })
    }
    fn apply(&self, ids: Vec<u32>) -> Vec<u32> {
        match self {
            PostProcessor::None => ids,
            PostProcessor::Template { single, specials } => {
                let mut out = vec![];
                for p in single {
                    match p {
                        TemplatePiece::Seq => out.extend(&ids),
                        TemplatePiece::Special(s) => {
                            out.extend(specials.get(s).cloned().unwrap_or_default())
                        }
                    }
                }
                out
            }
            PostProcessor::Seq(v) => v.iter().fold(ids, |acc, p| p.apply(acc)),
        }
    }
}

#[derive(Clone, Debug)]
enum Decoder {
    ByteLevel,
    WordPiece {
        prefix: String,
        cleanup: bool,
    },
    Metaspace {
        replacement: char,
        prepend: bool,
    },
    Bpe {
        suffix: String,
    },
    ByteFallback,
    Fuse,
    Strip {
        content: char,
        start: usize,
        stop: usize,
    },
    Replace {
        pattern: String,
        content: String,
    },
    Seq(Vec<Decoder>),
}

impl Decoder {
    fn parse(j: &Json) -> Result<Decoder> {
        let ty = j.req_str("type")?;
        Ok(match ty {
            "ByteLevel" => Decoder::ByteLevel,
            "WordPiece" => Decoder::WordPiece {
                prefix: j
                    .get("prefix")
                    .and_then(Json::as_str)
                    .unwrap_or("##")
                    .to_string(),
                cleanup: j.get("cleanup").and_then(Json::as_bool).unwrap_or(true),
            },
            "Metaspace" => Decoder::Metaspace {
                replacement: j
                    .get("replacement")
                    .and_then(Json::as_str)
                    .and_then(|s| s.chars().next())
                    .unwrap_or('▁'),
                prepend: j.get("prepend_scheme").and_then(Json::as_str).map_or_else(
                    || {
                        j.get("add_prefix_space")
                            .and_then(Json::as_bool)
                            .unwrap_or(true)
                    },
                    |s| s != "never",
                ),
            },
            "BPEDecoder" => Decoder::Bpe {
                suffix: j
                    .get("suffix")
                    .and_then(Json::as_str)
                    .unwrap_or("</w>")
                    .to_string(),
            },
            "ByteFallback" => Decoder::ByteFallback,
            "Fuse" => Decoder::Fuse,
            "Strip" => Decoder::Strip {
                content: j
                    .get("content")
                    .and_then(Json::as_str)
                    .and_then(|s| s.chars().next())
                    .unwrap_or(' '),
                start: j.get("start").and_then(Json::as_f64).unwrap_or(0.0) as usize,
                stop: j.get("stop").and_then(Json::as_f64).unwrap_or(0.0) as usize,
            },
            "Replace" => {
                let pattern = j
                    .req("pattern")?
                    .get("String")
                    .and_then(Json::as_str)
                    .ok_or_else(|| {
                        DsmlError::unsupported("Replace decoder with a regex pattern")
                    })?;
                Decoder::Replace {
                    pattern: pattern.to_string(),
                    content: j.req_str("content")?.to_string(),
                }
            }
            "Sequence" => Decoder::Seq(
                j.req("decoders")?
                    .as_array()
                    .ok_or_else(|| bad("decoders"))?
                    .iter()
                    .map(Decoder::parse)
                    .collect::<Result<_>>()?,
            ),
            other => return Err(unsupported("decoder", other)),
        })
    }
    fn apply(&self, toks: Vec<String>) -> Vec<String> {
        match self {
            Decoder::ByteLevel => {
                let inv: HashMap<char, u8> = bytes_to_unicode()
                    .iter()
                    .enumerate()
                    .map(|(b, &c)| (c, b as u8))
                    .collect();
                let bytes: Vec<u8> = toks
                    .concat()
                    .chars()
                    .flat_map(|c| {
                        inv.get(&c)
                            .map_or_else(|| c.to_string().into_bytes(), |b| vec![*b])
                    })
                    .collect();
                vec![String::from_utf8_lossy(&bytes).into_owned()]
            }
            Decoder::WordPiece { prefix, cleanup } => {
                let mut s = String::new();
                for (i, t) in toks.iter().enumerate() {
                    match t.strip_prefix(prefix.as_str()) {
                        Some(rest) if i > 0 => s.push_str(rest),
                        _ => {
                            if i > 0 {
                                s.push(' ');
                            }
                            s.push_str(t);
                        }
                    }
                }
                if *cleanup {
                    for (a, b) in [
                        (" .", "."),
                        (" ?", "?"),
                        (" !", "!"),
                        (" ,", ","),
                        (" ' ", "'"),
                        (" n't", "n't"),
                        (" 'm", "'m"),
                        (" 's", "'s"),
                        (" 've", "'ve"),
                        (" 're", "'re"),
                    ] {
                        s = s.replace(a, b);
                    }
                }
                vec![s]
            }
            Decoder::Metaspace {
                replacement,
                prepend,
            } => toks
                .into_iter()
                .enumerate()
                .map(|(i, t)| {
                    let s: String = t
                        .chars()
                        .map(|c| if c == *replacement { ' ' } else { c })
                        .collect();
                    if i == 0 && *prepend {
                        s.strip_prefix(' ').map(str::to_string).unwrap_or(s)
                    } else {
                        s
                    }
                })
                .collect(),
            Decoder::Bpe { suffix } => {
                let n = toks.len();
                toks.into_iter()
                    .enumerate()
                    .map(|(i, t)| t.replace(suffix.as_str(), if i + 1 == n { "" } else { " " }))
                    .collect()
            }
            Decoder::ByteFallback => {
                let mut out = vec![];
                let mut pending: Vec<u8> = vec![];
                for t in toks {
                    let byte = t
                        .strip_prefix("<0x")
                        .and_then(|r| r.strip_suffix('>'))
                        .filter(|h| h.len() == 2)
                        .and_then(|h| u8::from_str_radix(h, 16).ok());
                    match byte {
                        Some(b) => pending.push(b),
                        None => {
                            if !pending.is_empty() {
                                out.push(
                                    String::from_utf8_lossy(&std::mem::take(&mut pending))
                                        .into_owned(),
                                );
                            }
                            out.push(t);
                        }
                    }
                }
                if !pending.is_empty() {
                    out.push(String::from_utf8_lossy(&pending).into_owned());
                }
                out
            }
            Decoder::Fuse => vec![toks.concat()],
            Decoder::Strip {
                content,
                start,
                stop,
            } => toks
                .into_iter()
                .map(|t| {
                    let cs: Vec<char> = t.chars().collect();
                    let a = cs.iter().take(*start).take_while(|c| *c == content).count();
                    let b = cs
                        .iter()
                        .rev()
                        .take(*stop)
                        .take_while(|c| *c == content)
                        .count();
                    cs[a..cs.len().saturating_sub(b).max(a)].iter().collect()
                })
                .collect(),
            Decoder::Replace { pattern, content } => toks
                .into_iter()
                .map(|t| t.replace(pattern.as_str(), content))
                .collect(),
            Decoder::Seq(v) => v.iter().fold(toks, |acc, d| d.apply(acc)),
        }
    }
}

/// A tokenizer loaded from a Hugging Face `tokenizer.json`.
#[derive(Clone, Debug)]
pub struct HfTokenizer {
    normalizer: Option<Normalizer>,
    pre: Option<PreTok>,
    model: Model,
    post: Option<PostProcessor>,
    decoder: Option<Decoder>,
    /// Added tokens (content, id, special), longest first for matching.
    added: Vec<(String, u32, bool)>,
    id_to_token: BTreeMap<u32, String>,
}

impl HfTokenizer {
    /// Parse `tokenizer.json` content.
    pub fn from_json(text: &str) -> Result<HfTokenizer> {
        let j = Json::parse_with_limits(
            text,
            JsonLimits {
                max_depth: 64,
                max_bytes: 512 * 1024 * 1024,
                ..JsonLimits::default()
            },
        )?;
        let opt = |k: &str| j.get(k).filter(|v| !matches!(v, Json::Null));
        let normalizer = opt("normalizer").map(Normalizer::parse).transpose()?;
        let pre = opt("pre_tokenizer").map(PreTok::parse).transpose()?;
        let model = Model::parse(j.req("model")?)?;
        let post = opt("post_processor")
            .map(PostProcessor::parse)
            .transpose()?;
        let decoder = opt("decoder").map(Decoder::parse).transpose()?;
        let mut added = vec![];
        if let Some(a) = j.get("added_tokens").and_then(Json::as_array) {
            for t in a {
                added.push((
                    t.req_str("content")?.to_string(),
                    t.req_f64("id")? as u32,
                    t.get("special").and_then(Json::as_bool).unwrap_or(false),
                ));
            }
        }
        added.sort_by_key(|(c, _, _)| std::cmp::Reverse(c.len()));
        let mut id_to_token = BTreeMap::new();
        match &model {
            Model::Bpe { vocab, .. } | Model::WordPiece { vocab, .. } => {
                for (k, &v) in vocab {
                    id_to_token.insert(v, k.clone());
                }
            }
            Model::Unigram { pieces, .. } => {
                for (i, (p, _)) in pieces.iter().enumerate() {
                    id_to_token.insert(i as u32, p.clone());
                }
            }
        }
        for (c, id, _) in &added {
            id_to_token.insert(*id, c.clone());
        }
        Ok(HfTokenizer {
            normalizer,
            pre,
            model,
            post,
            decoder,
            added,
            id_to_token,
        })
    }

    /// Load from a file.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<HfTokenizer> {
        HfTokenizer::from_json(&std::fs::read_to_string(path)?)
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }
    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(&id).map(String::as_str)
    }

    /// Encode text into token ids; `add_special_tokens` applies the post-processor template.
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        // split out added tokens first
        let mut segments: Vec<(String, Option<u32>)> = vec![];
        let mut rest = text;
        'outer: while !rest.is_empty() {
            for (pos, _) in rest.char_indices() {
                if let Some((c, id, _)) = self
                    .added
                    .iter()
                    .find(|(c, _, _)| rest[pos..].starts_with(c.as_str()))
                {
                    if pos > 0 {
                        segments.push((rest[..pos].to_string(), None));
                    }
                    segments.push((c.clone(), Some(*id)));
                    rest = &rest[pos + c.len()..];
                    continue 'outer;
                }
            }
            segments.push((rest.to_string(), None));
            break;
        }
        let mut ids = vec![];
        let mut first = true;
        for (seg, id) in segments {
            if let Some(id) = id {
                ids.push(id);
                continue;
            }
            let norm = self
                .normalizer
                .as_ref()
                .map_or(seg.clone(), |n| n.apply(&seg));
            let words = match &self.pre {
                Some(p) => p.split(vec![norm], first),
                None => vec![norm],
            };
            first = false;
            for w in words.iter().filter(|w| !w.is_empty()) {
                self.model.tokenize(w, &mut ids)?;
            }
        }
        Ok(match (&self.post, add_special_tokens) {
            (Some(p), true) => p.apply(ids),
            _ => ids,
        })
    }

    /// Decode ids back to text; `skip_special_tokens` drops added tokens marked special.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let toks: Vec<String> = ids
            .iter()
            .filter(|id| {
                !(skip_special_tokens && self.added.iter().any(|(_, a, s)| a == *id && *s))
            })
            .filter_map(|id| self.id_to_token.get(id).cloned())
            .collect();
        match &self.decoder {
            Some(d) => d.apply(toks).concat(),
            None => toks.join(" "),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_pre_tokenisation_matches_reference_regex() {
        assert_eq!(gpt2_split("Hello world"), vec!["Hello", " world"]);
        assert_eq!(
            gpt2_split("I'm here  now!!"),
            vec!["I", "'m", " here", " ", " now", "!!"]
        );
        assert_eq!(
            gpt2_split("a\n\nb 12x"),
            vec!["a", "\n", "\n", "b", " 12", "x"]
        );
        assert_eq!(gpt2_split("end   "), vec!["end", "   "]);
    }

    fn byte_level_bpe() -> HfTokenizer {
        // vocabulary in GPT-2 byte-level form: "Ġ" is the space byte
        let json = r###"{
          "added_tokens": [{"id": 9, "content": "<|endoftext|>", "special": true}],
          "normalizer": null,
          "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
          "post_processor": {"type": "ByteLevel"},
          "decoder": {"type": "ByteLevel"},
          "model": {"type": "BPE", "vocab": {"h": 0, "e": 1, "l": 2, "o": 3, "Ġ": 4, "he": 5, "ll": 6, "hell": 7, "hello": 8, "Ġh": 10, "Ġhello": 11},
                    "merges": ["h e", "l l", "he ll", "hell o", "Ġ h", "Ġh ello"]}
        }"###;
        HfTokenizer::from_json(json).unwrap()
    }

    #[test]
    fn byte_level_bpe_encodes_and_decodes() {
        let t = byte_level_bpe();
        assert_eq!(t.encode("hello", true).unwrap(), vec![8]);
        // " hello" cannot use "Ġh ello" (no "ello" token), so it merges to Ġh + ell + o pieces
        let ids = t.encode("hello hello<|endoftext|>", true).unwrap();
        assert_eq!(*ids.last().unwrap(), 9);
        assert_eq!(t.decode(&ids, true), "hello hello");
        assert_eq!(t.decode(&ids, false), "hello hello<|endoftext|>");
    }

    #[test]
    fn bert_wordpiece_pipeline() {
        let json = r###"{
          "added_tokens": [{"id": 0, "content": "[PAD]", "special": true}, {"id": 1, "content": "[UNK]", "special": true},
                           {"id": 2, "content": "[CLS]", "special": true}, {"id": 3, "content": "[SEP]", "special": true}],
          "normalizer": {"type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true, "strip_accents": null, "lowercase": true},
          "pre_tokenizer": {"type": "BertPreTokenizer"},
          "post_processor": {"type": "TemplateProcessing",
             "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
             "special_tokens": {"[CLS]": {"id": "[CLS]", "ids": [2], "tokens": ["[CLS]"]}, "[SEP]": {"id": "[SEP]", "ids": [3], "tokens": ["[SEP]"]}}},
          "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
          "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##", "max_input_chars_per_word": 100,
                    "vocab": {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "cafe": 4, "un": 5, "##aff": 6, "##able": 7, "!": 8, "is": 9}}
        }"###;
        let t = HfTokenizer::from_json(json).unwrap();
        let ids = t.encode("Café is UNAFFABLE!  zzz", true).unwrap();
        assert_eq!(ids, vec![2, 4, 9, 5, 6, 7, 8, 1, 3]);
        // [UNK] is a special added token, so skip_special_tokens drops it (as the reference does)
        assert_eq!(t.decode(&ids, true), "cafe is unaffable!");
        assert_eq!(
            t.decode(&ids, false),
            "[CLS] cafe is unaffable! [UNK] [SEP]"
        );
    }

    #[test]
    fn unigram_metaspace_viterbi() {
        let json = r###"{
          "normalizer": null,
          "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
          "decoder": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": true},
          "model": {"type": "Unigram", "unk_id": 0,
                    "vocab": [["<unk>", 0.0], ["▁", -2.0], ["▁he", -3.0], ["llo", -3.0], ["▁hello", -4.0], ["h", -5.0], ["e", -5.0], ["l", -5.0], ["o", -5.0], ["▁w", -4.0], ["orld", -4.0]]}
        }"###;
        let t = HfTokenizer::from_json(json).unwrap();
        let ids = t.encode("hello world", false).unwrap();
        assert_eq!(ids, vec![4, 9, 10]); // ▁hello (-4) beats ▁he + llo (-6)
        assert_eq!(t.decode(&ids, false), "hello world");
        assert_eq!(t.encode("hex", false).unwrap()[..2], [2, 0]); // ▁he + unk
    }

    #[test]
    fn unknown_components_are_reported() {
        let e = HfTokenizer::from_json(r###"{"model": {"type": "WordLevel", "vocab": {}}}"###)
            .unwrap_err();
        assert!(e.to_string().contains("WordLevel"));
    }
}
