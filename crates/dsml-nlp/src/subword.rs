//! Subword tokenisers: byte-pair encoding (Sennrich et al. 2016) and WordPiece.

use crate::text::{for_each_word, words};
use dsml_core::{DsmlError, Result};
use std::collections::{BTreeMap, HashMap};

const EOW: &str = "</w>";

/// Special tokens shared by the tokenisers.
pub const PAD: &str = "<pad>";
pub const UNK: &str = "<unk>";
pub const BOS: &str = "<bos>";
pub const EOS: &str = "<eos>";

/// Character-level BPE with an end-of-word marker.
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct Bpe {
    /// Merge rules in priority order.
    pub merges: Vec<(String, String)>,
    ranks: HashMap<(String, String), usize>,
    pub vocab: BTreeMap<String, usize>,
    pub id_to_token: Vec<String>,
    /// Merge table over token ids, built on first use (not saved).
    #[state(skip)]
    pair_table: std::sync::OnceLock<PairTable>,
}

/// `(left id, right id) → (merge rank, merged id)` for [`Bpe::encode`].
type PairTable = HashMap<(usize, usize), (usize, usize)>;

/// Every distinct word and how often it occurs, sorted by word.
fn word_counts(corpus: &[String]) -> Vec<(String, usize)> {
    const DOCS: usize = 256;
    let threads = if corpus.len() > DOCS {
        dsml_core::parallel::default_threads()
    } else {
        1
    };
    let parts = dsml_core::parallel::par_range(corpus.len().div_ceil(DOCS), threads, |b| {
        let mut freq: HashMap<String, usize> = HashMap::new();
        for d in &corpus[b * DOCS..((b + 1) * DOCS).min(corpus.len())] {
            for_each_word(d, |w| match freq.get_mut(w) {
                Some(n) => *n += 1,
                None => {
                    freq.insert(w.to_string(), 1);
                }
            });
        }
        freq
    });
    let mut freq: HashMap<String, usize> = HashMap::new();
    for (w, n) in parts.into_iter().flatten() {
        *freq.entry(w).or_default() += n;
    }
    let mut counts: Vec<(String, usize)> = freq.into_iter().collect();
    counts.sort_unstable();
    counts
}

/// [`Bpe::encode`] for single words.
struct WordEncoder<'a> {
    vocab: &'a BTreeMap<String, usize>,
    table: &'a PairTable,
    /// Tokens of the ASCII characters (`usize::MAX`: not in the vocabulary).
    ascii: [usize; 128],
    unk: usize,
    eow: usize,
    ids: Vec<usize>,
    /// For every neighbouring pair of `ids`, its merge rank and merged id.
    found: Vec<(usize, usize)>,
}

impl WordEncoder<'_> {
    /// The same procedure as [`Bpe::tokenize_word`], on ids: repeatedly merge the leftmost
    /// occurrence of the best-ranked pair (characters outside the vocabulary map to `<unk>`,
    /// which no merge involves).
    fn encode(&mut self, w: &str) -> &[usize] {
        const NONE: (usize, usize) = (usize::MAX, 0);
        let (vocab, table, ascii) = (self.vocab, self.table, &self.ascii);
        let ids = &mut self.ids;
        ids.clear();
        ids.extend(w.chars().map(|c| match ascii.get(c as usize) {
            Some(&t) => t,
            None => {
                let t = vocab.get(&*c.encode_utf8(&mut [0; 4]));
                t.copied().unwrap_or(usize::MAX)
            }
        }));
        ids.push(self.eow);
        let pair = |a: usize, b: usize| table.get(&(a, b)).copied().unwrap_or(NONE);
        let found = &mut self.found;
        found.clear();
        found.extend(ids.windows(2).map(|p| pair(p[0], p[1])));
        loop {
            let (mut best, mut at) = (NONE, 0);
            for (i, f) in found.iter().enumerate() {
                if f.0 < best.0 {
                    (best, at) = (*f, i);
                }
            }
            if best.0 == usize::MAX {
                break;
            }
            // only the pairs next to the merged one change
            ids[at] = best.1;
            ids.remove(at + 1);
            found.remove(at);
            if at > 0 {
                found[at - 1] = pair(ids[at - 1], ids[at]);
            }
            if at < found.len() {
                found[at] = pair(ids[at], ids[at + 1]);
            }
        }
        for t in ids.iter_mut() {
            *t = if *t == usize::MAX { self.unk } else { *t };
        }
        ids
    }
}

impl Bpe {
    /// Learn up to `vocab_size` tokens from a corpus.
    pub fn train(corpus: &[String], vocab_size: usize) -> Bpe {
        Self::train_on_counts(word_counts(corpus), vocab_size)
    }
    fn train_on_counts(words_f: Vec<(String, usize)>, vocab_size: usize) -> Bpe {
        // symbols as integer ids; equal strings always share one id
        let mut sym: Vec<String> = Vec::new();
        let mut sym_id: HashMap<String, u32> = HashMap::new();
        let mut intern = |t: String, sym: &mut Vec<String>| -> u32 {
            *sym_id.entry(t).or_insert_with_key(|k| {
                sym.push(k.clone());
                (sym.len() - 1) as u32
            })
        };
        let mut seqs: Vec<(Vec<u32>, usize)> = words_f
            .into_iter()
            .map(|(w, f)| {
                let mut v: Vec<u32> = w.chars().map(|c| intern(c.to_string(), &mut sym)).collect();
                v.push(intern(EOW.into(), &mut sym));
                (v, f)
            })
            .collect();
        let mut symbols: std::collections::BTreeSet<String> = sym.iter().cloned().collect();
        let base = 4 + symbols.len();
        // pair counts, the words holding each pair (may contain stale entries) and a lazy
        // max-heap ordered like the reference rule: highest count, then smallest pair
        type Pair = (u32, u32);
        let mut counts: HashMap<Pair, usize> = HashMap::new();
        let mut where_: HashMap<Pair, Vec<usize>> = HashMap::new();
        for (wi, (s, f)) in seqs.iter().enumerate() {
            for w in s.windows(2) {
                let p = (w[0], w[1]);
                *counts.entry(p).or_default() += f;
                let list = where_.entry(p).or_default();
                if list.last() != Some(&wi) {
                    list.push(wi);
                }
            }
        }
        use std::cmp::Reverse;
        let key = |p: Pair, sym: &[String]| {
            Reverse((sym[p.0 as usize].clone(), sym[p.1 as usize].clone()))
        };
        let mut heap: std::collections::BinaryHeap<(usize, Reverse<(String, String)>, Pair)> =
            counts.iter().map(|(&p, &c)| (c, key(p, &sym), p)).collect();
        let mut merges = vec![];
        let mut seen = vec![false; seqs.len()];
        while base + merges.len() < vocab_size {
            let (c, p) = loop {
                match heap.pop() {
                    Some((c, _, p)) if counts.get(&p) == Some(&c) => break (c, p),
                    Some(_) => continue, // stale entry
                    None => break (0, (0, 0)),
                }
            };
            if c < 2 {
                break;
            }
            let (a, b) = (sym[p.0 as usize].clone(), sym[p.1 as usize].clone());
            let joined = intern(format!("{a}{b}"), &mut sym);
            let mut changed: Vec<Pair> = Vec::new();
            let affected = where_.remove(&p).unwrap_or_default();
            for &wi in &affected {
                if std::mem::replace(&mut seen[wi], true) {
                    continue;
                }
                let (s, f) = &mut seqs[wi];
                if !s.windows(2).any(|w| (w[0], w[1]) == p) {
                    continue;
                }
                for w in s.windows(2) {
                    let q = (w[0], w[1]);
                    if let Some(n) = counts.get_mut(&q) {
                        *n -= *f;
                    }
                    changed.push(q);
                }
                let mut out = Vec::with_capacity(s.len());
                let mut i = 0;
                while i < s.len() {
                    if i + 1 < s.len() && (s[i], s[i + 1]) == p {
                        out.push(joined);
                        i += 2;
                    } else {
                        out.push(s[i]);
                        i += 1;
                    }
                }
                *s = out;
                for w in s.windows(2) {
                    let q = (w[0], w[1]);
                    *counts.entry(q).or_default() += *f;
                    changed.push(q);
                    if q.0 == joined || q.1 == joined {
                        let list = where_.entry(q).or_default();
                        if list.last() != Some(&wi) {
                            list.push(wi);
                        }
                    }
                }
            }
            for &wi in &affected {
                seen[wi] = false;
            }
            changed.sort_unstable();
            changed.dedup();
            for q in changed {
                match counts.get(&q) {
                    Some(0) => {
                        counts.remove(&q);
                    }
                    Some(&n) => heap.push((n, key(q, &sym), q)),
                    None => {}
                }
            }
            symbols.insert(sym[joined as usize].clone());
            merges.push((a, b));
        }
        let mut bpe = Bpe {
            merges,
            ..Default::default()
        };
        let mut toks: Vec<String> = vec![PAD.into(), UNK.into(), BOS.into(), EOS.into()];
        toks.extend(symbols);
        bpe.id_to_token = toks;
        bpe.rebuild();
        bpe
    }
    fn rebuild(&mut self) {
        self.pair_table = Default::default();
        self.ranks = self
            .merges
            .iter()
            .enumerate()
            .map(|(i, m)| (m.clone(), i))
            .collect();
        self.vocab = self
            .id_to_token
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), i))
            .collect();
    }
    /// Subword pieces of one word.
    pub fn tokenize_word(&self, word: &str) -> Vec<String> {
        let mut s: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        s.push(EOW.into());
        loop {
            let best = s
                .windows(2)
                .enumerate()
                .filter_map(|(i, w)| {
                    self.ranks
                        .get(&(w[0].clone(), w[1].clone()))
                        .map(|r| (*r, i))
                })
                .min();
            match best {
                Some((_, i)) => {
                    let j = format!("{}{}", s[i], s[i + 1]);
                    s.splice(i..i + 2, [j]);
                }
                None => return s,
            }
        }
    }
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        words(text)
            .iter()
            .flat_map(|w| self.tokenize_word(w))
            .collect()
    }
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        let mut encoder = self.word_encoder();
        for_each_word(text, |w| out.extend_from_slice(encoder.encode(w)));
        out
    }
    fn word_encoder(&self) -> WordEncoder<'_> {
        let unk = self.vocab[UNK];
        let table = self.pair_table.get_or_init(|| {
            self.merges
                .iter()
                .enumerate()
                .filter_map(|(r, (a, b))| {
                    let id = |t: &str| self.vocab.get(t).copied();
                    Some(((id(a)?, id(b)?), (r, id(&format!("{a}{b}"))?)))
                })
                .collect()
        });
        let mut ascii = [usize::MAX; 128];
        for (c, id) in (0u8..).zip(&mut ascii) {
            if let Some(&t) = self.vocab.get(&*char::from(c).encode_utf8(&mut [0; 4])) {
                *id = t;
            }
        }
        WordEncoder {
            vocab: &self.vocab,
            table,
            ascii,
            unk,
            eow: self.vocab.get(EOW).copied().unwrap_or(unk),
            ids: vec![],
            found: vec![],
        }
    }
    /// [`encode`](Self::encode) for many documents, in parallel (output in input order).
    pub fn encode_batch(&self, docs: &[String]) -> Vec<Vec<usize>> {
        let threads = if docs.len() >= 64 {
            dsml_core::parallel::default_threads()
        } else {
            1
        };
        dsml_core::parallel::par_map(docs, threads, |d| self.encode(d))
    }
    pub fn decode(&self, ids: &[usize]) -> String {
        let s: String = ids
            .iter()
            .filter_map(|&i| self.id_to_token.get(i))
            .filter(|t| ![PAD, BOS, EOS].contains(&t.as_str()))
            .cloned()
            .collect();
        s.replace(EOW, " ").trim_end().to_string()
    }
    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }
    /// Serialise as "a b" merge lines + token list (JSON-free, line based).
    pub fn to_text(&self) -> String {
        let mut s = String::from("#merges\n");
        for (a, b) in &self.merges {
            s.push_str(&format!("{a} {b}\n"));
        }
        s.push_str("#vocab\n");
        for t in &self.id_to_token {
            s.push_str(t);
            s.push('\n');
        }
        s
    }
    pub fn from_text(s: &str) -> Result<Bpe> {
        let mut bpe = Bpe::default();
        let mut section = "";
        for line in s.lines() {
            match line {
                "#merges" | "#vocab" => section = line,
                l if section == "#merges" => {
                    let (a, b) = l
                        .split_once(' ')
                        .ok_or_else(|| DsmlError::invalid(format!("bad merge line '{l}'")))?;
                    bpe.merges.push((a.into(), b.into()));
                }
                l if section == "#vocab" => bpe.id_to_token.push(l.into()),
                _ => return Err(DsmlError::invalid("BPE file must start with #merges")),
            }
        }
        if !bpe.id_to_token.iter().any(|t| t == UNK) {
            return Err(DsmlError::invalid("BPE vocab lacks <unk>"));
        }
        bpe.rebuild();
        Ok(bpe)
    }
}

/// WordPiece (greedy longest-match-first, continuation pieces prefixed with `##`).
#[derive(Clone, Debug, Default, dsml_derive::State)]
pub struct WordPiece {
    pub vocab: BTreeMap<String, usize>,
    pub max_chars_per_word: usize,
}
impl WordPiece {
    pub fn from_vocab(tokens: &[String]) -> Self {
        WordPiece {
            vocab: tokens
                .iter()
                .enumerate()
                .map(|(i, t)| (t.clone(), i))
                .collect(),
            max_chars_per_word: 100,
        }
    }
    /// Derive a WordPiece vocabulary from BPE merges learned on the corpus.
    pub fn train(corpus: &[String], vocab_size: usize) -> Self {
        let counts = word_counts(corpus);
        // each distinct word once: the pieces only depend on the word
        let distinct: Vec<String> = counts.iter().map(|(w, _)| w.clone()).collect();
        let bpe = Bpe::train_on_counts(counts, vocab_size);
        let mut toks: Vec<String> = vec![
            PAD.into(),
            UNK.into(),
            "[CLS]".into(),
            "[SEP]".into(),
            "[MASK]".into(),
        ];
        let mut set = std::collections::BTreeSet::new();
        // which vocabulary entries occur at the start of a word, and which inside one
        const WORDS: usize = 512;
        let threads = if distinct.len() > WORDS {
            dsml_core::parallel::default_threads()
        } else {
            1
        };
        let n = bpe.id_to_token.len();
        let parts = dsml_core::parallel::par_range(distinct.len().div_ceil(WORDS), threads, |b| {
            let mut used = vec![[false; 2]; n];
            let part = &distinct[b * WORDS..((b + 1) * WORDS).min(distinct.len())];
            let mut encoder = bpe.word_encoder();
            for w in part {
                for (i, &t) in encoder.encode(w).iter().enumerate() {
                    used[t][usize::from(i > 0)] = true;
                }
            }
            used
        });
        for (t, token) in bpe.id_to_token.iter().enumerate() {
            let piece = token.trim_end_matches(EOW);
            if piece.is_empty() {
                continue;
            }
            if parts.iter().any(|used| used[t][0]) {
                set.insert(piece.to_string());
            }
            if parts.iter().any(|used| used[t][1]) {
                set.insert(format!("##{piece}"));
            }
        }
        let chars: std::collections::BTreeSet<char> =
            distinct.iter().flat_map(|w| w.chars()).collect();
        for c in chars {
            set.insert(c.to_string());
            set.insert(format!("##{c}"));
        }
        toks.extend(set);
        Self::from_vocab(&toks)
    }
    pub fn tokenize_word(&self, w: &str) -> Vec<String> {
        let chars: Vec<char> = w.chars().collect();
        if chars.len() > self.max_chars_per_word {
            return vec![UNK.into()];
        }
        let mut out = vec![];
        let mut start = 0;
        while start < chars.len() {
            let mut end = chars.len();
            let mut found = None;
            while start < end {
                let sub: String = chars[start..end].iter().collect();
                let cand = if start > 0 { format!("##{sub}") } else { sub };
                if self.vocab.contains_key(&cand) {
                    found = Some(cand);
                    break;
                }
                end -= 1;
            }
            match found {
                Some(t) => {
                    out.push(t);
                    start = end;
                }
                None => return vec![UNK.into()],
            }
        }
        out
    }
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        words(text)
            .iter()
            .flat_map(|w| self.tokenize_word(w))
            .collect()
    }
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let unk = self.vocab.get(UNK).copied().unwrap_or(0);
        self.tokenize(text)
            .iter()
            .map(|t| *self.vocab.get(t).unwrap_or(&unk))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The incremental trainer must learn exactly the merges of a full recount per merge.
    #[test]
    fn bpe_matches_naive_recount() {
        let mut rng = dsml_core::Rng::new(3);
        let corpus: Vec<String> = (0..300)
            .map(|_| {
                (0..12)
                    .map(|_| {
                        let len = 1 + rng.gen_range(7);
                        (0..len)
                            .map(|_| (b'a' + rng.gen_range(5) as u8) as char)
                            .collect::<String>()
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let mut freq: HashMap<String, usize> = HashMap::new();
        for d in &corpus {
            for w in words(d) {
                *freq.entry(w).or_default() += 1;
            }
        }
        let mut seqs: Vec<(Vec<String>, usize)> = freq
            .into_iter()
            .map(|(w, f)| {
                let mut s: Vec<String> = w.chars().map(|c| c.to_string()).collect();
                s.push(EOW.into());
                (s, f)
            })
            .collect();
        let mut naive = vec![];
        for _ in 0..120 {
            let mut pairs: HashMap<(String, String), usize> = HashMap::new();
            for (s, f) in &seqs {
                for w in s.windows(2) {
                    *pairs.entry((w[0].clone(), w[1].clone())).or_default() += f;
                }
            }
            let Some(((a, b), c)) = pairs
                .into_iter()
                .max_by(|x, y| x.1.cmp(&y.1).then_with(|| y.0.cmp(&x.0)))
            else {
                break;
            };
            if c < 2 {
                break;
            }
            for (s, _) in seqs.iter_mut() {
                let mut out = vec![];
                let mut i = 0;
                while i < s.len() {
                    if i + 1 < s.len() && s[i] == a && s[i + 1] == b {
                        out.push(format!("{a}{b}"));
                        i += 2;
                    } else {
                        out.push(s[i].clone());
                        i += 1;
                    }
                }
                *s = out;
            }
            naive.push((a, b));
        }
        let bpe = Bpe::train(&corpus, 4 + 6 + naive.len());
        assert_eq!(bpe.merges, naive);
        // the id-based encoder agrees with the string tokeniser, unknown characters included
        let unk = bpe.vocab[UNK];
        for d in corpus.iter().take(50).chain([&"abcxe zza".to_string()]) {
            let want: Vec<usize> = bpe
                .tokenize(d)
                .iter()
                .map(|t| *bpe.vocab.get(t).unwrap_or(&unk))
                .collect();
            assert_eq!(bpe.encode(d), want);
        }
        let batch = bpe.encode_batch(&corpus);
        assert!(batch.iter().zip(&corpus).all(|(b, d)| *b == bpe.encode(d)));
    }
    #[test]
    fn bpe_and_wordpiece() {
        let corpus: Vec<String> = [
            "low lower lowest",
            "newer newest wider",
            "low low lower newest",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let bpe = Bpe::train(&corpus, 40);
        assert!(!bpe.merges.is_empty());
        let ids = bpe.encode("lower newest");
        assert_eq!(bpe.decode(&ids), "lower newest");
        assert!(bpe.tokenize_word("lowest").len() < "lowest".len() + 1);
        let unseen = bpe.encode("zzz");
        assert!(unseen.contains(&bpe.vocab[UNK]));
        let back = Bpe::from_text(&bpe.to_text()).unwrap();
        assert_eq!(back.encode("lower newest"), ids);
        let wp = WordPiece::train(&corpus, 40);
        let t = wp.tokenize("lowest");
        assert!(!t.is_empty() && !t.contains(&UNK.to_string()));
        assert_eq!(t.concat().replace("##", ""), "lowest");
        assert_eq!(wp.tokenize("lowq"), vec![UNK.to_string()]);
    }

    #[test]
    fn word_encoder_and_wordpiece_vocabulary_match_the_string_procedure() {
        let mut rng = dsml_core::Rng::new(9);
        let parts = [
            "an", "ba", "na", "s", "\u{e6}", "th", "er", "in", "'s", "-x", "7",
        ];
        let corpus: Vec<String> = (0..700)
            .map(|_| {
                let mut doc = String::new();
                for _ in 0..12 {
                    for _ in 0..1 + (rng.next_f64() * 4.0) as usize {
                        doc.push_str(parts[(rng.next_f64() * parts.len() as f64) as usize]);
                    }
                    doc.push(' ');
                }
                doc
            })
            .collect();
        let bpe = Bpe::train(&corpus, 150);
        let id = |t: &String| bpe.vocab.get(t).copied().unwrap_or(bpe.vocab[UNK]);
        for text in corpus
            .iter()
            .chain(&["qu\u{444}banana\u{e6}z thinner".to_string()])
        {
            let want: Vec<usize> = bpe.tokenize(text).iter().map(id).collect();
            assert_eq!(bpe.encode(text), want, "{text}");
        }
        let mut want = std::collections::BTreeSet::new();
        for w in corpus.iter().flat_map(|d| words(d)) {
            for (i, p) in bpe.tokenize_word(&w).iter().enumerate() {
                let p = p.trim_end_matches(EOW);
                if !p.is_empty() {
                    want.insert(format!("{}{p}", if i == 0 { "" } else { "##" }));
                }
            }
            for c in w.chars() {
                want.insert(c.to_string());
                want.insert(format!("##{c}"));
            }
        }
        let got = WordPiece::train(&corpus, 150).vocab;
        assert_eq!(got.len(), want.len() + 5);
        assert!(want.iter().enumerate().all(|(i, t)| got[t] == i + 5));
    }
}
