from nblib import md, py, rs, main

TEXT = r'''
let text = "Rust is a systems programming language focused on safety and speed. \
Machine learning libraries in Rust avoid whole classes of memory bugs. \
DSML brings classical machine learning, deep learning and language models to Rust. \
Safe model files cannot execute code when they are loaded. \
The library also signs model files so that tampering is detected.";
'''

cells = [
    md("## 1. Tokenising, normalising and stemming"),
    rs(TEXT + r'''
use dsml::nlp::text::{sentences, word_tokenize, remove_stopwords, ngrams, normalize};
use dsml::nlp::stem::porter_stem;

let sents = sentences(text);
println!("{} sentences; first: {:?}", sents.len(), sents[0]);
let toks = word_tokenize(&normalize(&sents[1]));
println!("tokens:          {:?}", toks);
let content = remove_stopwords(&toks);
println!("no stopwords:    {:?}", content);
println!("stems:           {:?}", content.iter().map(|w| porter_stem(w)).collect::<Vec<_>>());
println!("bigrams:         {:?}", &ngrams(&content, 2)[..3]);
'''),
    md("""## 2. Subword tokenisers: BPE and WordPiece
Both are trained from a corpus. BPE models can be saved as plain text and reloaded."""),
    rs(r'''
use dsml::nlp::subword::{Bpe, WordPiece};

let corpus: Vec<String> = ["low lower lowest newer newest wider widest",
    "the newest model is lower in error", "lowering the loss is the goal",
    "wide models and narrow models"].iter().map(|s| s.to_string()).collect();
let bpe = Bpe::train(&corpus, 60);
println!("BPE vocab size {}", bpe.vocab_size());
println!("BPE tokens of 'lowest newest': {:?}", bpe.tokenize("lowest newest"));
let ids = bpe.encode("lowest newest");
println!("ids {:?} -> decoded {:?}", ids, bpe.decode(&ids));
let reloaded = Bpe::from_text(&bpe.to_text())?;
println!("reloaded tokenizer agrees: {}", reloaded.encode("lowest newest") == ids);
let wp = WordPiece::train(&corpus, 60);
println!("WordPiece tokens of 'lowering widest': {:?}", wp.tokenize("lowering widest"));
'''),
    md("""## 3. Text classification
`TextClassifier` is TF-IDF (word uni- and bigrams) plus logistic regression; it predicts string
labels and probabilities."""),
    rs(r'''
use dsml::nlp::classify::TextClassifier;

let s = |v: &[&str]| v.iter().map(|x| x.to_string()).collect::<Vec<String>>();
let docs = s(&["the match ended with a late goal", "the striker scored twice", "the team won the league",
    "the coach praised the defence", "a penalty decided the final",
    "the central bank raised interest rates", "stocks fell after the earnings report",
    "inflation slowed this quarter", "the company reported record profit", "bond yields climbed again",
    "the new phone has a faster chip", "the update fixes a security bug", "developers released a new compiler",
    "the laptop battery lasts all day", "the app now supports offline mode"]);
let labels = s(&["sport", "sport", "sport", "sport", "sport", "finance", "finance", "finance", "finance", "finance",
    "tech", "tech", "tech", "tech", "tech"]);
let mut clf = TextClassifier::default();
clf.fit(&docs, &labels)?;
let tests = s(&["the goalkeeper saved a penalty", "profit and revenue rose", "a security patch for the compiler"]);
for (t, p) in tests.iter().zip(clf.predict_proba(&tests)?) {
    let best = p.iter().cloned().fold(("".to_string(), 0.0), |a, b| if b.1 > a.1 { b } else { a });
    println!("{t:<40} -> {} ({:.2})", best.0, best.1);
}
'''),
    md("## 4. Word embeddings (skip-gram Word2Vec with negative sampling)"),
    rs(r'''
use dsml::nlp::embeddings::Word2Vec;

let mut corpus = vec![];
let animals = ["cat", "dog", "horse", "cow"];
let fruits = ["apple", "banana", "mango", "pear"];
let mut rng = dsml::core::Rng::new(0);
for _ in 0..400 {
    let a = animals[rng.gen_range(4)];
    let f = fruits[rng.gen_range(4)];
    corpus.push(format!("the {a} runs and the {a} sleeps in the barn"));
    corpus.push(format!("i eat a sweet {f} and a ripe {f} for lunch"));
}
let mut w2v = Word2Vec::default();
w2v.dim = 24;
w2v.epochs = 5;
w2v.fit(&corpus)?;
println!("most similar to 'cat':   {:?}", w2v.most_similar("cat", 3));
println!("most similar to 'mango': {:?}", w2v.most_similar("mango", 3));
println!("sim(cat, dog) = {:.3}   sim(cat, banana) = {:.3}",
         w2v.similarity("cat", "dog").unwrap(), w2v.similarity("cat", "banana").unwrap());
let words = ["cat", "dog", "horse", "cow", "apple", "banana", "mango", "pear"];
nb::emit("words", &words);
nb::emit("vecs", &words.iter().map(|w| w2v.vector(w).unwrap().to_vec()).collect::<Vec<_>>());
'''),
    py(r'''
V = np.array(rs["vecs"]); V = V - V.mean(0)
U, S, Vt = np.linalg.svd(V, full_matrices=False); Z = U[:, :2] * S[:2]
plt.figure(figsize=(4.5, 4)); plt.scatter(Z[:, 0], Z[:, 1])
for w, (a, b) in zip(rs["words"], Z): plt.annotate(w, (a, b))
plt.title("Word2Vec vectors (2-D PCA)"); plt.show()
'''),
    md("## 5. Topic modelling (LDA), keywords and summaries"),
    rs(TEXT + r'''
use dsml::nlp::topics::Lda;
use dsml::nlp::extract::{rake, textrank_keywords, summarize};

let mut docs = vec![];
for i in 0..60 {
    docs.push(if i % 2 == 0 { "goal match team striker league coach goal team".to_string() }
              else { "market stock price profit bank rates stock market".to_string() });
}
let mut lda = Lda::new(2);
lda.fit(&docs);
for k in 0..2 { println!("topic {k}: {:?}", lda.top_words(k, 4)); }
println!("topic mix of 'the striker scored a goal': {:?}", lda.transform("the striker scored a goal")
    .iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>());
println!("RAKE keywords:     {:?}", rake(text, 3).iter().map(|k| &k.0).collect::<Vec<_>>());
println!("TextRank keywords: {:?}", textrank_keywords(text, 3, 5).iter().map(|k| &k.0).collect::<Vec<_>>());
println!("2-sentence summary: {:?}", summarize(text, 2));
'''),
    md("## 6. Search, similarity, sentiment and tagging"),
    rs(r'''
use dsml::nlp::retrieval::{Bm25, levenshtein, jaccard};
use dsml::nlp::sentiment::polarity;
use dsml::nlp::tagging::{PerceptronTagger, bio_spans};

let docs: Vec<String> = ["how to train a random forest", "loading parquet files quickly",
    "signing model artifacts for safety", "gradient boosting with histograms"].iter().map(|s| s.to_string()).collect();
let bm = Bm25::new(&docs);
for q in ["boosting trees", "signed model artifacts"] {
    let (i, score) = bm.search(q, 1)[0];
    println!("BM25 '{q}' -> {:?} (score {score:.2})", docs[i]);
}
println!("levenshtein(kitten, sitting) = {}, jaccard = {:.2}", levenshtein("kitten", "sitting"), jaccard("the cat sat", "the cat ran"));
for t in ["I love this library, it is excellent!", "This is terrible and slow.", "The file has three columns."] {
    let s = polarity(t);
    println!("sentiment {:<40} {:+.2} {}", t, s.compound, s.label);
}
// a named-entity tagger trained on a few BIO-tagged sentences
let sent = |w: &str, t: &str| (w.split(' ').map(String::from).collect::<Vec<_>>(), t.split(' ').map(String::from).collect::<Vec<_>>());
let data = vec![
    sent("Alice lives in Paris", "B-PER O O B-LOC"), sent("Bob moved to Berlin", "B-PER O O B-LOC"),
    sent("Carol visited Rome", "B-PER O B-LOC"), sent("Dave works in London", "B-PER O O B-LOC"),
    sent("Eve flew to Madrid", "B-PER O O B-LOC"), sent("Frank stayed in Oslo", "B-PER O O B-LOC"),
];
let mut tagger = PerceptronTagger::default();
tagger.train(&data, 20, 0);
let words: Vec<String> = "Grace lives in Vienna".split(' ').map(String::from).collect();
let tags = tagger.tag(&words);
println!("tags {:?} -> entities {:?}", tags, bio_spans(&tags));
'''),
    md("""## 7. Hugging Face `tokenizer.json`
`HfTokenizer` loads a Hugging Face tokenizer file (BPE, WordPiece or Unigram) in pure Rust. If the
`tokenizers` Python package is installed, a small BPE tokenizer is trained with it and the two
implementations are compared."""),
    py(r'''
try:
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    tk = Tokenizer(models.BPE(unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator(["safe machine learning in rust", "rust makes memory safety the default",
                            "learning to rank with gradient boosting"] * 20,
                           trainers.BpeTrainer(vocab_size=120, special_tokens=["[UNK]"]))
    tk.save(".nbdata/tokenizer.json")
    sample = "safe learning with rust"
    hf_ids = tk.encode(sample).ids
    print("tokenizers (Python) ids:", hf_ids, "decoded:", repr(tk.decode(hf_ids)))
except ImportError:
    print("tokenizers not installed; the next cell will skip")
'''),
    rs(r'''
use dsml::nlp::hf_tokenizer::HfTokenizer;
if std::path::Path::new(".nbdata/tokenizer.json").exists() {
    let tok = HfTokenizer::from_file(".nbdata/tokenizer.json")?;
    let ids = tok.encode("safe learning with rust", false)?;
    println!("DSML (Rust) ids:         {:?}", ids);
    println!("decoded: {:?}", tok.decode(&ids, true));
    nb::emit("dsml_ids", &ids);
}
'''),
    py(r'''
if "dsml_ids" in rs and "hf_ids" in dir():
    print("identical ids:", rs["dsml_ids"] == hf_ids)
'''),
]

main("05_nlp", "Natural language processing",
     """`dsml::nlp`: tokenisation, stemming, BPE and WordPiece, text classification, Word2Vec, LDA topic
models, keyword extraction and summaries, BM25 search, sentiment, sequence tagging and Hugging Face
tokenizers.""", cells)
