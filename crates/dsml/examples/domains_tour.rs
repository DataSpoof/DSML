//! One small task from each AI domain crate.
//! Run: `cargo run --release -p dsml --example domains_tour`

use dsml::core::Rng;

fn main() -> dsml::core::Result<()> {
    // time series: ARIMA forecast
    let y: Vec<f64> = (0..120)
        .map(|t| 10.0 + 0.3 * t as f64 + (t as f64 * 0.5).sin())
        .collect();
    let m = dsml::timeseries::arima::Arima::fit(&y, 1, 1, 0)?;
    println!(
        "[timeseries] ARIMA(1,1,0) next 3: {:?}",
        m.forecast(3)
            .iter()
            .map(|v| (v * 100.0).round() / 100.0)
            .collect::<Vec<_>>()
    );

    // graph: PageRank + Louvain
    let g = dsml::graph::Graph::from_edges(
        6,
        false,
        &[
            (0, 1, 1.0),
            (1, 2, 1.0),
            (0, 2, 1.0),
            (3, 4, 1.0),
            (4, 5, 1.0),
            (3, 5, 1.0),
            (2, 3, 1.0),
        ],
    )?;
    println!(
        "[graph] communities: {:?}",
        dsml::graph::community::louvain(&g, 0)
    );
    println!(
        "[graph] pagerank[2]: {:.3}",
        dsml::graph::algo::pagerank(&g, 0.85, 1e-10, 100)[2]
    );

    // probabilistic: HMM Viterbi
    let hmm = dsml::probabilistic::hmm::Hmm::new(
        vec![0.5, 0.5],
        vec![vec![0.9, 0.1], vec![0.1, 0.9]],
        vec![vec![0.9, 0.1], vec![0.1, 0.9]],
    )?;
    println!(
        "[probabilistic] viterbi: {:?}",
        hmm.viterbi(&[0, 0, 1, 1, 1, 0])?
    );

    // audio: pitch of a synthetic tone
    let tone = dsml::audio::dsp::tone(440.0, 0.1, 16000, 0.5);
    println!(
        "[audio] pitch ≈ {:.1} Hz",
        dsml::audio::dsp::estimate_pitch(&tone[..1024], 16000, 60.0, 1000.0).unwrap_or(0.0)
    );

    // vision: Otsu threshold + connected components
    let img = dsml::vision::Image::from_fn(16, 16, 1, |x, y, _| {
        if (x < 5 && y < 5) || (x > 10 && y > 10) {
            0.9
        } else {
            0.1
        }
    });
    let bin = dsml::vision::filter::threshold(&img, dsml::vision::filter::otsu_threshold(&img));
    println!(
        "[vision] objects found: {}",
        dsml::vision::detect::connected_components(&bin).1
    );

    // reinforcement learning: value iteration on a grid world
    let env = dsml::rl::env::GridWorld::new(4, 4, vec![5]);
    let (v, _) = dsml::rl::dp::value_iteration(&env, 0.9, 1e-6, 500);
    println!("[rl] V(start) = {:.3}", v[0]);

    // distributed: ring all-reduce across 4 threads
    let out = dsml::distributed::allreduce::all_reduce((0..4).map(|r| vec![r as f64; 3]).collect());
    println!("[distributed] all-reduce result: {:?}", out[0]);

    // NLP: BM25 search
    let docs = [
        "rust is a memory safe language",
        "python is popular for data science",
        "safe machine learning in rust",
    ];
    let bm =
        dsml::nlp::retrieval::Bm25::new(&docs.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    println!(
        "[nlp] best match for 'safe rust ml': {:?}",
        bm.search("safe rust ml", 1)
    );

    // generative: n-gram LM
    let corpus: Vec<Vec<String>> = ["the cat sat", "the dog sat", "a cat ran"]
        .iter()
        .map(|s| s.split(' ').map(String::from).collect())
        .collect();
    let mut lm = dsml::generative::ngram::NGramLm::new(2);
    lm.fit(&corpus);
    println!(
        "[generative] sample: {:?}",
        lm.generate(&["the".to_string()], 5, 1.0, 3)?
    );

    let _ = Rng::new(0);
    Ok(())
}
