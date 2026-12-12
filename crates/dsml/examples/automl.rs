//! AutoML: model-family search with Bayesian optimisation and a leaderboard.
//! Run: `cargo run --release -p dsml --example automl`

use dsml::automl::AutoML;
use dsml::prelude::*;

fn main() -> Result<()> {
    let (x, y) = dsml::data::datasets::make_moons(600, 0.25, 7);
    let mut auto = AutoML::new(20.0);
    auto.fit(&x, &y)?;
    if let Some(report) = &auto.report_ {
        println!("{}", report.render());
    }
    println!(
        "training accuracy of the selected model: {:.3}",
        auto.score(&x, &y)?
    );
    Ok(())
}
