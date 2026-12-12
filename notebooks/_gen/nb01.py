from nblib import md, py, rs, main

cells = [
    md("""## 1. Datasets and a first model
`dsml::data::datasets` generates the usual toy datasets. Every estimator implements the
`Estimator` trait (`fit`, `predict`, `predict_proba`, `score`), like scikit-learn."""),
    rs(r'''
use dsml::prelude::*;
use dsml::learn::linear::LogisticRegression;

let (x, y) = dsml::data::datasets::make_classification(800, 8, 5, 2, 1.0, 0);
let split = train_test_split(&x, &y, 0.25, true, Some(0))?;
let mut clf = LogisticRegression::default();
clf.fit(&split.x_train, &split.y_train)?;
println!("train shape {:?}, test shape {:?}", split.x_train.shape(), split.x_test.shape());
println!("test accuracy: {:.3}", clf.score(&split.x_test, &split.y_test)?);
let proba = clf.predict_proba(&split.x_test)?;
println!("P(class 1) of the first 5 test rows: {:?}",
         (0..5).map(|i| (proba.get(i, 1) * 1000.0).round() / 1000.0).collect::<Vec<_>>());
'''),
    md("""## 2. Compare many estimators
The registry builds any estimator by name, so a model comparison is a loop. The scores come back
to Python through `nb::emit` and are plotted with matplotlib."""),
    rs(r'''
use dsml::prelude::*;

let (x, y) = dsml::data::datasets::make_moons(600, 0.25, 1);
let names = ["LogisticRegression", "GaussianNB", "KNeighborsClassifier", "DecisionTreeClassifier",
             "RandomForestClassifier", "ExtraTreesClassifier", "GradientBoostingClassifier",
             "HistGradientBoostingClassifier", "SVC", "MLPClassifier"];
let mut scores = vec![];
for name in names {
    let est = dsml::make_estimator(name, &Params::new())?;
    let cv = cross_val_score(est.as_ref(), &x, &y, 5, "accuracy")?;
    let mean = cv.iter().sum::<f64>() / cv.len() as f64;
    println!("{name:<32} 5-fold accuracy {mean:.3}");
    scores.push(mean);
}
nb::emit("names", &names);
nb::emit("scores", &scores);
println!("{} estimators are registered in total", dsml::estimator_names().len());
'''),
    py('''
plt.barh(rs["names"], rs["scores"], color="#4c72b0")
plt.xlim(0.75, 1.0); plt.xlabel("5-fold CV accuracy (make_moons)"); plt.tight_layout(); plt.show()
'''),
    md("""## 3. Pipelines and grid search
`Pipeline` chains transformers and a final model; parameters are addressed as `step__param`.
`GridSearchCV` searches a grid built with `param_grid`."""),
    rs(r'''
use dsml::prelude::*;
use dsml::core::params::param_grid;
use dsml::learn::model_selection::GridSearchCV;
use dsml::learn::preprocessing::StandardScaler;
use dsml::learn::svm::SVC;

let (x, y) = dsml::data::datasets::make_circles(500, 0.1, 0.5, 3);
let pipe = Pipeline::new(Box::new(SVC::default())).step("scale", Box::new(StandardScaler::new()));
let grid = param_grid(&[
    ("model__c", vec![0.1.into(), 1.0.into(), 10.0.into()]),
    // gamma takes "scale", "auto" or a number written as a string, as in scikit-learn
    ("model__gamma", vec!["scale".into(), "1.0".into(), "5.0".into()]),
]);
let mut search = GridSearchCV::new(Box::new(pipe), grid);
search.fit(&x, &y)?;
println!("best params: {:?}", search.core.best_params_);
println!("best CV accuracy: {:.3}", search.core.best_score_);
for row in &search.core.cv_results_ {
    println!("  {:?} -> {:.3}", row.params, row.mean_test_score);
}
'''),
    md("""## 4. Metrics
`dsml::evaluation` has the scikit-learn metric set, including curves for plotting."""),
    rs(r'''
use dsml::prelude::*;
use dsml::evaluation::classification as m;
use dsml::learn::ensemble::RandomForestClassifier;

let (x, y) = dsml::data::datasets::make_classification(1000, 10, 6, 2, 0.8, 5);
let s = train_test_split(&x, &y, 0.3, true, Some(1))?;
let mut rf = RandomForestClassifier::default();
rf.fit(&s.x_train, &s.y_train)?;
let pred = rf.predict(&s.x_test)?;
let p1 = rf.predict_proba(&s.x_test)?.col(1);
println!("{}", m::classification_report(&s.y_test, &pred)?);
println!("ROC AUC {:.3}, MCC {:.3}", m::roc_auc_score(&s.y_test, &p1, 1.0)?, m::matthews_corrcoef(&s.y_test, &pred)?);
let (fpr, tpr, _) = m::roc_curve(&s.y_test, &p1, 1.0)?;
nb::emit("fpr", &fpr);
nb::emit("tpr", &tpr);
'''),
    py('''
plt.figure(figsize=(4, 4))
plt.plot(rs["fpr"], rs["tpr"], label="random forest"); plt.plot([0, 1], [0, 1], "k--", lw=0.8)
plt.xlabel("false positive rate"); plt.ylabel("true positive rate"); plt.legend(); plt.show()
'''),
    md("## 5. Clustering and dimensionality reduction"),
    rs(r'''
use dsml::prelude::*;
use dsml::core::Clusterer;
use dsml::learn::cluster::{KMeans, Dbscan, GaussianMixture};
use dsml::learn::decomposition::PCA;

let (x, truth, _centers) = dsml::data::datasets::make_blobs(450, 6, 3, 1.2, 4);
let truth: Vec<i64> = truth.iter().map(|&v| v as i64).collect();
let mut pca = PCA::new(2);
let z = pca.fit_transform(&x, None)?;
println!("explained variance ratio: {:?}", pca.explained_variance_ratio_);
let mut km = KMeans::new(3);
let labels = km.fit_predict(&x)?;
println!("k-means ARI {:.3}, silhouette {:.3}",
         dsml::evaluation::clustering::adjusted_rand_score(&truth, &labels)?,
         dsml::evaluation::clustering::silhouette_score(&x, &labels)?);
let mut gm = GaussianMixture::new(3);
let gl = gm.fit_predict(&x)?;
println!("GMM ARI {:.3}", dsml::evaluation::clustering::adjusted_rand_score(&truth, &gl)?);
nb::emit("z", &z.to_rows());
nb::emit("labels", &labels);
'''),
    py('''
z = np.array(rs["z"])
plt.figure(figsize=(4.5, 4))
plt.scatter(z[:, 0], z[:, 1], c=rs["labels"], s=8, cmap="viridis")
plt.title("PCA projection coloured by k-means cluster"); plt.show()
'''),
    md("""## 6. Saving a signed model
Models are saved in the declarative DSMF format (no pickle: loading never runs code) and can be
signed. A tampered or unsigned file is rejected by `load_verified`."""),
    rs(r'''
use dsml::prelude::*;
use dsml::backend::{MLBackend, RustBackend};
use dsml::security::Signer;

let (x, y) = dsml::data::datasets::make_moons(300, 0.2, 0);
// RustBackend wraps any registered estimator and can save it (optionally signed)
let mut model = RustBackend::new("GradientBoostingClassifier", &Params::new())?;
model.fit(&x, &y)?;
let signer = Signer::new("notebook-key", b"a-notebook-signing-key-32-bytes!!")?;
let path = std::env::temp_dir().join("nb_gb.dsmf");
model.save(&path, Some(&signer))?;
let back = RustBackend::load(&path, Some(&signer))?;
assert_eq!(back.predict(&x)?, model.predict(&x)?);
println!("saved and verified {} ({} bytes)", path.display(), std::fs::metadata(&path)?.len());

let mut bytes = std::fs::read(&path)?;
let n = bytes.len();
bytes[n / 2] ^= 1;
std::fs::write(&path, bytes)?;
println!("tampered file rejected: {}", RustBackend::load(&path, Some(&signer)).is_err());
'''),
]

main("01_classical_ml", "Classical machine learning",
     """Estimators, pipelines, model selection, metrics, clustering and signed persistence: the
scikit-learn replacement part of DSML (`dsml::learn`, `dsml::evaluation`, `dsml::data`).""", cells)
