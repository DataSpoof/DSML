"""Meta-models, clustering, dimensionality reduction, anomalies, preprocessing, selection, tuning, explanations."""
from common import USES, book, fill, load, md, py, rs

M, CL, DR, AN, PP, FS, MS, EX = ("03_ensembles_and_meta", "04_clustering", "05_dimensionality_reduction", "06_anomaly_detection",
                                 "07_preprocessing", "08_feature_selection", "09_model_selection", "10_explainability")
SCALE = "use dsml::learn::preprocessing::StandardScaler;\n"
SPLIT = "let s = train_test_split(&x, &y, 0.25, @STRAT@, Some(42))?;\n"


def ld(ds, target, strat=None, columns=None):
    return load(ds, target, columns) + ("" if strat is None else SPLIT.replace("@STRAT@", "true" if strat else "false"))


BARS = '''
names, scores = zip(*rs["scores"])
bars = plt.barh(names, scores, color=["#4c72b0"] * (len(names) - 1) + ["#dd8452"]); plt.bar_label(bars, fmt=" %.3f")
plt.xlabel("@X@"); plt.xlim(@LO@, max(scores) * 1.05); plt.gca().invert_yaxis(); plt.tight_layout(); plt.show()'''

# ================================ 03 ensembles and meta ================================
book(M, "bagging", "Bagging", "dsml::learn::ensemble::BaggingModel",
     "Trains many copies of one model, each on a random sample of the rows, and averages them. Averaging cancels the noise that a single unstable model picks up.",
     "your base model is accurate but jumpy, such as a deep tree.", "the base model is already stable (linear models gain almost nothing).", "breast_cancer",
     [md("## One tree against fifty\n\nFive-fold cross-validation, same data, same tree settings."),
      rs(USES + "use dsml::learn::{ensemble::BaggingModel, tree::DecisionTreeClassifier};\n\n" + ld("breast_cancer", "diagnosis") + '''
let mean = |v: Vec<f64>| v.iter().sum::<f64>() / v.len() as f64;
let mut scores = vec![("one tree".to_string(), mean(cross_val_score(&DecisionTreeClassifier::new(), &x, &y, 5, "accuracy")?))];
for n in [5, 15, 50] {
    let mut bag = BaggingModel::new(Box::new(DecisionTreeClassifier::new()), n);
    bag.random_state = Some(0);
    scores.push((format!("{n} bagged trees"), mean(cross_val_score(&bag, &x, &y, 5, "accuracy")?)));
}
for (n, v) in &scores { println!("{n:<16} accuracy {v:.3}"); }
nb::emit("scores", &scores);'''), py(fill(BARS, X="5-fold accuracy", LO=0.85))],
     ["Bag `LogisticRegression` instead of a tree. Does it help?", "Set `max_features` to 0.3, so that each tree sees only some columns. You have almost built a random forest."],
     [("n_estimators", "Number of copies."), ("max_samples", "Share of rows per copy."), ("max_features", "Share of columns per copy."), ("bootstrap", "Draw rows with replacement.")])
TEAM = '''let team = || -> Result<Vec<(String, Box<dyn Estimator>)>> {
    let scaled = |name: &str| -> Result<Box<dyn Estimator>> {
        Ok(Box::new(Pipeline::new(dsml::make_estimator(name, &Params::new())?).step("scale", Box::new(StandardScaler::new()))))
    };
    Ok(vec![("logistic".into(), scaled("LogisticRegression")?), ("neighbours".into(), scaled("KNeighborsClassifier")?),
            ("forest".into(), dsml::make_estimator("RandomForestClassifier", &params!{"random_state" => 0})?)])
};
let mean = |v: Vec<f64>| v.iter().sum::<f64>() / v.len() as f64;
let mut scores = vec![];
for (name, m) in team()? { scores.push((name, mean(cross_val_score(m.as_ref(), &x, &y, 5, "accuracy")?))); }
'''
book(M, "voting", "Voting ensemble", "dsml::learn::ensemble::VotingModel",
     "Asks several *different* models and combines their answers: by majority (`hard`) or by averaging their probabilities (`soft`).",
     "you have a few good models that make different mistakes.", "one model is far better than the rest: the others only dilute it.", "breast_cancer",
     [md("## Three opinions and a vote"), rs(USES + SCALE + "use dsml::learn::ensemble::VotingModel;\n\n" + ld("breast_cancer", "diagnosis") + TEAM + '''scores.push(("soft vote".to_string(), mean(cross_val_score(&VotingModel::classifier(team()?, "soft"), &x, &y, 5, "accuracy")?)));
for (n, v) in &scores { println!("{n:<12} accuracy {v:.3}"); }
nb::emit("scores", &scores);'''), py(fill(BARS, X="5-fold accuracy", LO=0.9))],
     ["Switch to `hard` voting.", "Give the best model a weight of 2 with the `weights` field."],
     [("voting", "`hard` counts votes, `soft` averages probabilities."), ("weights", "Trust some members more.")])
book(M, "stacking", "Stacking", "dsml::learn::ensemble::StackingModel",
     "Like voting, but a final model *learns* how much to trust each member. It is trained on predictions the members made for rows they had not seen, so it cannot be fooled by over-fitting.",
     "members have different strengths and you have enough data for one more model.", "the data is small, or the extra accuracy is not worth the complexity.", "breast_cancer",
     [md("## Learn the best combination"), rs(USES + SCALE + "use dsml::learn::{ensemble::StackingModel, linear::LogisticRegression};\n\n" + ld("breast_cancer", "diagnosis") + TEAM + '''let mut stack = StackingModel::new(team()?, Box::new(LogisticRegression::default()));
stack.random_state = Some(0);
scores.push(("stacked".to_string(), mean(cross_val_score(&stack, &x, &y, 5, "accuracy")?)));
for (n, v) in &scores { println!("{n:<12} accuracy {v:.3}"); }
nb::emit("scores", &scores);'''), py(fill(BARS, X="5-fold accuracy", LO=0.9))],
     ["Set `passthrough` so that the final model also sees the original columns.", "Is the gain larger than the spread between folds? Print the five scores to find out."],
     [("final_estimator", "The model that learns the combination."), ("cv", "Folds used to make honest member predictions."), ("passthrough", "Also pass on the original columns.")])
book(M, "probability_calibration", "Probability calibration", "dsml::learn::calibration::CalibratedClassifierCV",
     "Many classifiers rank cases well but report probabilities that are too bold or too timid. Calibration learns a correction, so that \"70%\" really happens about 70% of the time.",
     "you act on the probabilities themselves: risk, pricing, triage.", "you only need the ranking or the class.", "breast_cancer",
     [md("## Are the probabilities honest?\n\nNaive Bayes is a famous offender: it treats related measurements as independent evidence and becomes far too sure. **Brier score** and **expected calibration error** are both better when lower."),
      rs(USES + "use dsml::learn::{calibration::CalibratedClassifierCV, naive_bayes::GaussianNB};\nuse dsml::evaluation::calibration::{brier_score, calibration_curve, expected_calibration_error};\n\n" + load("breast_cancer", "diagnosis") + '''let s = train_test_split(&x, &y, 0.5, true, Some(1))?;
let mut raw = GaussianNB::default();
raw.fit(&s.x_train, &s.y_train)?;
let mut sig = CalibratedClassifierCV::new(Box::new(GaussianNB::default()), "sigmoid", 5);
sig.fit(&s.x_train, &s.y_train)?;
let mut iso = CalibratedClassifierCV::new(Box::new(GaussianNB::default()), "isotonic", 5);
iso.fit(&s.x_train, &s.y_train)?;
// class 1 is "malignant"
for (name, p) in [("raw", raw.predict_proba(&s.x_test)?.col(1)), ("sigmoid", sig.predict_proba(&s.x_test)?.col(1)), ("isotonic", iso.predict_proba(&s.x_test)?.col(1))] {
    println!("{name:<9} Brier score {:.4}, expected calibration error {:.4}", brier_score(&s.y_test, &p, 1.0), expected_calibration_error(&s.y_test, &p, 1.0, 10));
    nb::emit(name, &(p.clone(), calibration_curve(&s.y_test, &p, 1.0, 6)));
}'''), py('''
fig, ax = plt.subplots(1, 2, figsize=(11, 3.7))
for k in ["raw", "sigmoid", "isotonic"]:
    p, curve = rs[k]
    ax[0].hist(p, bins=20, histtype="step", lw=2, label=k); ax[1].plot([c[0] for c in curve], [c[1] for c in curve], "o-", label=k)
ax[0].set_xlabel("predicted probability of cancer"); ax[0].set_ylabel("patients"); ax[1].plot([0, 1], [0, 1], "k--", lw=1)
ax[1].set_xlabel("predicted probability"); ax[1].set_ylabel("actual share"); ax[1].legend(); plt.tight_layout(); plt.show()''')],
     ["Calibrate a random forest. Does it need it?", "Which method would you use with only 50 calibration rows? (Sigmoid has two parameters; isotonic has many.)"],
     [("method", "`sigmoid` (two parameters, safe with little data) or `isotonic` (flexible)."), ("cv", "Folds used to get honest scores.")])
for slug, title, ty, what, good, bad in [
    ("one_vs_rest", "One-vs-rest", "OneVsRestClassifier", "Turns any two-class model into a many-class model by training one \"this class or not?\" model per class and picking the most confident.", "your favourite model only handles two classes, or you want one readable model per class.", "there are very many classes with few rows each."),
    ("one_vs_one", "One-vs-one", "OneVsOneClassifier", "Turns any two-class model into a many-class model by training one model for *every pair* of classes and letting them vote.", "training cost grows quickly with rows (as for kernel SVMs), since each model sees only two classes.", "there are many classes: 100 classes need 4,950 models."),
]:
    book(M, slug, title, "dsml::learn::calibration::" + ty, what, good, bad, "digits",
         [md("## Ten digits from two-class models"), rs(USES + "use dsml::learn::{calibration::%s, svm::LinearSVC};\nuse dsml::evaluation::classification::confusion_matrix;\n\n" % ty + ld("digits", "digit", True) + '''let start = std::time::Instant::now();
let mut model = %s::new(Box::new(LinearSVC::new(0.01)));
model.fit(&s.x_train, &s.y_train)?;
println!("test accuracy {:.3}, trained in {:.2} s", model.score(&s.x_test, &s.y_test)?, start.elapsed().as_secs_f64());
let cm = confusion_matrix(&s.y_test, &model.predict(&s.x_test)?)?.1.to_rows();
nb::emit("cm", &cm);''' % ty), py('''
cm = np.array(rs["cm"]); plt.figure(figsize=(4.6, 4)); plt.imshow(np.log1p(cm), cmap="Blues")
for i in range(10):
    for j in range(10):
        if cm[i, j]: plt.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > 20 else "black", fontsize=8)
plt.xticks(range(10)); plt.yticks(range(10)); plt.xlabel("predicted"); plt.ylabel("true"); plt.tight_layout(); plt.show()''')],
         ["How many models does each strategy train for ten digits?", "Swap in `LogisticRegression` as the base model."], [("estimator", "The two-class model to copy.")])
book(M, "multi_output_regression", "Multi-output regression", "dsml::learn::calibration::MultiOutputRegressor",
     "Predicts several numbers at once by training one copy of a model per target.",
     "you have several targets and a model that only predicts one.", "the targets strongly depend on each other: separate copies cannot share that knowledge.", "linnerud",
     [md("## Three body measurements from three exercises\n\nWith 20 people we test by leaving one person out at a time."),
      rs(USES + '''use dsml::learn::{calibration::MultiOutputRegressor, linear::Ridge};

let df = read_csv("../data/linnerud.csv", &CsvOptions::default())?;
let x = df.to_matrix(Some(&["chinups", "situps", "jumps"]))?;
let names = ["weight", "waist", "pulse"];
let y = df.to_matrix(Some(&names))?;
let mut pred = Matrix::zeros(20, 3);
let mut guess = Matrix::zeros(20, 3);
for i in 0..20 {
    let rest: Vec<usize> = (0..20).filter(|&j| j != i).collect();
    let mut m = MultiOutputRegressor::new(Box::new(Ridge::new(1000.0)));
    m.fit_multi(&x.select_rows(&rest), &y.select_rows(&rest))?;
    pred.row_mut(i).copy_from_slice(m.predict_multi(&x.select_rows(&[i]))?.row(0));
    guess.row_mut(i).copy_from_slice(&y.select_rows(&rest).col_means());
}
use dsml::evaluation::regression::mean_absolute_error;
for (j, n) in names.iter().enumerate() {
    println!("{n:<7} mean error {:.2} (guessing the average: {:.2})", mean_absolute_error(&y.col(j), &pred.col(j))?, mean_absolute_error(&y.col(j), &guess.col(j))?);
}
nb::emit("y", &y.to_rows()); nb::emit("pred", &pred.to_rows());'''), py('''
y, p = np.array(rs["y"]), np.array(rs["pred"]); fig, ax = plt.subplots(1, 3, figsize=(11, 3.4))
for j, n in enumerate(["weight", "waist", "pulse"]):
    ax[j].scatter(y[:, j], p[:, j]); l = [y[:, j].min(), y[:, j].max()]; ax[j].plot(l, l, "k--", lw=1); ax[j].set_title(n); ax[j].set_xlabel("true")
ax[0].set_ylabel("predicted"); plt.tight_layout(); plt.show()''')],
     ["Pulse is barely predictable here. Is that a fault of the model or of the data?", "Try `alpha` 1.0 and see how a weaker penalty over-fits 19 people."], [("estimator", "The model copied for each target.")])
book(M, "self_training", "Self-training", "dsml::learn::semi_supervised::SelfTrainingClassifier",
     "Trains on the few labelled rows, labels the unlabelled rows it is *sure* about, adds them to the training set, and repeats.",
     "labels are scarce and your classifier gives honest probabilities.", "early mistakes would be costly: the model then teaches itself its own errors.", "breast_cancer",
     [md("## From 20 labelled biopsies to all of them\n\nUnlabelled rows carry the label `-1`."),
      rs(USES + SCALE + "use dsml::learn::{semi_supervised::SelfTrainingClassifier, linear::LogisticRegression};\n\n" + ld("breast_cancer", "diagnosis", True) + '''let z = StandardScaler::new().fit_transform(&s.x_train, None)?;
let mut scaler = StandardScaler::new();
scaler.fit(&s.x_train, None)?;
let test = scaler.transform(&s.x_test)?;
let mut rows = vec![];
for known in [10usize, 20, 40, 80] {
    let partial: Vec<f64> = s.y_train.iter().enumerate().map(|(i, &v)| if i < known { v } else { -1.0 }).collect();
    let mut few = LogisticRegression::default();
    few.fit(&z.select_rows(&(0..known).collect::<Vec<_>>()), &s.y_train[..known])?;
    let mut st = SelfTrainingClassifier::new(Box::new(LogisticRegression::default()), 0.95);
    st.fit(&z, &partial)?;
    let (a, b) = (few.score(&test, &s.y_test)?, st.score(&test, &s.y_test)?);
    println!("{known:>3} labels: labelled rows only {a:.3}, self-training {b:.3} ({} rows labelled by the model)", st.labeled_iter_.iter().filter(|&&i| i > 0).count());
    rows.push((known, a, b));
}
nb::emit("rows", &rows);'''), py('''
k, a, b = zip(*rs["rows"]); plt.plot(k, a, "s--", label="labelled rows only"); plt.plot(k, b, "o-", label="self-training")
plt.xlabel("labelled biopsies"); plt.ylabel("test accuracy"); plt.legend(); plt.tight_layout(); plt.show()''')],
     ["Self-training does not always help. Lower the threshold to 0.7 and watch what happens.", "Compare with label propagation in `02_classification`."],
     [("threshold", "How sure the model must be before it labels a row."), ("max_iter", "Maximum number of rounds.")])

# ================================ 04 clustering ================================
CLUSTER = USES + '''use dsml::core::Clusterer;
use dsml::learn::{cluster::@TY@, decomposition::PCA, preprocessing::StandardScaler};
use dsml::evaluation::clustering::{adjusted_rand_score, silhouette_score};

''' + '''@LOAD@let x = StandardScaler::new().fit_transform(&x, None)?; // equal say for every column
let truth: Vec<i64> = y.iter().map(|&v| v as i64).collect(); // used only to grade the result

@BUILD@
let labels = model.fit_predict(&x)?;
let found = labels.iter().filter(|&&l| l >= 0).collect::<std::collections::BTreeSet<_>>().len();
println!("{found} clusters found, {} points left out as noise", labels.iter().filter(|&&l| l < 0).count());
println!("agreement with the true groups (adjusted Rand, 1 = identical, 0 = chance): {:.3}", adjusted_rand_score(&truth, &labels)?);
if found > 1 { println!("silhouette (how separate the clusters are, -1 to 1): {:.3}", silhouette_score(&x, &labels)?); }
@EXTRA@nb::emit("z", &PCA::new(2).fit_transform(&x, None)?.to_rows()); // two axes, for plotting
nb::emit("labels", &labels); nb::emit("truth", &truth);
'''
CPLOT = '''
z, lab = np.array(rs["z"]), np.array(rs["labels"]); fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
ax[0].scatter(*z.T, c=np.where(lab < 0, np.nan, lab), cmap="tab10", s=20, plotnonfinite=False); ax[0].scatter(*z[lab < 0].T, c="lightgrey", marker="x", s=20)
ax[0].set_title("found by the algorithm (grey x = noise)"); ax[1].scatter(*z.T, c=rs["truth"], cmap="tab10", s=20); ax[1].set_title("true groups")
for a in ax: a.set_xlabel("PCA axis 1")
ax[0].set_ylabel("PCA axis 2"); plt.tight_layout(); plt.show()'''
ELBOW = '''
let mut rows = vec![];
for k in 2..=8 { let mut m = KMeans::new(k); m.random_state = Some(0); let l = m.fit_predict(&x)?; rows.push((k, m.inertia_, silhouette_score(&x, &l)?)); }
nb::emit("rows", &rows);
'''


def cluster(slug, title, ty, what, good, bad, ds, target, build, settings, tries, extra="", more=(), columns=None):
    book(CL, slug, title, "dsml::learn::cluster::" + ty, what, good, bad, ds,
         [md("## Find the groups\n\nThe algorithm never sees the true labels. We use them afterwards, only to grade it."),
          rs(fill(CLUSTER, TY=ty, LOAD=load(ds, target, columns), BUILD=build, EXTRA=extra)), py(CPLOT), *more], tries, settings)


cluster("kmeans", "k-means", "KMeans", "Places *k* centres, assigns every point to the nearest one, moves each centre to the middle of its points, and repeats until nothing changes.",
        "groups are roughly round and similar in size, and you know or can guess how many there are.", "groups are stretched, nested or very uneven, or there are outliers.", "wine", "cultivar",
        "let mut model = KMeans::new(3);\nmodel.random_state = Some(0);", [("n_clusters", "Number of groups."), ("n_init", "Restarts from different positions; the best run wins."), ("random_state", "Seed.")],
        ["Remove the scaling step. Which column takes over? (Look at the size of `proline`.)", "Try k = 2 and k = 6. Which wines are merged or split?"], extra=ELBOW,
        more=[md("## How many groups?\n\nTwo common guides: the **elbow** in the total squared distance, and the peak of the **silhouette**."),
              py('''
k, inertia, sil = zip(*rs["rows"]); fig, ax = plt.subplots(1, 2, figsize=(11, 3.3))
ax[0].plot(k, inertia, "o-"); ax[0].set_title("squared distance to the centres (look for the bend)"); ax[1].plot(k, sil, "o-"); ax[1].set_title("silhouette (look for the peak)")
for a in ax: a.set_xlabel("k")
plt.tight_layout(); plt.show()''')])
cluster("minibatch_kmeans", "Mini-batch k-means", "MiniBatchKMeans", "k-means that updates its centres from small random batches instead of the full data. Slightly less exact, far cheaper on large data, and it can learn from a stream.",
        "there are too many rows for full k-means, or data arrives in chunks.", "the data fits easily: plain k-means gives a slightly better answer.", "digits", "digit",
        "let mut model = MiniBatchKMeans::new(10);\nmodel.batch_size = 256;\nmodel.random_state = Some(0);", [("n_clusters", "Number of groups."), ("batch_size", "Rows per update."), ("max_iter", "Number of passes.")],
        ["Feed the rows with `partial_fit` in chunks of 200, as if they were arriving live.", "Compare time and agreement with `KMeans`."])
cluster("dbscan", "DBSCAN", "Dbscan", "Grows clusters through crowded areas: a point with enough neighbours within `eps` belongs to a cluster, and so do those neighbours. Points in empty areas are marked as **noise** (label −1).",
        "clusters have odd shapes, there are outliers, and you do not know how many groups exist.", "groups differ a lot in density, or there are many columns.", "iris", "species",
        "let mut model = Dbscan::new(0.6, 5);", [("eps", "Neighbourhood radius. The most important setting."), ("min_samples", "Neighbours needed to count as crowded."), ("metric", "How distance is measured.")],
        ["Two of the species touch, so DBSCAN joins them. Can any `eps` separate them?", "Raise `eps` step by step from 0.3 to 1.0 and note the number of clusters and noise points."])
cluster("hdbscan", "HDBSCAN", "Hdbscan", "DBSCAN at every radius at once. It keeps the clusters that survive over the widest range of densities, so there is no radius to choose.",
        "clusters differ in density and you want few settings.", "every point must belong to a cluster.", "iris", "species",
        "let mut model = Hdbscan::new(10);", [("min_cluster_size", "Smallest group worth reporting. The main setting."), ("min_samples", "Higher values call more points noise.")],
        ["Set `min_cluster_size` to 5 and 30.", "`probabilities_` says how firmly each flower belongs. Plot it as the point size."])
cluster("optics", "OPTICS", "Optics", "Walks through the data from dense area to dense area and records how far it had to reach for each point. Valleys in that *reachability plot* are clusters.",
        "you want to see the density structure before choosing a radius.", "you just want labels quickly.", "iris", "species",
        "let mut model = Optics::new(5);\nmodel.eps_extract = Some(0.6);", [("min_samples", "Neighbours needed to count as crowded."), ("eps_extract", "Radius at which to cut the plot into clusters."), ("max_eps", "Largest radius considered.")],
        ["Read the plot and choose a different cut.", "Compare the labels with DBSCAN at the same radius."],
        extra='nb::emit("reach", &model.ordering_.iter().map(|&i| model.reachability_[i]).collect::<Vec<_>>());\n',
        more=[md("## The reachability plot\n\nEach valley is a dense group; tall spikes separate groups. The dashed line is our cut."),
              py('''
r = np.array(rs["reach"]); r = np.where(np.isfinite(r), r, np.nan); plt.bar(range(len(r)), r, width=1); plt.axhline(0.6, ls="--", color="k")
plt.xlabel("flowers in visiting order"); plt.ylabel("reach distance"); plt.tight_layout(); plt.show()''')])
cluster("mean_shift", "Mean shift", "MeanShift", "Lets every point climb towards the densest spot nearby. Points that arrive at the same peak form a cluster, so the number of clusters emerges by itself.",
        "you do not know the number of groups and the data is small.", "there are many rows (it is slow) or many columns.", "iris", "species",
        "let mut model = MeanShift::default();\nmodel.bandwidth = Some(dsml::learn::cluster::estimate_bandwidth(&x, 0.2)?);", [("bandwidth", "Radius of the search window. `estimate_bandwidth` suggests one.")],
        ["Change the quantile 0.2 to 0.1 and 0.4 and count the clusters.", "Print `cluster_centers_`: the peaks it found."])
cluster("agglomerative_clustering", "Agglomerative (hierarchical) clustering", "AgglomerativeClustering", "Starts with every point alone and keeps merging the two closest groups until the requested number remains. The merges form a family tree.",
        "you want a hierarchy, or groups that are not round.", "there are more than some tens of thousands of rows.", "wine", "cultivar",
        'let mut model = AgglomerativeClustering::new(3, "ward");', [("n_clusters", "Stop when this many groups remain."), ("linkage", "`ward`, `average`, `complete` or `single`: how the distance between groups is measured."), ("distance_threshold", "Or stop when groups are this far apart.")],
        ["Try `single` linkage. It tends to chain points together.", "`children_` holds every merge and its height. At which height would you stop?"],
        extra='nb::emit("heights", &model.children_.iter().map(|c| c.2).collect::<Vec<_>>());\n',
        more=[md("## Where to stop merging?\n\nEach bar is the distance bridged by one of the last merges. A big jump means that two really different groups were forced together, so stop just before it."),
              py('''
h = np.sort(rs["heights"])[-12:]; plt.bar(range(12, 0, -1), h); plt.gca().invert_xaxis(); plt.xlabel("groups before the merge, minus one"); plt.ylabel("merge distance"); plt.tight_layout(); plt.show()''')])
cluster("spectral_clustering", "Spectral clustering", "SpectralClustering", "Builds a graph that links similar points, then cuts the graph where the links are weakest. It finds groups by *connection*, not by distance to a centre.",
        "groups are connected but not round.", "the data is large: it needs a full similarity matrix.", "wine", "cultivar",
        'let mut model = SpectralClustering::new(3);\nmodel.affinity = "nearest_neighbors".into();\nmodel.n_neighbors = 10;\nmodel.random_state = Some(0);', [("n_clusters", "Number of groups."), ("affinity", "`rbf` or `nearest_neighbors`."), ("gamma", "Reach of the `rbf` similarity."), ("n_neighbors", "Links per point.")],
        ["Use `affinity = \"rbf\"` and vary `gamma`.", "The karate-club notebooks in `19_graphs` cluster a ready-made graph."])
cluster("birch", "BIRCH", "Birch", "Reads the data once and compresses it into a tree of small summaries, then clusters the summaries.",
        "the data is large or arrives as a stream.", "clusters are not round, or there are many columns.", "wine", "cultivar",
        "let mut model = Birch::new(1.5, Some(3));", [("threshold", "Largest radius of one summary. Smaller keeps more detail."), ("n_clusters", "Groups to form from the summaries.")],
        ["Print the number of rows of `subcluster_centers_`. How much was the data compressed?", "Set `threshold` to 3.0. What is lost?"],
        extra='println!("{} wines compressed into {} summaries", x.nrows(), model.subcluster_centers_.nrows());\n')
cluster("gaussian_mixture", "Gaussian mixture model", "GaussianMixture", "Assumes the data comes from several overlapping bell-shaped clouds and works out their positions, shapes and sizes. Each point gets a *probability* for every group.",
        "groups overlap or are stretched, and you want soft membership.", "clouds are far from bell-shaped, or there are few rows per column.", "iris", "species",
        "let mut model = GaussianMixture::new(3);\nmodel.random_state = Some(0);", [("n_components", "Number of clouds."), ("covariance_type", "`full`, `tied`, `diag` or `spherical`: how free the shapes are."), ("reg_covar", "Small safety term that keeps clouds from collapsing.")],
        ["Compare the agreement score with k-means on the same flowers. Why do stretched clouds help?", "Set `covariance_type` to `spherical`."],
        extra='''let mut rows = vec![];
for k in 1..=6 { let mut m = GaussianMixture::new(k); m.random_state = Some(0); m.fit(&x)?; rows.push((k, m.bic(&x)?, m.aic(&x)?)); }
nb::emit("rows", &rows);
''', more=[md("## How many clouds?\n\nBIC and AIC reward a good fit and punish extra parameters. Lower is better; BIC is the stricter of the two."), py('''
k, bic, aic = zip(*rs["rows"]); plt.plot(k, bic, "o-", label="BIC"); plt.plot(k, aic, "s-", label="AIC"); plt.xlabel("number of clouds"); plt.legend(); plt.tight_layout(); plt.show()''')])
cluster("affinity_propagation", "Affinity propagation", "AffinityPropagation", "Points send each other messages about who would make a good representative. After a while some real rows emerge as **exemplars**, and everyone joins one.",
        "you want a typical example for each group and do not know how many groups there are.", "there are more than a few thousand rows.", "iris", "species",
        "let mut model = AffinityPropagation::default();\nmodel.preference = Some(-50.0);", [("preference", "How eager points are to be exemplars. Lower gives fewer groups."), ("damping", "Slows the messages down to avoid oscillation (0.5 to 1).")],
        ["Remove the `preference` line. How many groups appear by default?", "Look up the exemplar rows in the CSV. Are they typical flowers of their species?"],
        extra='println!("exemplar rows: {:?}", model.cluster_centers_indices_);\n')

# ================================ 05 dimensionality reduction ================================
ZPLOT = '''
z = np.array(rs["z"]); plt.figure(figsize=(6.4, 4.4)); s = plt.scatter(z[:, 0], z[:, 1], c=rs["label"], cmap="tab10", s=12)
plt.colorbar(s, label="@LAB@"); plt.title("@TITLE@"); plt.tight_layout(); plt.show()'''


def reduce(slug, title, api, what, good, bad, ds, target, code, settings, tries, lab, more=(), head="", plot=True, note="We squeeze every row into two numbers and draw them. Colours show the true class, which the method never saw."):
    book(DR, slug, title, api, what, good, bad, ds,
         [md("## Make a map of the data\n\n" + note), rs(USES + head + "\n" + load(ds, target) + code + ('\nnb::emit("z", &z.to_rows()); nb::emit("label", &y);' if plot else ""))]
         + ([py(fill(ZPLOT, LAB=lab, TITLE=title))] if plot else []) + list(more), tries, settings)


reduce("pca", "Principal component analysis (PCA)", "dsml::learn::decomposition::PCA", "Finds the directions in which the data varies most and keeps only the first few. It is a rotation followed by a cut, so it is fast and can be undone.",
       "you want to compress, denoise or plot correlated columns.", "the interesting structure is curved, or lies in directions with little variation.", "digits", "digit",
       '''let mut pca = PCA::new(2);
let z = pca.fit_transform(&x, None)?;
println!("two numbers keep {:.0}% of the variation of 64 pixels", 100.0 * pca.explained_variance_ratio_.iter().sum::<f64>());
let mut p90 = PCA::with_variance(0.9);
p90.fit(&x, None)?;
println!("{} components are enough to keep 90%", p90.explained_variance_ratio_.len());
let mut all = PCA::new(64);
all.fit(&x, None)?;
nb::emit("ratio", &all.explained_variance_ratio_);
// compress to k numbers and back
let one = x.select_rows(&[7]);
let mut back = vec![one.row(0).to_vec()];
for k in [30, 10, 3] { let mut p = PCA::new(k); let c = p.fit_transform(&x, None)?; back.push(p.inverse_transform(&c.select_rows(&[7]))?.row(0).to_vec()); }
nb::emit("back", &back);''', [("n_components", "How many directions to keep."), ("variance_ratio", "Or: keep enough for this share of the variation."), ("whiten", "Rescale the kept directions to equal spread.")],
       ["Which digits overlap on the map? Would a third axis help?", "Standardise `wine` and draw the same map."], "digit", head="use dsml::learn::decomposition::PCA;\n",
       more=[md("## How much can we throw away?"), py('''
fig, ax = plt.subplots(1, 5, figsize=(12, 2.6), gridspec_kw={"width_ratios": [2.2, 1, 1, 1, 1]})
ax[0].plot(np.cumsum(rs["ratio"])); ax[0].axhline(0.9, ls="--", color="k", lw=1); ax[0].set_xlabel("components kept"); ax[0].set_ylabel("variation kept")
for a, im, t in zip(ax[1:], rs["back"], ["original", "30 numbers", "10 numbers", "3 numbers"]):
    a.imshow(np.reshape(im, (8, 8)), cmap="gray_r"); a.set_title(t); a.axis("off")
plt.tight_layout(); plt.show()''')])
reduce("incremental_pca", "Incremental PCA", "dsml::learn::decomposition::IncrementalPCA", "PCA that reads the data in batches and refines its answer, so the full table never has to fit in memory.",
       "the data is larger than memory or arrives over time.", "it fits in memory: plain PCA is exact.", "digits", "digit",
       '''let mut inc = IncrementalPCA::new(2);
for start in (0..x.nrows()).step_by(200) { // pretend that 200 rows arrive at a time
    let batch: Vec<usize> = (start..(start + 200).min(x.nrows())).collect();
    inc.partial_fit(&x.select_rows(&batch))?;
}
let z = inc.transform(&x)?;
let mut full = PCA::new(2);
full.fit(&x, None)?;
for c in 0..2 {
    let same = full.components_.row(c).iter().zip(inc.components_.row(c)).map(|(a, b)| a * b).sum::<f64>().abs();
    println!("direction {}: overlap with exact PCA {same:.4} (1 = identical)", c + 1);
}''', [("n_components", "How many directions to keep."), ("batch_size", "Rows per batch when you call `fit`.")], ["Use batches of 20 rows. How much accuracy is lost?", "Shuffle the rows first. Does the order matter?"], "digit",
       head="use dsml::learn::decomposition::{IncrementalPCA, PCA};\n")
book(DR, "truncated_svd", "Truncated SVD (latent semantic analysis)", "dsml::learn::decomposition::TruncatedSVD",
     "Like PCA without centring the data first, so it suits word counts and other tables full of zeros. On text it is called *latent semantic analysis*: words that occur together end up on the same axis.",
     "you need to shrink sparse data such as text.", "columns have very different averages (use PCA).", "sms",
     [md("## Topics hidden in text messages"), rs('''use dsml::prelude::*;
use dsml::learn::{decomposition::TruncatedSVD, text::TfidfVectorizer};

let raw = std::fs::read_to_string("../data/sms_spam.tsv")?;
let (label, docs): (Vec<f64>, Vec<String>) = raw.lines().filter_map(|l| l.split_once('\\t')).take(2500).map(|(l, t)| ((l == "spam") as u8 as f64, t.to_string())).unzip();
let mut tfidf = TfidfVectorizer::new();
tfidf.counter.stop_words = true;
tfidf.counter.max_features = Some(800);
let x = tfidf.fit_transform(&docs)?;
let mut svd = TruncatedSVD::new(20);
svd.random_state = Some(0);
let z = svd.fit_transform(&x, None)?;
println!("{} word columns squeezed into 20 numbers that keep {:.0}% of the variation", x.ncols(), 100.0 * svd.explained_variance_ratio_.iter().sum::<f64>());
let words = tfidf.feature_names_out();
for c in 0..5 {
    let row = svd.components_.row(c);
    let mut idx: Vec<usize> = (0..row.len()).collect();
    idx.sort_by(|&a, &b| row[b].abs().total_cmp(&row[a].abs()));
    println!("axis {c}: {}", idx[..8].iter().map(|&i| words[i].as_str()).collect::<Vec<_>>().join(", "));
}
let mut clf = dsml::make_estimator("LogisticRegression", &params!{"c" => 100.0})?;
let (tr, te): (Vec<usize>, Vec<usize>) = ((0..2000).collect(), (2000..2500).collect());
clf.fit(&z.select_rows(&tr), &label[..2000])?;
println!("spam filter using only the 20 numbers: accuracy {:.3}", clf.score(&z.select_rows(&te), &label[2000..])?);
nb::emit("z", &z.to_rows().iter().map(|r| (r[0], r[1], r[2])).collect::<Vec<_>>()); nb::emit("label", &label);'''), py('''
z, l = np.array(rs["z"]), np.array(rs["label"]); 
for v, n, c in [(0, "ham", "#4c72b0"), (1, "spam", "#c44e52")]: plt.scatter(z[l == v, 1], z[l == v, 2], s=8, alpha=0.5, label=n, color=c)
plt.xlabel("axis 1"); plt.ylabel("axis 2"); plt.legend(); plt.tight_layout(); plt.show()''')],
     ["How does accuracy change with 5 or 100 numbers?", "Keep the stop words. What does axis 0 become?"], [("n_components", "How many axes to keep."), ("n_iter", "Power iterations: more is more exact."), ("random_state", "Seed.")])
reduce("kernel_pca", "Kernel PCA", "dsml::learn::decomposition::KernelPCA", "PCA after an implicit bend of space. A *kernel* measures similarity between rows, so curved structure can be unrolled into straight axes.",
       "plain PCA misses curved structure in a small data set.", "there are more than a few thousand rows: it stores a full similarity table.", "wine", "cultivar",
       '''let x = StandardScaler::new().fit_transform(&x, None)?;
let mut kpca = KernelPCA::new(2, "rbf");
kpca.gamma = Some(0.05);
let z = kpca.fit_transform(&x, None)?;
let flat = PCA::new(2).fit_transform(&x, None)?;
for (name, m) in [("PCA", &flat), ("kernel PCA", &z)] {
    let cv = cross_val_score(dsml::make_estimator("LogisticRegression", &params!{"c" => 100.0})?.as_ref(), m, &y, 5, "accuracy")?;
    println!("{name:<11} two axes separate the cultivars with accuracy {:.3}", cv.iter().sum::<f64>() / 5.0);
}''', [("kernel", "`rbf`, `poly`, `sigmoid`, `cosine`, `linear`."), ("gamma", "Reach of the `rbf` kernel."), ("degree", "Power of the `poly` kernel.")], ["Try `gamma` 0.001 and 1.0. When does the map collapse?", "Use the `linear` kernel and compare with PCA."], "cultivar",
       head="use dsml::learn::{decomposition::{KernelPCA, PCA}, preprocessing::StandardScaler};\n")
book(DR, "fast_ica", "Independent component analysis (FastICA)", "dsml::learn::decomposition::FastICA",
     "Un-mixes signals. If several microphones each record a different blend of the same voices, ICA recovers the voices, using only the fact that they are statistically independent.",
     "signals were added together: audio, EEG, sensor cross-talk.", "you need the original loudness, sign or order: ICA cannot know them.", "speech",
     [md("## The cocktail-party problem\n\nWe play two real recordings at once and record them with two \"microphones\" that each hear a different blend. The mixing is ours; the voices are real."),
      rs('''use dsml::prelude::*;
use dsml::audio::wav::read_wav;
use dsml::learn::decomposition::FastICA;

let voice = |f: &str| -> Result<Vec<f64>> { Ok(read_wav(&std::fs::read(format!("../data/speech/{f}.wav"))?)?.to_mono().iter().map(|&v| v as f64).collect()) };
let (a, b) = (voice("7_jackson_0")?, voice("3_theo_1")?);
let n = a.len().min(b.len());
let std = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt();
let (sa, sb) = (std(&a[..n]), std(&b[..n]));
let truth = Matrix::from_fn(n, 2, |i, j| if j == 0 { a[i] / sa } else { b[i] / sb });
let mixed = Matrix::from_fn(n, 2, |i, j| if j == 0 { 0.7 * truth.get(i, 0) + 0.6 * truth.get(i, 1) } else { 0.5 * truth.get(i, 0) - 0.8 * truth.get(i, 1) });
let mut ica = FastICA::new(2);
ica.random_state = Some(0);
let out = ica.fit_transform(&mixed, None)?;
let corr = |u: &[f64], v: &[f64]| dsml::numerical::stats::pearson(u, v).abs();
for j in 0..2 {
    let best = |m: &Matrix| corr(&truth.col(j), &m.col(0)).max(corr(&truth.col(j), &m.col(1)));
    println!("voice {}: best match among the microphones {:.3}, after ICA {:.3} (1 = perfect)", j + 1, best(&mixed), best(&out));
}
nb::emit("truth", &truth.to_rows()); nb::emit("mixed", &mixed.to_rows()); nb::emit("out", &out.to_rows());'''), py('''
fig, ax = plt.subplots(2, 3, figsize=(12, 3.8), sharex=True)
for j, k in enumerate(["truth", "mixed", "out"]):
    m = np.array(rs[k])
    for i in range(2): ax[i, j].plot(m[:, i], lw=0.5); ax[i, j].set_yticks([])
    ax[0, j].set_title({"truth": "the two voices", "mixed": "what the microphones hear", "out": "recovered by ICA (order and sign may flip)"}[k])
plt.tight_layout(); plt.show()''')],
     ["Listen to the results: `from IPython.display import Audio; Audio(np.array(rs[\"out\"])[:, 0], rate=8000)`.", "Make the two microphones hear nearly the same blend. When does ICA fail?"], [("n_components", "Number of sources to find."), ("max_iter", "Iteration limit."), ("random_state", "Seed.")])
reduce("nmf", "Non-negative matrix factorisation (NMF)", "dsml::learn::decomposition::NMF", "Explains each row as a sum of parts. Because nothing may be negative, parts only add up and never cancel, so they tend to look like real pieces: strokes, topics, notes.",
       "values are counts, pixels or amounts and you want parts that people can read.", "the data has negative values.", "digits", "digit",
       '''let mut nmf = NMF::new(12);
nmf.random_state = Some(0);
nmf.max_iter = 400;
let w = nmf.fit_transform(&x, None)?;
println!("each digit is now a recipe of 12 parts; reconstruction error {:.0} (size of the data: {:.0})", nmf.reconstruction_err_, x.frobenius_norm());
nb::emit("parts", &nmf.components_.to_rows());
let show: Vec<(Vec<f64>, Vec<f64>)> = (0..4).map(|i| (x.row(i).to_vec(), (0..64).map(|p| (0..12).map(|k| w.get(i, k) * nmf.components_.get(k, p)).sum()).collect())).collect();
nb::emit("show", &show);''', [("n_components", "Number of parts."), ("max_iter", "Update rounds."), ("random_state", "Seed.")], ["Use 5 parts, then 30. When do parts become single pixels?", "Factor the word counts of the SMS data to get topics."], "digit", plot=False, note="We ask for 12 parts that, added together, rebuild every digit.",
       head="use dsml::learn::decomposition::NMF;\n", more=[py('''
fig, ax = plt.subplots(2, 6, figsize=(9, 3.2)); fig.suptitle("the 12 parts")
for a, p in zip(ax.ravel(), rs["parts"]): a.imshow(np.reshape(p, (8, 8)), cmap="Blues"); a.axis("off")
fig, ax = plt.subplots(2, 4, figsize=(6.5, 3.3)); fig.suptitle("originals (top) and rebuilt from parts (bottom)")
for j, (o, r) in enumerate(rs["show"]):
    for i, im in enumerate((o, r)): ax[i, j].imshow(np.reshape(im, (8, 8)), cmap="gray_r"); ax[i, j].axis("off")
plt.show()''')])
book(DR, "factor_analysis", "Factor analysis", "dsml::learn::decomposition::FactorAnalysis",
     "Explains many correlated measurements by a few hidden causes, and gives every measurement its own noise level. Popular in psychology and surveys.",
     "you believe that a few unseen traits drive many answers.", "you only want compression (use PCA).", "anes96",
     [md("## What hides behind political answers?"), rs(USES + '''use dsml::learn::{decomposition::FactorAnalysis, preprocessing::StandardScaler};

let df = read_csv("../data/anes96.csv", &CsvOptions::default())?;
let names = ["TVnews", "selfLR", "ClinLR", "DoleLR", "PID", "age", "educ", "income"];
let x = StandardScaler::new().fit_transform(&df.to_matrix(Some(&names))?, None)?;
let mut fa = FactorAnalysis::new(2);
fa.fit(&x, None)?;
println!("{:<8} {:>9} {:>9} {:>12}", "answer", "factor 1", "factor 2", "own noise");
for (j, n) in names.iter().enumerate() {
    println!("{n:<8} {:>9.2} {:>9.2} {:>12.2}", fa.components_.get(0, j), fa.components_.get(1, j), fa.noise_variance_[j]);
}
nb::emit("load", &fa.components_.to_rows()); nb::emit("names", &names);'''), py('''
L = np.array(rs["load"]); plt.figure(figsize=(7, 2.4)); plt.imshow(L, cmap="RdBu", vmin=-1, vmax=1, aspect="auto"); plt.colorbar(label="loading")
plt.xticks(range(L.shape[1]), rs["names"]); plt.yticks([0, 1], ["factor 1", "factor 2"]); plt.tight_layout(); plt.show()'''),
      md("Read the rows of the chart: answers with strong colours in the same row move together. Give each factor a name that fits its strongest answers. That name is your interpretation, not something the algorithm proves.")],
     ["Ask for three factors. Is the third one meaningful?", "Which answer has the largest noise of its own, and what does that say about it?"], [("n_components", "Number of hidden factors."), ("max_iter", "Refinement rounds.")])
reduce("tsne", "t-SNE", "dsml::learn::decomposition::TSNE", "Draws a map in which neighbours stay neighbours. It is superb at showing clusters.",
       "you want to *look at* high-dimensional data.", "you need to place new rows on the map or measure distances: gaps and cluster sizes on a t-SNE map mean little.", "digits", "digit",
       '''let few: Vec<usize> = (0..900).collect(); // half the data keeps this quick
let (x, y) = (x.select_rows(&few), y[..900].to_vec());
let mut tsne = TSNE::default();
tsne.perplexity = 30.0;
tsne.random_state = Some(0);
let z = tsne.fit_transform(&x)?;
println!("final KL divergence {:.3}", tsne.kl_divergence_);
let cv = cross_val_score(dsml::make_estimator("KNeighborsClassifier", &Params::new())?.as_ref(), &z, &y, 5, "accuracy")?;
println!("neighbours on the map share a digit {:.0}% of the time", 100.0 * cv.iter().sum::<f64>() / 5.0);''', [("perplexity", "Roughly how many neighbours each point cares about (5 to 50)."), ("max_iter", "Optimisation steps."), ("random_state", "Seed. Different seeds give different maps.")],
       ["Try perplexity 5 and 100.", "Change the seed. Which features of the map stay, and which move?"], "digit", head="use dsml::learn::decomposition::TSNE;\n")
for slug, title, fn, what, good, bad, code, st, tr in [
    ("isomap", "Isomap", "isomap", "Measures distance *along* the data, like walking on a hilly surface instead of flying straight, and draws a flat map that respects those walking distances.", "points lie on one smooth, curved sheet.", "the data has gaps or separate clusters: walking paths then break or take odd shortcuts.", "isomap(&x, 10, 2)?", [("n_neighbors", "Links per point. Too few breaks the graph; too many allows shortcuts."), ("n_components", "Dimensions of the map.")], ["Try 5 and 40 neighbours.", "Compare the map with PCA. Which digits are better separated?"]),
    ("locally_linear_embedding", "Locally linear embedding (LLE)", "locally_linear_embedding", "Describes every point as a blend of its neighbours, then looks for a flat map in which the same blends still work.", "points lie on one smooth sheet that is densely sampled.", "the data is noisy or clustered: maps often collapse into spikes.", "locally_linear_embedding(&x, 20, 2, 1e-3)?", [("n_neighbors", "Neighbours in each blend."), ("reg", "Small safety term for the blend weights.")], ["Vary the number of neighbours from 8 to 40.", "LLE maps often look like thin arms. Compare with t-SNE on the same digits."]),
]:
    reduce(slug, title, "dsml::learn::decomposition::" + fn, what, good, bad, "digits", "digit", '''let keep: Vec<usize> = (0..y.len()).filter(|&i| y[i] < 6.0).take(600).collect(); // digits 0 to 5
let (x, y): (Matrix, Vec<f64>) = (x.select_rows(&keep), keep.iter().map(|&i| y[i]).collect());
let z = %s;
let cv = cross_val_score(dsml::make_estimator("KNeighborsClassifier", &Params::new())?.as_ref(), &z, &y, 5, "accuracy")?;
println!("neighbours on the map share a digit {:.0}%% of the time", 100.0 * cv.iter().sum::<f64>() / 5.0);''' % code, st, tr, "digit", head="use dsml::learn::decomposition::%s;\n" % fn)
book(DR, "multidimensional_scaling", "Multidimensional scaling (MDS)", "dsml::learn::decomposition::classical_mds",
     "Takes only a table of distances and draws points whose distances match the table. The original columns are not needed.",
     "all you have is \"how different are these two?\": travel times, survey ratings, edit distances.", "the distances cannot be drawn on a flat page without heavy distortion.", "statecrime",
     [md("## A map of US states by social profile\n\nWe compute how different each pair of states is and hand MDS nothing but that table."), rs(USES + '''use dsml::core::matrix::euclidean;
use dsml::learn::{decomposition::classical_mds, preprocessing::StandardScaler};

let df = read_csv("../data/statecrime.csv", &CsvOptions::default())?;
let states: Vec<String> = df.column("state")?.as_categorical().unwrap().iter().flatten().cloned().collect();
let x = StandardScaler::new().fit_transform(&df.to_matrix(Some(&["violent", "murder", "hs_grad", "poverty", "single", "urban"]))?, None)?;
let n = x.nrows();
let dist = Matrix::from_fn(n, n, |i, j| euclidean(x.row(i), x.row(j)));
let z = classical_mds(&dist, 2)?;
let pairs = || (0..n).flat_map(move |i| (0..i).map(move |j| (i, j)));
let (a, b): (Vec<f64>, Vec<f64>) = pairs().map(|(i, j)| (dist.get(i, j), euclidean(z.row(i), z.row(j)))).unzip();
println!("correlation between true and drawn distances: {:.3}", dsml::numerical::stats::pearson(&a, &b));
nb::emit("z", &z.to_rows()); nb::emit("states", &states);'''), py('''
z = np.array(rs["z"]); plt.figure(figsize=(10, 6)); plt.scatter(*z.T, s=10)
for (x, y), s in zip(z, rs["states"]): plt.text(x, y, s, fontsize=8)
plt.xticks([]); plt.yticks([]); plt.title("States drawn close together have similar profiles"); plt.tight_layout(); plt.show()''')],
     ["Which place is the outlier, and which column causes it?", "Drop `violent` and `murder`. How does the map change?"], [("dist", "Square table of distances."), ("n_components", "Dimensions of the map.")])

# ================================ 06 anomaly detection ================================
ANOM = USES + '''use dsml::learn::{anomaly::*, svm::OneClassSVM};
use dsml::evaluation::classification::{roc_auc_score, average_precision_score};

''' + load("breast_cancer", "diagnosis") + '''// a rare-event setting: 357 benign biopsies and only 20 malignant ones (class 1)
let rare: Vec<usize> = (0..y.len()).filter(|&i| y[i] == 1.0).step_by(10).take(20).collect();
let rows: Vec<usize> = (0..y.len()).filter(|&i| y[i] == 0.0).chain(rare).collect();
let truth: Vec<f64> = rows.iter().map(|&i| y[i]).collect();
let x = dsml::learn::preprocessing::StandardScaler::new().fit_transform(&x.select_rows(&rows), None)?;
@SUB@
@BUILD@
// lower score = stranger, so flip the sign
let strange: Vec<f64> = @SCORE@.iter().map(|v| -v).collect();
println!("{} rows, {} of them malignant; the detector never sees the diagnosis", x.nrows(), truth.iter().sum::<f64>());
println!("ROC AUC {:.3} (0.5 = guessing)", roc_auc_score(&truth, &strange, 1.0)?);
let mut order: Vec<usize> = (0..truth.len()).collect();
order.sort_by(|&a, &b| strange[b].total_cmp(&strange[a]));
println!("malignant cases among the 20 strangest: {} (guessing would find about 1)", order[..20].iter().filter(|&&i| truth[i] == 1.0).count());
nb::emit("strange", &strange); nb::emit("truth", &truth);
nb::emit("z", &dsml::learn::decomposition::PCA::new(2).fit_transform(&x, None)?.to_rows());
'''
APLOT = '''
s, t, z = np.array(rs["strange"]), np.array(rs["truth"]), np.array(rs["z"]); fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
c = ax[0].scatter(*z.T, c=s, cmap="viridis", s=18, vmax=np.quantile(s, 0.98)); ax[0].scatter(*z[t == 1].T, facecolors="none", edgecolors="red", s=70, label="malignant"); ax[0].legend(); ax[0].set_title("strangeness (yellow = strange)"); plt.colorbar(c, ax=ax[0])
bins = np.linspace(s.min(), np.quantile(s, 0.99), 30); ax[1].hist(s[t == 0], bins, alpha=0.6, density=True, label="benign"); ax[1].hist(s[t == 1], bins, alpha=0.6, density=True, label="malignant"); ax[1].legend(); ax[1].set_xlabel("strangeness"); plt.tight_layout(); plt.show()'''
for slug, title, api, what, good, bad, build, score, sub, st, tr in [
    ("isolation_forest", "Isolation forest", "anomaly::IsolationForest", "Cuts the data with random splits. A strange point is separated from the rest after a few cuts; an ordinary one needs many.", "you need a fast, general detector for tables.", "strange points hide inside an unusual *local* region (try LOF).",
     "let mut model = IsolationForest::default();\nmodel.fit(&x)?;", "model.score_samples(&x)?", "", [("n_estimators", "Number of random trees."), ("max_samples", "Rows per tree. Small samples make outliers stand out."), ("contamination", "Expected share of outliers; sets the cut-off for `predict`.")], ["Set `contamination` to 0.05 and use `predict` to get −1/1 answers.", "Change the seed. How stable is the top 20?"]),
    ("local_outlier_factor", "Local outlier factor (LOF)", "anomaly::LocalOutlierFactor", "Compares how crowded a point's surroundings are with how crowded its neighbours' surroundings are. A lonely point next to a dense group is suspicious.", "normal density varies from region to region.", "there are many columns or many rows.",
     "let mut model = LocalOutlierFactor::new(35);\nmodel.fit(&x)?;", "model.negative_outlier_factor_", "", [("n_neighbors", "Size of the neighbourhood. Must be larger than any small clump of outliers."), ("novelty", "Turn on to score new rows later."), ("contamination", "Expected share of outliers.")], ["Try 5 neighbours. Why does a small neighbourhood miss clumps of outliers?", "Turn on `novelty`, fit on benign rows only and score the malignant ones."]),
    ("elliptic_envelope", "Elliptic envelope", "anomaly::EllipticEnvelope", "Fits one robust bell-shaped cloud to the central part of the data and measures how far each point lies from it.", "normal data forms a single bell-shaped cloud.", "there are several groups, or nearly as many columns as rows.",
     "let mut model = EllipticEnvelope::default();\nmodel.fit(&x)?;", "model.score_samples(&x)?", "let x = x.select_cols(&(0..10).collect::<Vec<_>>()); // the ten average measurements\n", [("contamination", "Expected share of outliers."), ("support_fraction", "Share of the data trusted when fitting the cloud.")], ["We used only ten columns. Remove that line: does the score fall?", "`mahalanobis` returns the distances. Plot them."]),
    ("one_class_svm", "One-class SVM", "svm::OneClassSVM", "Draws a tight, flexible border around the data. Whatever falls outside is unusual.", "you have clean examples of \"normal\" and want to recognise anything else.", "the training data already contains many outliers, or is large.",
     'let mut model = OneClassSVM::default();\nmodel.nu = 0.05;\nmodel.gamma = "0.01".into();\nmodel.fit_unsupervised(&x)?;', "model.score_samples(&x)?", "", [("nu", "Upper limit on the share of rows left outside."), ("gamma", "How tightly the border follows the data."), ("kernel", "`rbf`, `linear`, `poly`.")], ["Raise `gamma` to `0.5`. What happens to the score?", "Fit on benign rows only. Does a clean training set help?"]),
]:
    book(AN, slug, title, "dsml::learn::" + api, what, good, bad, "breast_cancer", [md("## Spot the rare cases\n\nWe keep all benign biopsies and only 20 malignant ones, hide the diagnosis, and ask the detector which rows look strange."), rs(fill(ANOM, BUILD=build, SCORE=score, SUB=sub)), py(APLOT)], tr, st)

# ================================ 07 preprocessing ================================
HIST = '''
b, a = np.array(rs["before"]), np.array(rs["after"]); names = rs["names"]; fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].boxplot(b, tick_labels=names); ax[0].set_title("before"); ax[1].boxplot(a, tick_labels=names); ax[1].set_title("after"); plt.tight_layout(); plt.show()'''


def scaler(slug, title, ctor, what, good, bad, settings, tries, names=("alcohol", "malic_acid", "magnesium", "proline"), head=None):
    ty = ctor.split("::")[0].split(" ")[0]
    book(PP, slug, title, "dsml::learn::preprocessing::" + ty, what, good, bad, "wine", [md("## Before and after\n\nFour columns with very different units. `proline` reaches 1,600 while `malic_acid` stays below 6."), rs(USES + '''use dsml::learn::preprocessing::%s;

let df = read_csv("../data/wine.csv", &CsvOptions::default())?;
let names = [%s];
let x = df.to_matrix(Some(&names))?;
let mut t = %s;
let z = t.fit_transform(&x, None)?;
for (j, n) in names.iter().enumerate() {
    let ((lo, hi), (lo2, hi2)) = ((x.col_min_max().0[j], x.col_min_max().1[j]), (z.col_min_max().0[j], z.col_min_max().1[j]));
    println!("{n:<11} range {lo:>7.2} to {hi:>8.2}   ->  {lo2:>6.2} to {hi2:>6.2}   mean {:>5.2}, spread {:>5.2}", z.col_means()[j], z.col_stds()[j]);
}
nb::emit("names", &names); nb::emit("before", &x.to_rows()); nb::emit("after", &z.to_rows());''' % (ty, ", ".join('"%s"' % n for n in names), ctor)), py(HIST),
                                                                                                       md("## Does it help a model?\n\nk-nearest neighbours measures distances, so the column with the largest numbers dominates unless we rescale. The pipeline fits the transformer on the training folds only, which keeps the test honest."),
                                                                                                       rs(USES + "use dsml::learn::preprocessing::%s;\n\n" % ty + load("wine", "cultivar") + '''let knn = || dsml::make_estimator("KNeighborsClassifier", &Params::new());
let raw = cross_val_score(knn()?.as_ref(), &x, &y, 5, "accuracy")?;
let pipe = Pipeline::new(knn()?).step("prepare", Box::new(%s));
let new = cross_val_score(&pipe, &x, &y, 5, "accuracy")?;
println!("5-fold accuracy: raw columns {:.3}, with %s {:.3}", raw.iter().sum::<f64>() / 5.0, new.iter().sum::<f64>() / 5.0);''' % (ctor, ty))], tries, settings)


scaler("standard_scaler", "Standard scaler", "StandardScaler::new()", "Shifts every column to an average of 0 and rescales it to a spread of 1. The default choice before most models.", "the model uses distances, dot products or a penalty.", "you use trees (they ignore scale), or extreme outliers inflate the spread.", [("with_mean", "Subtract the average."), ("with_std", "Divide by the spread.")], ["Call `inverse_transform` and check that you get the wine back.", "What goes wrong if you fit the scaler on the test data too?"])
scaler("minmax_scaler", "Min-max scaler", "MinMaxScaler::default()", "Squeezes every column into a fixed range, normally 0 to 1.", "inputs must lie in a known range, as for images and some neural networks.", "there are outliers: one extreme value squashes all others together.", [("feature_min / feature_max", "Target range."), ("clip", "Force new values into the range.")], ["Multiply one `proline` value by 10. What happens to the other wines?", "Turn on `clip` and transform a value outside the training range."])
scaler("maxabs_scaler", "Max-abs scaler", "MaxAbsScaler::default()", "Divides every column by its largest absolute value. Zeros stay zero, so sparse data stays sparse.", "the data is sparse, such as word counts.", "columns are far from zero: they stay bunched up near 1.", [("max_abs_", "The divisor learned for each column.")], ["Why does `alcohol` end up in such a narrow band?", "Compare with the min-max scaler on `alcohol`."])
scaler("robust_scaler", "Robust scaler", "RobustScaler::default()", "Subtracts the median and divides by the range of the middle half of the data. Outliers barely affect either number.", "columns contain outliers that you want to keep.", "the data is clean: the standard scaler is just as good.", [("q_low / q_high", "The quantiles that define the middle part (25 and 75 by default).")], ["Multiply one `proline` value by 100 and compare with the standard scaler.", "Which column still has points far from the box?"])
scaler("normalizer", "Normalizer", 'Normalizer { norm: "l2".into() }', "Rescales every **row** (not column) to length 1, so only the *proportions* inside a row remain.", "direction matters more than size: text vectors, spectra, recipes.", "the size of a row carries information, or columns have different units, as here.", [("norm", "`l2`, `l1` (shares that add up to 1) or `max`.")], ["It beats the raw columns but loses clearly to the standard scaler. `proline` makes up almost the whole length of each row: why is that a problem?", "Normalise the SMS word counts instead and compare a spam filter with and without it."])
scaler("power_transformer", "Power transformer", "PowerTransformer::default()", "Bends every column with a power curve chosen so that the result looks as bell-shaped as possible, then standardises it.", "columns are skewed and the model likes bell shapes.", "columns are already symmetric, or have several peaks.", [("method", "`yeo-johnson` (any values) or `box-cox` (positive values only)."), ("standardize", "Also scale to mean 0 and spread 1.")], ["Print `lambdas_`. A value of 1 means \"no bend\": which column needed the most?", "Transform `violent` in the state crime data."])
scaler("quantile_transformer", "Quantile transformer", "QuantileTransformer::default()", "Replaces every value by its rank: the smallest becomes 0, the largest 1, the median 0.5. Any shape becomes flat (or bell-shaped).", "columns have wild shapes or extreme outliers.", "distances between values matter: ranking throws them away.", [("n_quantiles", "How finely ranks are measured."), ("output_distribution", "`uniform` or `normal`.")], ["Set `output_distribution` to `normal`.", "How many quantiles make sense with 178 wines?"])
book(PP, "one_hot_encoder", "One-hot encoding", "dsml::learn::preprocessing::OneHotEncoder",
     "Turns a column of categories into one yes/no column per category, so that a model does not think category 3 is \"more\" than category 1.", "a column holds unordered categories and the model is linear or distance-based.", "a column has thousands of categories (use target encoding).", "anes96",
     [md("## Education as a number, and as categories\n\n`educ` runs from 1 (grade school) to 7 (master's degree) and `PID` from 0 (strong Democrat) to 6 (strong Republican). Encoding lets each level have its own effect."), rs(USES + "use dsml::learn::preprocessing::OneHotEncoder;\n\n" + load("anes96", "vote", ["educ", "PID", "TVnews"]) + '''let mut enc = OneHotEncoder::new();
enc.handle_unknown_ignore = true;
let z = enc.fit_transform(&x, None)?;
println!("{} columns become {}", x.ncols(), z.ncols());
println!("first voter {:?} becomes {:?}", x.row(0), z.row(0));
let model = || dsml::make_estimator("LogisticRegression", &Params::new());
let a = cross_val_score(model()?.as_ref(), &x, &y, 5, "accuracy")?;
let mut e2 = OneHotEncoder::new();
e2.handle_unknown_ignore = true;
let b = cross_val_score(&Pipeline::new(model()?).step("encode", Box::new(e2)), &x, &y, 5, "accuracy")?;
println!("5-fold accuracy: plain numbers {:.3}, one-hot {:.3}", a.iter().sum::<f64>() / 5.0, b.iter().sum::<f64>() / 5.0);
nb::emit("z", &z.select_rows(&(0..25).collect::<Vec<_>>()).to_rows());'''), py('''
plt.figure(figsize=(8, 4)); plt.imshow(rs["z"], cmap="Blues", aspect="auto"); plt.xlabel("yes/no column"); plt.ylabel("voter"); plt.title("One-hot encoded answers: exactly one mark per question"); plt.tight_layout(); plt.show()''')],
     ["These answers have a natural order, so plain numbers do well. Which columns in your own data have no order?", "Turn on `drop_first`. When does that matter?"], [("handle_unknown_ignore", "Turn unseen categories into all zeros instead of an error."), ("drop_first", "Drop one redundant column per feature."), ("min_frequency", "Group rare categories.")])
book(PP, "ordinal_encoder", "Ordinal encoding", "dsml::learn::preprocessing::OrdinalEncoder", "Gives every category a whole number. Works directly on text and can translate back.", "you feed categories to trees, or the categories have a natural order.", "the model is linear and the order is meaningless: 2 is not twice 1.", "karate",
     [md("## Turn club names into numbers and back"), rs(USES + '''use dsml::learn::preprocessing::OrdinalEncoder;

let df = read_csv("../data/karate_nodes.csv", &CsvOptions::default())?;
let club: Vec<String> = df.column("club")?.as_categorical().unwrap().iter().flatten().cloned().collect();
let mut enc = OrdinalEncoder::default();
enc.fit_strings(&[club.clone()]);
let codes = enc.transform_strings(&[club.clone()])?;
println!("categories in code order: {:?}", enc.categories_[0]);
println!("first members: {:?}", club[..4].iter().zip(codes.col(0)).collect::<Vec<_>>());
println!("translated back correctly: {}", enc.inverse_strings(&codes)[0] == club);
nb::emit("codes", &codes.col(0));'''), py('''
plt.figure(figsize=(8, 1.4)); plt.imshow([rs["codes"]], cmap="coolwarm", aspect="auto"); plt.yticks([]); plt.xlabel("member"); plt.title("club codes"); plt.tight_layout(); plt.show()''')],
     ["Categories are numbered alphabetically. When would you need a different order?", "Transform a club name the encoder has never seen."], [("unknown_value", "Number used for categories not seen while fitting.")])
book(PP, "target_encoder", "Target encoding", "dsml::learn::preprocessing::TargetEncoder", "Replaces each category by the average target of its rows, pulled towards the overall average when the category is rare. One column stays one column.", "a column has many categories.", "you compute it on the same rows you train on: the target then leaks into the features. Use `fit_cv`.", "randhie",
     [md("## Encode the insurance plan by average doctor visits\n\n`lncoins` has only a handful of distinct values, one per co-insurance rate, so it is really a category."), rs(USES + "use dsml::learn::preprocessing::TargetEncoder;\n\n" + load("randhie", "mdvis", ["lncoins"]) + '''let mut enc = TargetEncoder::new(20.0);
enc.fit(&x, Some(&y))?;
let z = enc.transform(&x)?;
let mut seen: Vec<(f64, f64, usize)> = vec![];
for i in 0..x.nrows() {
    match seen.iter_mut().find(|s| s.0 == x.get(i, 0)) { Some(s) => s.2 += 1, None => seen.push((x.get(i, 0), z.get(i, 0), 1)) }
}
seen.sort_by(|a, b| a.0.total_cmp(&b.0));
println!("{:>10} {:>16} {:>8}", "lncoins", "average visits", "people");
for (c, v, n) in &seen { println!("{c:>10.3} {v:>16.2} {n:>8}"); }
let safe = TargetEncoder::new(20.0).fit_cv(&x, &y, 5)?;
println!("correlation with the target: {:.3} encoded on the same rows, {:.3} with cross-fitting", dsml::numerical::stats::pearson(&z.col(0), &y), dsml::numerical::stats::pearson(&safe.col(0), &y));
nb::emit("seen", &seen);'''), py('''
c, v, n = zip(*rs["seen"]); plt.bar([f"{a:.2f}" for a in c], v); plt.xlabel("lncoins (higher = the patient pays more)"); plt.ylabel("average visits"); plt.title("People visit the doctor less when they pay more"); plt.tight_layout(); plt.show()''')],
     ["The two correlations are close because every category is large. Encode `linc`-like columns with many rare values and look again.", "Set `smoothing` to 0 and to 5000."], [("smoothing", "How strongly rare categories are pulled to the overall average.")])
IMPUTE = USES + "use dsml::learn::preprocessing::{%s, StandardScaler};\n\n" + '''let df = read_csv("../data/wine.csv", &CsvOptions::default())?;
let (features, _, _) = df.split_target("cultivar")?;
let full = StandardScaler::new().fit_transform(&features.to_matrix(None)?, None)?;
// hide 15%% of the measurements at random, so that we can check the guesses against the truth
let mut rng = Rng::new(0);
let mut holes = full.clone();
let mut hidden = vec![];
for i in 0..full.nrows() { for j in 0..full.ncols() { if rng.next_f64() < 0.15 { holes.set(i, j, f64::NAN); hidden.push((i, j)); } } }
let rmse = |m: &Matrix| (hidden.iter().map(|&(i, j)| (m.get(i, j) - full.get(i, j)).powi(2)).sum::<f64>() / hidden.len() as f64).sqrt();
let mut imp = %s;
let filled = imp.fit_transform(&holes, None)?;
println!("{} of {} measurements hidden", hidden.len(), full.len());
println!("typical error of the guesses, in standard deviations: %s {:.3}, column average {:.3}", rmse(&filled), rmse(&SimpleImputer::new("mean").fit_transform(&holes, None)?));
nb::emit("pairs", &hidden.iter().map(|&(i, j)| (full.get(i, j), filled.get(i, j))).collect::<Vec<_>>());'''
for slug, title, ty, ctor, what, good, bad, st, tr in [
    ("simple_imputer", "Simple imputation", "SimpleImputer", 'SimpleImputer::new("median")', "Fills every gap in a column with one value: the average, the median, the most common value or a constant.", "few values are missing and you want something simple and safe.", "many values are missing, or missingness itself carries meaning (add a missing indicator).", [("strategy", "`mean`, `median`, `most_frequent` or `constant`."), ("fill_value", "The constant to use.")], ["Compare `mean` and `median` on a skewed column.", "Add `MissingIndicator` so that a model can see *where* the gaps were."]),
    ("knn_imputer", "k-nearest-neighbours imputation", "KNNImputer", "KNNImputer::new(8)", "Fills a gap with the average of the most similar rows that do have the value.", "rows form groups of similar items.", "there are many rows: every gap needs a search.", [("n_neighbors", "How many similar rows to average.")], ["Try 1, 5 and 50 neighbours.", "Remove the scaling. Why does the error change?"]),
    ("iterative_imputer", "Iterative imputation", "IterativeImputer", "IterativeImputer::default()", "Predicts each column with gaps from all the other columns, and repeats until the guesses settle. Known as MICE in statistics.", "columns are strongly related.", "columns are independent: there is nothing to learn from.", [("max_iter", "Rounds of refinement."), ("alpha", "Ridge penalty of the inner regressions.")], ["Hide 50% of the values. Which imputer copes best?", "Look at the points far from the diagonal: which columns are hard to guess?"]),
]:
    names = ty if ty == "SimpleImputer" else ty + ", SimpleImputer"
    book(PP, slug, title, "dsml::learn::preprocessing::" + ty, what, good, bad, "wine", [md("## Hide values, guess them, check\n\nThe wine table is complete. We remove 15% of it ourselves so that we know the right answers."), rs(IMPUTE % (names, ctor, ty)), py('''
t, g = np.array(rs["pairs"]).T; plt.figure(figsize=(4.8, 4.2)); plt.scatter(t, g, s=12, alpha=0.5); plt.plot([-2.5, 3], [-2.5, 3], "k--", lw=1)
plt.xlabel("true value (standardised)"); plt.ylabel("filled in"); plt.title("On the line = guessed right"); plt.tight_layout(); plt.show()''')], tr, st)
book(PP, "polynomial_features", "Polynomial features", "dsml::learn::preprocessing::PolynomialFeatures", "Adds squares, cubes and products of the columns, so that a *straight-line* model can draw curves and use interactions.", "you suspect a mild curve or an interaction and want to keep a linear model.", "there are many columns: the number of products explodes.", "engel",
     [md("## Give a straight line some curves"), rs(USES + '''use dsml::learn::{linear::Ridge, preprocessing::{PolynomialFeatures, StandardScaler}};

let df = read_csv("../data/engel.csv", &CsvOptions::default())?;
let (x, y) = (df.to_matrix(Some(&["income"]))?.scale(1e-3), df.to_matrix(Some(&["foodexp"]))?.col(0));
let two = PolynomialFeatures::new(3).fit_transform(&Matrix::from_slices(&[&[2.0, 5.0]])?, None)?;
println!("degree 3 turns (a=2, b=5) into {:?}", two.row(0));
let grid: Vec<f64> = (0..150).map(|i| 0.38 + 4.57 * i as f64 / 149.0).collect();
let mut curves = vec![];
for d in [1, 2, 3, 9] {
    let make = || Pipeline::new(Box::new(Ridge::new(1e-3))).step("powers", Box::new({ let mut p = PolynomialFeatures::new(d); p.include_bias = false; p })).step("scale", Box::new(StandardScaler::new()));
    let mut m = make();
    m.fit(&x, &y)?;
    let mut opts = dsml::learn::model_selection::CvOptions::default().scoring("r2");
    opts.cv = Some(std::sync::Arc::new(dsml::learn::model_selection::KFold::shuffled(5, 0)));
    let cv = dsml::learn::model_selection::cross_validate(&make(), &x, &y, &opts)?;
    println!("degree {d}: 5-fold R2 {:.3}", cv.mean());
    curves.push((d, m.predict(&Matrix::column(&grid))?));
}
nb::emit("x", &x.col(0)); nb::emit("y", &y); nb::emit("grid", &grid); nb::emit("curves", &curves);'''), py('''
plt.scatter(rs["x"], rs["y"], s=10, color="lightgrey")
for d, c in rs["curves"]: plt.plot(rs["grid"], c, label=f"degree {d}")
plt.ylim(0, 2300); plt.xlabel("income (thousands)"); plt.ylabel("food spending"); plt.legend(); plt.tight_layout(); plt.show()''')],
     ["How do the curves behave at the far right, where only a few families live?", "Set `interaction_only` on the diabetes data. Do products of features help?"], [("degree", "Highest power."), ("interaction_only", "Only products of different columns, no squares."), ("include_bias", "Add a column of ones.")])
book(PP, "kbins_discretizer", "Binning (KBinsDiscretizer)", "dsml::learn::preprocessing::KBinsDiscretizer", "Cuts a numeric column into ranges and replaces each value by its bin.", "you want a linear model to handle an up-and-down relationship, or need simple score cards.", "you use trees (they already cut), or fine detail matters.", "sunspots",
     [md("## Three ways to cut the same column"), rs(USES + '''use dsml::learn::preprocessing::KBinsDiscretizer;

let df = read_csv("../data/sunspots.csv", &CsvOptions::default())?;
let x = df.to_matrix(Some(&["sunactivity"]))?;
for strategy in ["uniform", "quantile", "kmeans"] {
    let mut b = KBinsDiscretizer::new(5, strategy);
    b.onehot = false;
    let codes = b.fit_transform(&x, None)?.col(0);
    let counts: Vec<usize> = (0..5).map(|k| codes.iter().filter(|&&c| c == k as f64).count()).collect();
    println!("{strategy:<9} edges {:?}  years per bin {counts:?}", b.bin_edges_[0].iter().map(|e| e.round()).collect::<Vec<_>>());
    nb::emit(strategy, &b.bin_edges_[0]);
}
nb::emit("x", &x.col(0));'''), py('''
fig, ax = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
for a, k in zip(ax, ["uniform", "quantile", "kmeans"]):
    a.hist(rs["x"], 40, color="lightgrey"); [a.axvline(e, color="#c44e52") for e in rs[k]]; a.set_title(k); a.set_xlabel("sunspot activity")
ax[0].set_ylabel("years"); plt.tight_layout(); plt.show()''')],
     ["Which strategy guarantees that every bin has enough data?", "Turn `onehot` on and feed the bins to a linear regression on the Engel data."], [("n_bins", "Number of ranges."), ("strategy", "`uniform` (equal width), `quantile` (equal counts) or `kmeans` (natural groups)."), ("onehot", "Return yes/no columns instead of bin numbers.")])
book(PP, "smote", "SMOTE and resampling", "dsml::data::resample::{smote, random_oversample, random_undersample}", "Balances rare classes by inventing new rows *between* existing neighbours of the rare class, instead of copying them.", "the rare class matters most and the model ignores it.", "you apply it before splitting the data: invented copies of test rows would then leak into training.", "breast_cancer",
     [md("## Teach a model to notice a rare disease\n\nWe keep only 15 malignant cases in the training part, resample **the training part only**, and measure how many cancers are caught (recall)."), rs(USES + "use dsml::data::resample::{random_oversample, random_undersample, smote};\nuse dsml::evaluation::classification::{precision_score, recall_score, Average};\n\n" + load("breast_cancer", "diagnosis") + '''let s = train_test_split(&x, &y, 0.4, true, Some(3))?;
let mut kept = 0;
let rows: Vec<usize> = (0..s.y_train.len()).filter(|&i| s.y_train[i] == 0.0 || { kept += 1; kept <= 15 }).collect();
let (xt, yt) = (s.x_train.select_rows(&rows), rows.iter().map(|&i| s.y_train[i]).collect::<Vec<f64>>());
let mut rng = Rng::new(0);
let versions = [("as it is", (xt.clone(), yt.clone())), ("random undersampling", random_undersample(&xt, &yt, &mut rng)?),
                ("random oversampling", random_oversample(&xt, &yt, &mut rng)?), ("SMOTE", smote(&xt, &yt, 5, &mut rng)?)];
let mut out = vec![];
for (name, (a, b)) in &versions {
    let mut m = dsml::make_estimator("KNeighborsClassifier", &params!{"n_neighbors" => 7})?;
    m.fit(a, b)?;
    let p = m.predict(&s.x_test)?;
    let avg = || Average::Binary { pos_label: 1.0 };
    let (r, q) = (recall_score(&s.y_test, &p, avg())?, precision_score(&s.y_test, &p, avg())?);
    println!("{name:<21} {:>4} rows, {:>3} malignant: catches {:.0}% of cancers, {:.0}% of alarms are real", b.len(), b.iter().sum::<f64>(), 100.0 * r, 100.0 * q);
    out.push((name.to_string(), r, q));
}
nb::emit("out", &out);'''), py('''
n, r, p = zip(*rs["out"]); i = np.arange(len(n)); plt.barh(i - 0.2, r, 0.4, label="cancers caught (recall)"); plt.barh(i + 0.2, p, 0.4, label="alarms that are real (precision)")
plt.yticks(i, n); plt.gca().invert_yaxis(); plt.legend(loc="lower left"); plt.tight_layout(); plt.show()''')],
     ["Would lowering the decision threshold do the same job without inventing data?", "Try `LogisticRegression` with `class_weight_balanced`."], [("k", "Neighbours used to invent new rows."), ("rng", "Random generator, for repeatable results.")])

# ================================ 08 feature selection ================================
SEL = USES + SCALE + '''use dsml::learn::{feature_selection::*, linear::LogisticRegression, model_selection::CvOptions, ensemble::RandomForestClassifier};

''' + load("breast_cancer", "diagnosis") + '''let names = features.names();
@PRE@
let mut sel = @SEL@;
sel.fit(&x, Some(&y))?;
let kept: Vec<&str> = sel.@SUP@.iter().map(|&j| names[j].as_str()).collect();
println!("kept {} of {} columns: {:?}", kept.len(), names.len(), kept);

// honest test: the selection happens inside each training fold
let base = || Box::new(LogisticRegression::default());
let all = cross_val_score(&Pipeline::new(base()).step("scale", Box::new(StandardScaler::new())), &x, &y, 5, "accuracy")?;
let few = cross_val_score(&Pipeline::new(base()).step("scale", Box::new(StandardScaler::new())).step("select", Box::new(@SEL@)), &x, &y, 5, "accuracy")?;
let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
println!("5-fold accuracy: all columns {:.3}, selected columns {:.3}", mean(&all), mean(&few));
@EMIT@
'''
FPLOT = '''
v = np.array(rs["value"]); o = np.argsort(v)[-15:]; keep = set(rs["kept"])
plt.barh(np.array(rs["names"])[o], v[o], color=["#4c72b0" if i in keep else "lightgrey" for i in o]); plt.xlabel("@X@"); plt.title("Blue = kept"); plt.tight_layout(); plt.show()'''


def select(slug, title, ty, sel, what, good, bad, st, tr, emit=None, x="score", plot=None, sup="support_", pre="let x = StandardScaler::new().fit_transform(&x, None)?;"):
    e = emit or ""
    if not plot:
        e = 'nb::emit("names", names); nb::emit("kept", &sel.%s); nb::emit("value", &%s);' % (sup, emit)
    book(FS, slug, title, "dsml::learn::feature_selection::" + ty, what, good, bad, "breast_cancer", [md("## Which measurements matter?"), rs(fill(SEL, SEL=sel, EMIT=e, SUP=sup, PRE=pre)), py(plot or fill(FPLOT, X=x))], tr, st)


select("variance_threshold", "Variance threshold", "VarianceThreshold", "{ let mut v = VarianceThreshold::default(); v.threshold = 0.02; v }", "Drops columns that barely change. A column with one value for every row cannot help any model.", "as a cheap first clean-up.", "columns have different units: variance then depends on the unit, not on usefulness. Rescale to a common range first, as we do here.", [("threshold", "Columns with variance at or below this are dropped.")],
       ["It never looks at the diagnosis. Find a dropped column that Select-k-best would keep.", "Set the threshold to 0: only constant columns go."], "sel.variances_", "variance after scaling to 0–1", pre="let x = dsml::learn::preprocessing::MinMaxScaler::default().fit_transform(&x, None)?;")
select("select_k_best", "Select k best", "SelectKBest", 'SelectKBest::new("f_classif", 8)', "Scores each column on its own against the target and keeps the *k* best.", "there are many columns and you need a quick filter.", "columns only matter together, or many are copies: it happily keeps ten versions of the same thing.", [("score_func", "`f_classif`, `f_regression`, `chi2`, `mutual_info_classif`…"), ("k", "How many to keep.")],
       ["Many winners measure size (radius, area, perimeter). Is that eight pieces of information or one?", "Use `mutual_info_classif`, which also sees curved relationships."], "sel.scores_", "F score")
select("recursive_feature_elimination", "Recursive feature elimination (RFE)", "RFE", "RFE::new(Box::new(LogisticRegression::default()), 8)", "Trains a model, drops the least useful column, and repeats until the wanted number is left. Usefulness is judged *in the company of* the other columns.", "columns overlap and you know how many you want.", "training is slow: it retrains many times.", [("n_features_to_select", "How many to keep."), ("step", "How many to drop per round."), ("estimator", "Any model with coefficients or importances.")],
       ["Compare the choice with Select-k-best. Which list is more varied?", "Use a random forest as the inner model."], "sel.ranking_.iter().map(|&r| 1.0 / r as f64).collect::<Vec<_>>()", "1 / rank (1 = survived to the end)")
select("rfe_with_cross_validation", "RFE with cross-validation (RFECV)", "RFECV", 'RFECV::new(Box::new(LogisticRegression::default()), CvOptions::default().scoring("accuracy").folds(5))', "Recursive feature elimination that also finds out *how many* columns to keep, by cross-validating every size.", "you do not know how many columns you need.", "the data is small: the best size is then a noisy guess.", [("cv", "Folds and scoring used to judge each size."), ("min_features_to_select", "Lower limit.")],
       ["The curve is flat over a wide range. Which size would you pick for a cheap medical test?", "Change `scoring` to `roc_auc`."], 'nb::emit("curve", &sel.cv_scores_); nb::emit("best", &sel.n_features_);', plot='''
n, s = zip(*sorted(rs["curve"])); plt.plot(n, s, "o-", ms=4); plt.axvline(rs["best"], ls="--", color="#c44e52", label=f"chosen: {rs['best']}"); plt.xlabel("columns kept"); plt.ylabel("5-fold accuracy"); plt.legend(); plt.tight_layout(); plt.show()''', sup="rfe.support_")
select("select_from_model", "Select from model", "SelectFromModel", 'SelectFromModel::new(Box::new({ let mut f = RandomForestClassifier::default(); f.random_state = Some(0); f }), "mean")', "Trains one model and keeps the columns it considers important enough.", "you already trust a model's importances and want a one-shot selection.", "importances are spread over many near-copies: each then looks unimportant.", [("estimator", "Any model with coefficients or importances."), ("threshold", "`mean`, `median`, `1.5*mean` or a number."), ("max_features", "Upper limit.")],
       ["Use `median` as threshold: exactly half survive.", "Use Lasso-style logistic regression as the judge."], "sel.importances_", "random-forest importance")
select("sequential_feature_selection", "Sequential feature selection", "SequentialFeatureSelector", "SequentialFeatureSelector::new(Box::new(dsml::learn::naive_bayes::GaussianNB::default()), 4, true)", "Starts with nothing and adds the one column that improves the cross-validated score most, again and again (or starts with everything and removes). Works with any model.", "the model has no importances, or you want a very short list.", "there are many columns: every step tries them all.", [("n_features_to_select", "How many to keep."), ("forward", "Add columns (`true`) or remove them (`false`)."), ("cv", "Folds and scoring.")],
       ["Ask for 2 and 8 columns. How fast does accuracy level off?", "Run it backwards. Do you get the same set?"], 'nb::emit("n", &all); nb::emit("f", &few);', plot='''
plt.plot(rs["n"], "s--", label="all 30 columns"); plt.plot(rs["f"], "o-", label="4 selected columns"); plt.xticks(range(5), [f"fold {i + 1}" for i in range(5)]); plt.ylabel("accuracy"); plt.legend(); plt.tight_layout(); plt.show()''')

# ================================ 09 model selection ================================
book(MS, "cross_validation", "Cross-validation", "dsml::learn::model_selection::{cross_validate, KFold, StratifiedKFold, TimeSeriesSplit}", "Splits the data into *k* parts and lets each part be the test set once. You get *k* scores instead of one, so you see both the average and how much luck is involved.", "you compare models or settings.", "rows depend on each other: use group splits for repeated patients and time-ordered splits for forecasting.", "breast_cancer",
     [md("## One split can mislead\n\nWe score the same model on 30 different random splits, then with 5-fold cross-validation."), rs(USES + "use dsml::learn::model_selection::{cross_validate, CvOptions, StratifiedKFold, TimeSeriesSplit, CvSplitter};\nuse std::sync::Arc;\n\n" + load("breast_cancer", "diagnosis") + '''let tree = dsml::make_estimator("DecisionTreeClassifier", &params!{"max_depth" => 4})?;
let mut single = vec![];
for seed in 0..30 {
    let s = train_test_split(&x, &y, 0.2, true, Some(seed))?;
    let mut m = dsml::make_estimator("DecisionTreeClassifier", &params!{"max_depth" => 4})?;
    m.fit(&s.x_train, &s.y_train)?;
    single.push(m.score(&s.x_test, &s.y_test)?);
}
let (lo, hi) = single.iter().fold((1.0f64, 0.0f64), |a, &v| (a.0.min(v), a.1.max(v)));
println!("30 single splits: between {lo:.3} and {hi:.3}, depending only on luck");
let folds = StratifiedKFold { n_splits: 5, shuffle: true, seed: 0 };
let cv = cross_validate(tree.as_ref(), &x, &y, &CvOptions::default().scoring("accuracy").splitter(Arc::new(folds)))?;
println!("5-fold: {:?} -> {:.3} ± {:.3}", cv.test_scores.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>(), cv.mean(), cv.std());
nb::emit("single", &single); nb::emit("folds", &cv.test_scores);'''), py('''
plt.figure(figsize=(7, 2.4)); plt.scatter(rs["single"], np.random.default_rng(0).uniform(0.8, 1.2, 30), alpha=0.6, label="single splits"); plt.scatter(rs["folds"], [2] * 5, color="#dd8452", label="folds"); plt.axvline(np.mean(rs["folds"]), ls="--", color="#dd8452")
plt.yticks([1, 2], ["30 splits", "5-fold"]); plt.xlabel("accuracy"); plt.tight_layout(); plt.show()''')],
     ["Use 10 folds. Does the spread shrink?", "For time series use `TimeSeriesSplit`, which never trains on the future."], [("n_splits", "Number of folds, usually 5 or 10."), ("shuffle", "Mix the rows first. Important if the file is sorted."), ("scoring", "`accuracy`, `f1`, `roc_auc`, `r2`…")])
SVCSET = '''use dsml::learn::{preprocessing::StandardScaler, svm::SVC};

'''
SPIPE = '''let pipe = Pipeline::new(Box::new(SVC::default())).step("scale", Box::new(StandardScaler::new()));
'''
book(MS, "grid_search", "Grid search", "dsml::learn::model_selection::GridSearchCV", "Tries every combination of the values you list and keeps the one with the best cross-validated score.", "there are two or three settings and models train quickly.", "there are many settings: the number of combinations multiplies.", "breast_cancer",
     [md("## Tune a support vector machine\n\nSettings inside a pipeline are written `model__name`."), rs(USES + "use dsml::core::params::param_grid;\nuse dsml::learn::model_selection::GridSearchCV;\n" + SVCSET + ld("breast_cancer", "diagnosis", True) + SPIPE + '''let cs = [0.1, 1.0, 10.0, 100.0];
let gammas = ["0.0001", "0.001", "0.01", "0.1"];
let grid = param_grid(&[("model__c", cs.iter().map(|&v| v.into()).collect()), ("model__gamma", gammas.iter().map(|&v| v.into()).collect())]);
let mut search = GridSearchCV::new(Box::new(pipe), grid);
search.fit(&s.x_train, &s.y_train)?;
println!("{} combinations tried", search.core.cv_results_.len());
println!("best: {:?}, cross-validated accuracy {:.3}", search.core.best_params_, search.core.best_score_);
println!("accuracy on the untouched test rows: {:.3}", search.score(&s.x_test, &s.y_test)?);
let mut table = vec![];
for r in &search.core.cv_results_ { table.push((format!("{}", r.params["model__c"].as_f64()?), format!("{:?}", r.params["model__gamma"]), r.mean_test_score)); }
nb::emit("table", &table);'''), py('''
t = pd.DataFrame(rs["table"], columns=["C", "gamma", "score"]); t["gamma"] = t.gamma.str.extract(r"([0-9.]+)")[0].astype(float); t["C"] = t.C.astype(float)
p = t.pivot(index="C", columns="gamma", values="score"); plt.figure(figsize=(5.4, 3.6)); plt.imshow(p, cmap="viridis"); plt.colorbar(label="accuracy")
for i in range(p.shape[0]):
    for j in range(p.shape[1]): plt.text(j, i, f"{p.iloc[i, j]:.3f}", ha="center", va="center", color="white" if p.iloc[i, j] < 0.95 else "black", fontsize=9)
plt.xticks(range(p.shape[1]), p.columns); plt.yticks(range(p.shape[0]), p.index); plt.xlabel("gamma"); plt.ylabel("C"); plt.tight_layout(); plt.show()''')],
     ["The best cells form a diagonal band. What does that say about C and gamma?", "Why must the final score come from rows the search never saw?"], [("grid", "The lists of values to combine."), ("cv", "Folds and scoring."), ("refit", "Train the winner on all training rows at the end.")])
book(MS, "randomized_search", "Randomised search", "dsml::learn::model_selection::RandomizedSearchCV", "Draws random settings from ranges you define. For the same number of trials it explores more values of each setting than a grid, which pays off when only a few settings matter.", "there are many settings, or you have a fixed budget of trials.", "you have one or two settings with a few sensible values.", "breast_cancer",
     [md("## Twenty random tries"), rs(USES + "use dsml::learn::model_selection::{ParamDist, RandomizedSearchCV};\nuse dsml::learn::ensemble::GradientBoostingClassifier;\n\n" + ld("breast_cancer", "diagnosis", True) + '''let space = vec![("learning_rate", ParamDist::LogUniform(0.005, 0.5)), ("n_estimators", ParamDist::IntRange(20, 150)),
                 ("max_depth", ParamDist::IntRange(1, 4)), ("subsample", ParamDist::Uniform(0.5, 1.0))];
let mut search = RandomizedSearchCV::new(Box::new(GradientBoostingClassifier::default()), space, 20, 0);
search.fit(&s.x_train, &s.y_train)?;
println!("best: {:?}", search.core.best_params_);
println!("cross-validated accuracy {:.3}, on the untouched test rows {:.3}", search.core.best_score_, search.score(&s.x_test, &s.y_test)?);
let mut rows = vec![];
for r in &search.core.cv_results_ { rows.push((r.params["learning_rate"].as_f64()?, r.params["n_estimators"].as_f64()?, r.mean_test_score)); }
nb::emit("rows", &rows);'''), py('''
lr, n, s = zip(*rs["rows"]); c = plt.scatter(lr, n, c=s, s=90, cmap="viridis"); plt.xscale("log"); plt.colorbar(c, label="accuracy"); plt.xlabel("learning_rate"); plt.ylabel("n_estimators"); plt.title("Every dot is one trial"); plt.tight_layout(); plt.show()''')],
     ["Low learning rates need many trees. Can you see it in the plot?", "Change the seed. How different is the winner, and does its score differ?"], [("space", "A range or list per setting. Use `LogUniform` for rates and penalties."), ("n_iter", "Number of trials."), ("seed", "Seed.")])
book(MS, "successive_halving", "Successive halving", "dsml::learn::model_selection::HalvingGridSearchCV", "A tournament. Every candidate first trains on a small part of the data; only the best third moves on to three times as much data, until one is left.", "there are many candidates and training is slow.", "small samples mislead: a setting that shines only with a lot of data may be dropped early.", "digits",
     [md("## A knockout tournament for settings"), rs(USES + "use dsml::core::params::param_grid;\nuse dsml::learn::{model_selection::HalvingGridSearchCV, svm::SVC};\n\n" + ld("digits", "digit", True) + '''let grid = param_grid(&[("c", vec![0.1.into(), 1.0.into(), 10.0.into(), 100.0.into()]), ("gamma", vec!["0.0001".into(), "0.001".into(), "0.01".into()])]);
let mut search = HalvingGridSearchCV::new(Box::new(SVC::default()), grid);
search.min_resources = 150;
search.fit(&s.x_train, &s.y_train)?;
let mut rounds = std::collections::BTreeMap::new();
for r in &search.core.cv_results_ { let e = rounds.entry(r.n_samples).or_insert((0usize, 0.0f64)); e.0 += 1; e.1 = e.1.max(r.mean_test_score); }
for (n, (k, best)) in &rounds { println!("{n:>5} rows: {k:>2} candidates, best score {best:.3}"); }
println!("winner {:?}, accuracy on the untouched test rows {:.3}", search.core.best_params_, search.score(&s.x_test, &s.y_test)?);
nb::emit("rows", &search.core.cv_results_.iter().map(|r| (r.n_samples, r.mean_test_score)).collect::<Vec<_>>());'''), py('''
n, s = zip(*rs["rows"]); plt.scatter(n, s, alpha=0.7); plt.xlabel("rows used"); plt.ylabel("cross-validated accuracy"); plt.title("Fewer and fewer candidates, more and more data"); plt.tight_layout(); plt.show()''')],
     ["How many rows did the tournament read in total, compared with a full grid search?", "Lower `min_resources` to 60. Is the same winner found?"], [("factor", "Keep one in this many candidates each round (3 by default)."), ("min_resources", "Rows in the first round.")])
OBJ = USES + '''use dsml::automl::{@USE@, space::{Dim, SearchSpace}};
use dsml::learn::{preprocessing::StandardScaler, svm::SVR};

''' + load("diabetes", "progression") + '''let space = SearchSpace::new(vec![Dim::log("c", 0.1, 1000.0), Dim::log("gamma", 1e-4, 1.0), Dim::float("epsilon", 0.0, 40.0)]);
// what we maximise: the 5-fold score of a support vector regressor
let mut trace: Vec<(f64, f64, f64)> = vec![];
let mut score = |p: &Params| -> Result<f64> {
    let mut m = SVR::default();
    m.c = p["c"].as_f64()?;
    m.gamma = p["gamma"].as_f64()?.to_string();
    m.epsilon = p["epsilon"].as_f64()?;
    let (c, g) = (m.c, p["gamma"].as_f64()?);
    let cv = cross_val_score(&Pipeline::new(Box::new(m)).step("scale", Box::new(StandardScaler::new())), &x, &y, 5, "r2")?;
    let v = cv.iter().sum::<f64>() / 5.0;
    trace.push((c, g, v));
    Ok(v)
};
'''
OPLOT = '''
c, g, v = map(np.array, zip(*rs["trace"])); fig, ax = plt.subplots(1, 2, figsize=(11, 3.7))
ax[0].plot(v, "o", alpha=0.5); ax[0].plot(np.maximum.accumulate(v), lw=2, label="best so far"); ax[0].set_ylim(max(-0.1, v.min()), v.max() + 0.03); ax[0].set_xlabel("trial"); ax[0].set_ylabel("5-fold R2"); ax[0].legend()
s = ax[1].scatter(c, g, c=np.arange(len(c)), cmap="viridis"); ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("C"); ax[1].set_ylabel("gamma"); plt.colorbar(s, label="trial number"); ax[1].set_title("later trials gather where scores are good"); plt.tight_layout(); plt.show()'''
book(MS, "bayesian_optimization", "Bayesian optimisation", "dsml::automl::bayes::BayesianOptimizer", "Builds a cheap statistical model of \"settings → score\" from the trials so far, and uses it to choose the next most promising trial.", "each trial is expensive and there are few settings.", "trials are cheap (use random search) or there are more than about 20 settings.", "diabetes",
     [md("## Let earlier trials guide later ones"), rs(fill(OBJ, USE="bayes::BayesianOptimizer") + '''let (best, value) = BayesianOptimizer::new(space, 0).maximize(35, |p| score(p))?;
println!("best R2 {value:.3} with {best:?}");
println!("best after 10 trials {:.3}, after 35 trials {value:.3}", trace[..10].iter().map(|t| t.2).fold(f64::MIN, f64::max));
nb::emit("trace", &trace);'''), py(OPLOT)], ["Compare with 35 purely random trials.", "Use `ask` and `tell` to run the trials yourself, for example on another machine."], [("n_initial", "Random trials before the model takes over."), ("acquisition", "How to balance exploring and exploiting."), ("n_candidates", "Points considered for each trial.")])
book(MS, "tpe", "Tree-structured Parzen estimator (TPE)", "dsml::automl::tpe::TpeOptimizer", "Splits past trials into \"good\" and \"bad\", learns where good settings are common and bad ones rare, and samples there next. It is the method behind Optuna and Hyperopt.", "there are many settings, some of them categories.", "you can afford only a handful of trials: it needs some history first.", "diabetes",
     [md("## Sample where good trials cluster"), rs(fill(OBJ, USE="tpe::TpeOptimizer") + '''let (best, value) = TpeOptimizer::new(space, 0).maximize(50, |p| score(p))?;
println!("best R2 {value:.3} with {best:?}");
println!("best after 10 trials {:.3}, after 50 trials {value:.3}", trace[..10].iter().map(|t| t.2).fold(f64::MIN, f64::max));
nb::emit("trace", &trace);'''), py(OPLOT)], ["Compare the pattern of dots with Bayesian optimisation.", "Add a `Dim::cat` for the kernel."], [("n_startup", "Random trials at the start."), ("gamma", "Share of trials counted as good."), ("n_candidates", "Samples compared for each trial.")])
book(MS, "hyperband", "Hyperband", "dsml::automl::hyperband::hyperband", "Runs several knockout tournaments (see successive halving) that differ in how early they judge. It hedges against dropping slow starters too soon.", "training can be stopped early or run on part of the data, and there are many candidates.", "a small budget says nothing about the full result.", "digits",
     [md("## Spend the budget on promising settings\n\nHere the budget is the share of training rows."), rs(USES + "use dsml::automl::{hyperband::hyperband, space::{Dim, SearchSpace}};\nuse dsml::learn::ensemble::ExtraTreesClassifier;\n\n" + ld("digits", "digit", True) + '''let space = SearchSpace::new(vec![Dim::uint("n_estimators", 10, 200), Dim::uint("max_depth", 2, 20), Dim::uint("min_samples_leaf", 1, 20)]);
let v = train_test_split(&s.x_train, &s.y_train, 0.3, true, Some(1))?; // a validation part for the search
let (best, value, trials) = hyperband(&space, 3.0, 1.0 / 9.0, 0, |p, budget| {
    let rows: Vec<usize> = (0..(v.y_train.len() as f64 * budget) as usize).collect();
    let mut m = ExtraTreesClassifier::default();
    m.set_params(p)?;
    m.fit(&v.x_train.select_rows(&rows), &v.y_train[..rows.len()])?;
    m.score(&v.x_test, &v.y_test)
})?;
println!("{} trials, best validation accuracy {value:.3} with {best:?}", trials.len());
let mut m = ExtraTreesClassifier::default();
m.set_params(&best)?;
m.fit(&s.x_train, &s.y_train)?;
println!("retrained on all training rows, accuracy on the untouched test rows: {:.3}", m.score(&s.x_test, &s.y_test)?);
nb::emit("trials", &trials.iter().map(|t| (t.budget, t.score)).collect::<Vec<_>>());'''), py('''
b, s = zip(*rs["trials"]); plt.scatter(np.array(b) * 100 + np.random.default_rng(0).normal(0, 1, len(b)), s, alpha=0.6); plt.xlabel("% of the training rows used"); plt.ylabel("validation accuracy"); plt.tight_layout(); plt.show()''')],
     ["How many trials ran on the full data?", "`dsml::automl::tpe::tpe_halving` combines this idea with TPE. Swap it in."], [("eta", "Keep one in this many candidates per round."), ("min_budget", "Smallest budget, as a share of the full one."), ("seed", "Seed.")])
book(MS, "automl", "AutoML", "dsml::automl::AutoML", "Tries several model families, tunes each one within a time budget, ranks them on a leaderboard and can blend the best.", "you want a strong baseline before doing anything clever.", "you need to understand every choice, or the data has a trap (leakage, duplicates): AutoML will happily exploit it.", "wine",
     [md("## Up to ten seconds of automatic search"), rs(USES + "use dsml::automl::AutoML;\n\n" + ld("wine", "cultivar", True) + '''let mut auto = AutoML::new(10.0); // seconds
auto.fit(&s.x_train, &s.y_train)?;
println!("{}", auto.report_.as_ref().unwrap().render());
println!("best model on the untouched test rows: {:.3}", auto.score(&s.x_test, &s.y_test)?);
nb::emit("board", &auto.leaderboard().iter().map(|r| (r.model.clone(), r.cv_score, r.cv_std)).collect::<Vec<_>>());'''), py('''
n, s, e = zip(*rs["board"]); plt.barh(n, s, xerr=e); plt.xlim(min(s) - 0.1, 1.02); plt.gca().invert_yaxis(); plt.xlabel("cross-validated score"); plt.tight_layout(); plt.show()''')],
     ["Many models tie on this easy data. Which one would you deploy, and why?", "Give it `diabetes`: it detects a regression task by itself."], [("time_budget_secs", "Total time."), ("include", "Restrict the model families."), ("optimizer", "How settings are searched."), ("ensemble_size", "How many models to blend.")])

# ================================ 10 explainability ================================
FOREST = USES + "use dsml::evaluation::explain::@FN@;\n\n" + ld("diabetes", "progression", False) + '''let mut model = dsml::make_estimator("RandomForestRegressor", &params!{"n_estimators" => 200, "min_samples_leaf" => 5, "random_state" => 0})?;
model.fit(&s.x_train, &s.y_train)?;
println!("random forest, R2 on test rows: {:.3}", model.score(&s.x_test, &s.y_test)?);
let names = features.names();
'''
WATER = '''
v = np.array(rs["value"]); o = np.argsort(np.abs(v)); plt.barh(np.array(rs["names"])[o], v[o], color=np.where(v[o] > 0, "#c44e52", "#4c72b0")); plt.axvline(0, color="k", lw=0.8)
plt.xlabel("effect on this patient's predicted progression"); plt.title("Red pushes the prediction up, blue pulls it down"); plt.tight_layout(); plt.show()'''
book(EX, "permutation_importance", "Permutation importance", "dsml::evaluation::explain::permutation_importance", "Shuffles one column at a time and watches how much the score drops. A big drop means that the model relies on that column.", "you want to know what a fitted model uses, whatever its type.", "columns are strongly correlated: shuffling one leaves its twin intact, so both look unimportant.", "diabetes",
     [md("## What does the forest rely on?"), rs(fill(FOREST, FN="permutation_importance") + '''let imp = permutation_importance(model.as_ref(), &s.x_test, &s.y_test, 30, &mut Rng::new(0))?;
for (n, (m, sd)) in names.iter().zip(&imp) { println!("{n:<18} score drops by {m:>6.3} ± {sd:.3}"); }
nb::emit("names", names); nb::emit("imp", &imp);'''), py('''
m, e = map(np.array, zip(*rs["imp"])); o = np.argsort(m); plt.barh(np.array(rs["names"])[o], m[o], xerr=e[o]); plt.xlabel("drop in R2 when shuffled"); plt.tight_layout(); plt.show()''')],
     ["Compute it on the training rows. Why are the numbers larger?", "Which columns could a cheaper clinic leave out?"], [("n_repeats", "Shuffles per column. More gives steadier numbers.")])
book(EX, "shap_values", "Shapley values", "dsml::evaluation::explain::shapley_values", "Splits one prediction fairly among the features, with an idea from game theory: a feature's share is its average contribution over many orders of joining the team. The shares add up to the prediction minus the average (almost exactly here, because we sample the orders).", "you must explain a *single* decision.", "you want causes: it explains the model, not the disease.", "diabetes",
     [md("## Why this prediction for this patient?"), rs(fill(FOREST, FN="shapley_values") + '''let background = s.x_train.select_rows(&(0..60).collect::<Vec<_>>());
let average = { let p = model.predict(&background)?; p.iter().sum::<f64>() / p.len() as f64 };
let p = model.predict(&s.x_test)?;
let who = (0..p.len()).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap(); // the highest predicted risk
let v = shapley_values(model.as_ref(), s.x_test.row(who), &background, 200, None, &mut Rng::new(0))?;
println!("average prediction {average:.0}, this patient {:.0}, sum of the shares {:+.0}", p[who], v.iter().sum::<f64>());
for (j, n) in names.iter().enumerate() { println!("{n:<18} = {:>7.1}  contributes {:>+7.1}", s.x_test.get(who, j), v[j]); }
nb::emit("names", names); nb::emit("value", &v);'''), py(WATER)], ["Explain the patient with the lowest prediction.", "Use a larger background sample. Which numbers move?"], [("background", "Rows that define \"average\"."), ("n_permutations", "Orders to average over: more is steadier and slower.")])
book(EX, "lime", "LIME", "dsml::evaluation::explain::lime_explanation", "Nudges one row in many small ways, watches the model's answers, and fits a simple linear model that is right *near that row*.", "you need a quick, readable explanation of one prediction.", "you need stable numbers: another random seed can change them.", "diabetes",
     [md("## A simple model that is right near one patient"), rs(fill(FOREST, FN="lime_explanation") + '''let p = model.predict(&s.x_test)?;
let who = (0..p.len()).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap();
let (base, w) = lime_explanation(model.as_ref(), s.x_test.row(who), &s.x_train, 3000, None, &mut Rng::new(0))?;
println!("prediction {:.0}; local model intercept {base:.0}", p[who]);
for (n, v) in names.iter().zip(&w) { println!("{n:<18} local weight {v:>+8.3}"); }
nb::emit("names", names); nb::emit("value", &w);'''), py(WATER.replace("effect on this patient's predicted progression", "local weight near this patient"))], ["Run it with three seeds. Which conclusions survive?", "Compare the ranking with the Shapley values of the same patient."], [("n_samples", "Nudged copies to try."), ("x_train", "Used to choose realistic nudges.")])
book(EX, "partial_dependence", "Partial dependence and ICE curves", "dsml::evaluation::explain::{partial_dependence, individual_conditional_expectation}", "Moves one feature through its range while everything else stays put, and draws the average prediction. ICE curves show the same for every row separately.", "you want to see the *shape* of a relationship a model has learned.", "features are correlated: you may be asking about patients who cannot exist.", "diabetes",
     [md("## How does predicted progression change with body-mass index?"), rs(fill(FOREST, FN="{feature_grid, individual_conditional_expectation, partial_dependence}") + '''let j = names.iter().position(|n| n == "bmi").unwrap();
let grid = feature_grid(&s.x_test, j, 25);
let avg = partial_dependence(model.as_ref(), &s.x_test, j, &grid, None)?;
let ice = individual_conditional_expectation(model.as_ref(), &s.x_test.select_rows(&(0..40).collect::<Vec<_>>()), j, &grid, None)?;
println!("average prediction rises from {:.0} at bmi {:.0} to {:.0} at bmi {:.0}", avg[0], grid[0], avg[24], grid[24]);
nb::emit("grid", &grid); nb::emit("avg", &avg); nb::emit("ice", &ice);'''), py('''
for c in rs["ice"]: plt.plot(rs["grid"], c, color="lightgrey", lw=0.8)
plt.plot(rs["grid"], rs["avg"], lw=3, color="#c44e52", label="average"); plt.xlabel("bmi"); plt.ylabel("predicted progression"); plt.legend(); plt.tight_layout(); plt.show()''')],
     ["Repeat for `glucose` and `age`.", "Grey lines that cross hint at interactions. Do you see any?"], [("feature", "Which column to move."), ("grid", "The values to try."), ("class_index", "For classifiers: which class probability to draw.")])
book(EX, "counterfactuals", "Counterfactual explanations", "dsml::evaluation::explain::counterfactual", "Answers \"what would have to be different for the decision to change?\" by looking for a small change that flips the prediction.", "people need to know what they could do about a decision.", "the suggested change is impossible (nobody gets younger): always check it.", "anes96",
     [md("## What would flip a predicted vote?"), rs(USES + "use dsml::evaluation::explain::counterfactual;\n\n" + ld("anes96", "vote", True, ["TVnews", "selfLR", "PID", "age", "educ", "income"]) + '''let names = ["TVnews", "selfLR", "PID", "age", "educ", "income"];
let mut model = dsml::make_estimator("LogisticRegression", &Params::new())?;
model.fit(&s.x_train, &s.y_train)?;
println!("accuracy on test voters {:.3}", model.score(&s.x_test, &s.y_test)?);
let p = model.predict(&s.x_test)?;
let mut changed = vec![0usize; names.len()];
for i in 0..60 {
    let Some(new) = counterfactual(model.as_ref(), s.x_test.row(i), 1.0 - p[i], &s.x_train, 2)? else { continue };
    let diff: Vec<String> = (0..names.len()).filter(|&j| new[j] != s.x_test.get(i, j)).map(|j| { changed[j] += 1; format!("{} {} -> {:.1}", names[j], s.x_test.get(i, j), new[j]) }).collect();
    if i < 5 { println!("voter {i}: predicted {} but would flip with {}", ["Clinton", "Dole"][p[i] as usize], diff.join(", ")); }
}
nb::emit("names", &names); nb::emit("changed", &changed);'''), py('''
plt.bar(rs["names"], rs["changed"]); plt.ylabel("times changed"); plt.title("What it takes to flip 60 predictions"); plt.tight_layout(); plt.show()''')],
     ["Allow only one change (`max_changes = 1`).", "Which of these features could a person really change?"], [("target", "The answer you want instead."), ("max_changes", "How many features may change.")])
book(EX, "drift_detection", "Drift detection", "dsml::evaluation::drift::DriftMonitor", "Compares today's data with the data a model was trained on and warns when a column no longer looks the same, before accuracy quietly decays.", "a model runs in production for months.", "you can measure accuracy directly every day: that is a better alarm.", "macrodata",
     [md("## Would a 1960s model still apply in the 2000s?\n\nThe reference is the US economy from 1959 to 1979. We compare it with later decades."), rs(USES + '''use dsml::evaluation::drift::DriftMonitor;

let df = read_csv("../data/macrodata.csv", &CsvOptions::default())?;
let names = ["infl", "unemp", "tbilrate", "realint"];
let x = df.to_matrix(Some(&names))?;
let year = df.to_matrix(Some(&["year"]))?.col(0);
let part = |a: f64, b: f64| x.select_rows(&(0..year.len()).filter(|&i| year[i] >= a && year[i] < b).collect::<Vec<_>>());
let monitor = DriftMonitor::new(part(1959.0, 1980.0));
let mut heat = vec![];
for (a, b) in [(1959.0, 1980.0), (1980.0, 1990.0), (1990.0, 2000.0), (2000.0, 2010.0)] {
    let r = monitor.check(&part(a, b))?;
    println!("{a}-{b}: {}", r.iter().map(|f| format!("{} PSI {:.2}{}", names[f.feature], f.psi, if f.drifted { " DRIFT" } else { "" })).collect::<Vec<_>>().join(", "));
    heat.push(r.iter().map(|f| f.psi).collect::<Vec<_>>());
}
nb::emit("names", &names); nb::emit("heat", &heat);'''), py('''
h = np.array(rs["heat"]); plt.figure(figsize=(6, 3.2)); plt.imshow(np.clip(h, 0, 3), cmap="Reds"); plt.colorbar(label="PSI (above 0.2 = shifted)")
plt.xticks(range(4), rs["names"]); plt.yticks(range(4), ["1959–79 (reference)", "1980s", "1990s", "2000s"]); plt.tight_layout(); plt.show()''')],
     ["Which column drifted most, and what happened in the economy then?", "With only 40 quarters per decade PSI is noisy. Compare with the KS p-value in the report."], [("psi_threshold", "Population stability index that counts as drift (0.2 is common)."), ("p_value_threshold", "Limit for the Kolmogorov–Smirnov test.")])
