"""Regression and classification notebooks (all registered estimators)."""
from common import DATA, USES, book, fill, load, make, md, params, py, rs, sweep

R, C = "01_regression", "02_classification"

REG = '''
@LOAD@let s = train_test_split(&x, &y, 0.25, false, Some(42))?;

let mut model = @MAKE@;
model.fit(&s.x_train, &s.y_train)?;
let pred = model.predict(&s.x_test)?;

// a useful model must beat the simplest guess: always answer with the training average
let average = s.y_train.iter().sum::<f64>() / s.y_train.len() as f64;
let guess = vec![average; pred.len()];
use dsml::evaluation::regression::{mean_absolute_error, r2_score};
println!("trained on {} rows, tested on {}", s.y_train.len(), s.y_test.len());
println!("mean absolute error: model {:.3}, always guessing the average {:.3}",
         mean_absolute_error(&s.y_test, &pred)?, mean_absolute_error(&s.y_test, &guess)?);
println!("R2 (1 is perfect, 0 is no better than the average): {:.3}", r2_score(&s.y_test, &pred)?);
nb::emit("truth", &s.y_test);
nb::emit("pred", &pred);
nb::emit("names", &@NAMES@);
nb::emit("importance", &model.feature_importances().unwrap_or_default());
'''
REG_PLOT = '''
imp = rs["importance"]
fig, ax = plt.subplots(1, 2 if imp else 1, figsize=(11 if imp else 5, 3.8), squeeze=False); ax = ax[0]
ax[0].scatter(rs["truth"], rs["pred"], s=18, alpha=0.7)
lim = [min(rs["truth"]), max(rs["truth"])]
ax[0].plot(lim, lim, "k--", lw=1); ax[0].set_xlabel("true @TARGET@"); ax[0].set_ylabel("predicted"); ax[0].set_title("Test rows: closer to the line is better")
if imp:
    order = np.argsort(imp)[-12:]
    ax[1].barh(np.array(rs["names"])[order], np.array(imp)[order]); ax[1].set_title("Weight given to each feature")
plt.tight_layout(); plt.show()
'''

CURVE = '''
let df = read_csv("../data/@DS@.csv", &CsvOptions::default())?;
let x = df.to_matrix(Some(&["@X@"]))?;
let y = df.to_matrix(Some(&["@Y@"]))?.col(0);

let mut model = @MAKE@;
model.fit(&x, &y)?;
let mut line = dsml::make_estimator("LinearRegression", &Params::new())?;
line.fit(&x, &y)?;

// predictions on an even grid, to draw the fitted curve
let (lo, hi) = (x.col_min_max().0[0], x.col_min_max().1[0]);
let grid: Vec<f64> = (0..200).map(|i| lo + (hi - lo) * i as f64 / 199.0).collect();
let g = Matrix::column(&grid);
use dsml::evaluation::regression::median_absolute_error;
println!("typical (median) error: @SHORT@ {:.3}, ordinary least squares {:.3}",
         median_absolute_error(&y, &model.predict(&x)?)?, median_absolute_error(&y, &line.predict(&x)?)?);
nb::emit("x", &x.col(0)); nb::emit("y", &y); nb::emit("grid", &grid);
nb::emit("curve", &model.predict(&g)?); nb::emit("line", &line.predict(&g)?);
'''
CURVE_PLOT = '''
plt.scatter(rs["x"], rs["y"], s=14, alpha=0.5, color="grey", label="data")
plt.plot(rs["grid"], rs["line"], "--", color="#c44e52", label="ordinary least squares")
plt.plot(rs["grid"], rs["curve"], lw=2.2, color="#4c72b0", label="@SHORT@")
plt.xlabel("@X@"); plt.ylabel("@Y@"); plt.legend(); plt.tight_layout(); plt.show()
'''


def reg(slug, title, name, what, good, bad, ds, target, p, sw, settings, tries, columns=None, scale=False, curve=None, api=None, sweep_on=None):
    names = "features.names()" if not columns else "vec![%s]" % ", ".join('"%s"' % c for c in columns)
    cells = []
    if curve:
        cds, cx, cy, note = curve
        kw = dict(DS=cds, X=cx, Y=cy, SHORT=name)
        cells += [md("## See the fit\n\n" + note), rs(USES + fill(CURVE, MAKE=make(name, p, scale), **kw)), py(fill(CURVE_PLOT, **kw))]
    if ds:
        cells += [md("## Train and test\n\nWe hide a quarter of the rows, train on the rest, and score the hidden part." + (" The features are standardised first, because this method is sensitive to their scale." if scale else "")),
                  rs(USES + fill(REG, LOAD=load(ds, target, columns), MAKE=make(name, p, scale), NAMES=names)), py(fill(REG_PLOT, TARGET=target))]
        if sw:
            if sweep_on:
                cells.append(md("## A larger data set\n\nSixteen rows are too few to compare settings, so we switch to the diabetes study.\n\n" + DATA[sweep_on[0]][1]))
            cells += sweep(name, *(sweep_on or (ds, target)), columns, p, scale, sw[0], sw[1], "r2", "R2")
    data = list(dict.fromkeys(([curve[0]] if curve else []) + ([ds] if ds else [])))
    book(R, slug, title, api or 'dsml::make_estimator("%s", …)' % name, what, good, bad, data, cells, tries, settings)


CLF = '''
@LOAD@let classes = classes.unwrap_or_else(|| (0..10).map(|d| d.to_string()).collect());
let s = train_test_split(&x, &y, 0.25, true, Some(42))?; // `true` keeps the class proportions

let mut model = @MAKE@;
model.fit(&s.x_train, &s.y_train)?;
let pred = model.predict(&s.x_test)?;

use dsml::evaluation::classification::{accuracy_score, confusion_matrix, f1_score, Average};
let most_common = (0..classes.len()).map(|c| s.y_test.iter().filter(|&&v| v == c as f64).count()).max().unwrap();
println!("trained on {} rows, tested on {}", s.y_train.len(), s.y_test.len());
println!("accuracy {:.3} (always guessing the most common class: {:.3})", accuracy_score(&s.y_test, &pred)?, most_common as f64 / pred.len() as f64);
println!("macro F1 {:.3}", f1_score(&s.y_test, &pred, Average::Macro)?);
nb::emit("classes", &classes);
nb::emit("confusion", &confusion_matrix(&s.y_test, &pred)?.1.to_rows());
nb::emit("names", &@NAMES@);
nb::emit("importance", &model.feature_importances().unwrap_or_default());
'''
CLF_PLOT = '''
imp, cm = rs["importance"], np.array(rs["confusion"]).astype(int)
fig, ax = plt.subplots(1, 2 if imp else 1, figsize=(11 if imp else 4.6, 3.9), squeeze=False); ax = ax[0]
ax[0].imshow(cm, cmap="Blues"); ax[0].set_xticks(range(len(cm)), rs["classes"], rotation=30); ax[0].set_yticks(range(len(cm)), rs["classes"])
for i in range(len(cm)):
    for j in range(len(cm)):
        ax[0].text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
ax[0].set_xlabel("predicted"); ax[0].set_ylabel("true"); ax[0].set_title("Confusion matrix (test rows)")
if imp:
    order = np.argsort(imp)[-12:]
    ax[1].barh(np.array(rs["names"])[order], np.array(imp)[order]); ax[1].set_title("Weight given to each feature")
plt.tight_layout(); plt.show()
'''


def clf(slug, title, name, what, good, bad, ds, target, p, sw, settings, tries, columns=None, scale=False, extra=(), api=None):
    names = "features.names()" if not columns else "vec![%s]" % ", ".join('"%s"' % c for c in columns)
    cells = [md("## Train and test\n\nWe hide a quarter of the rows, train on the rest, and score the hidden part. A **confusion matrix** then shows which classes get mixed up: good predictions sit on the diagonal." + (" The features are standardised first, because this method is sensitive to their scale." if scale else "")),
             rs(USES + fill(CLF, LOAD=load(ds, target, columns, True), MAKE=make(name, p, scale), NAMES=names)), py(CLF_PLOT)]
    if sw:
        cells += sweep(name, ds, target, columns, p, scale, sw[0], sw[1], "accuracy", "accuracy")
    cells += list(extra)
    book(C, slug, title, api or 'dsml::make_estimator("%s", …)' % name, what, good, bad, ds, cells, tries, settings)


# ================================ regression ================================
reg("linear_regression", "Linear regression", "LinearRegression",
    "Draws the straight line (or flat plane) that passes as close as possible to the data, by minimising the squared errors. Each feature gets one coefficient: how much the prediction moves when that feature grows by one unit.",
    "you want a fast, explainable baseline, or you care about the size of each effect.", "the relationship is curved, features are nearly copies of each other, or a few extreme rows dominate.",
    "diabetes", "progression", {}, ("fit_intercept", [True, False]),
    [("fit_intercept", "Learn a constant offset. Turn it off only when the line must pass through zero.")],
    ["Predict `progression` from `bmi` alone by passing `Some(&[\"bmi\"])` to `to_matrix`. How much accuracy do you lose?", "The bar chart uses raw units. Standardise the features first (see the Ridge notebook) and compare which ones now look important."],
    curve=("engel", "income", "foodexp", "With one feature we can draw the model. Richer families spend more on food, but the points spread out as income grows."))
reg("ridge", "Ridge regression", "Ridge",
    "Linear regression with a penalty on the *squared* size of the coefficients. The penalty pulls them towards zero, which steadies the model when features overlap.",
    "features are correlated, or there are many of them compared with the number of rows.", "you want some coefficients to become exactly zero (use Lasso).",
    "longley", "employed", {"alpha": 0.1}, ("alpha", [0.001, 0.1, 1.0, 10.0, 100.0, 1000.0]),
    [("alpha", "Strength of the penalty. 0 is ordinary least squares; large values flatten everything towards the average."), ("fit_intercept", "Learn a constant offset.")],
    ["Swap `Ridge` for `LinearRegression` and compare the bar chart. Which coefficients calm down?", "The test part of the Longley data has four rows. Change the split seed (`Some(42)`) a few times: how much does the score move?"], scale=True, sweep_on=("diabetes", "progression"))
reg("lasso", "Lasso", "Lasso",
    "Linear regression with a penalty on the *absolute* size of the coefficients. Weak features are pushed to exactly zero, so the model selects features while it fits.",
    "you suspect only a few features matter and want a short, readable model.", "groups of correlated features all matter: Lasso keeps one and drops the others almost at random.",
    "diabetes", "progression", {"alpha": 2.0}, ("alpha", [0.01, 0.1, 1.0, 2.0, 5.0, 20.0]),
    [("alpha", "Strength of the penalty: larger means fewer features survive."), ("max_iter", "Coordinate-descent rounds."), ("tol", "Stop when coefficients move less than this.")],
    ["Raise `alpha` to 10 and count the bars that remain. Would a doctor agree with the survivors?", "Compare with Elastic Net, which handles correlated features more gracefully."], scale=True)
reg("elastic_net", "Elastic Net", "ElasticNet",
    "Blends the Ridge and Lasso penalties. It can drop useless features like Lasso, but keeps groups of correlated features together like Ridge.",
    "there are many correlated features and you still want a sparse model.", "you have few features: plain Ridge is simpler to tune.",
    "diabetes", "progression", {"alpha": 0.5, "l1_ratio": 0.5}, ("l1_ratio", [0.05, 0.25, 0.5, 0.75, 0.95]),
    [("alpha", "Overall strength of the penalty."), ("l1_ratio", "The mix: 1 is pure Lasso, 0 is pure Ridge.")],
    ["Sweep `alpha` instead of `l1_ratio`. Which one matters more here?", "Set `l1_ratio` to 1.0 and check that the bars match the Lasso notebook for the same `alpha`."], scale=True)
reg("bayesian_ridge", "Bayesian ridge regression", "BayesianRidge",
    "Ridge regression that chooses its own penalty. It treats the coefficients and the noise level as uncertain quantities and estimates both from the data.",
    "you want Ridge without tuning `alpha`, or need an error bar with each prediction.", "the data is very large: the estimate is refined in several passes.",
    "diabetes", "progression", {}, None, [("max_iter", "Rounds used to refine the noise and weight estimates."), ("tol", "Stop when the weights stop moving.")],
    ["`BayesianRidge::predict_with_std` also returns a standard deviation. Print it for a few test patients.", "Compare the score with `Ridge` for several values of `alpha`. Did the automatic choice do well?"], scale=True)
reg("huber_regression", "Huber regression", "HuberRegressor",
    "Treats small errors like least squares and large errors more gently, so a few wild rows cannot drag the line away.",
    "the data has outliers in the target.", "outliers are in the *features*: a robust loss on the target does not protect against those (try RANSAC or Theil–Sen).",
    "stackloss", "stack_loss", {}, None,
    [("epsilon", "Errors larger than `epsilon` times the noise scale count as outliers. Smaller is more robust."), ("alpha", "Ridge penalty on the coefficients.")],
    ["Raise `epsilon` to 100. The two lines should meet: why?", "Multiply one `foodexp` value by 10 in a copy of the CSV and see which line moves."],
    curve=("engel", "income", "foodexp", "The two richest families spend far less on food than the trend suggests, and they pull the least-squares line down."))
reg("quantile_regression", "Quantile regression", "QuantileRegressor",
    "Predicts a chosen quantile instead of the average. With `quantile = 0.5` it gives the median; with 0.9 it gives the level that 90% of cases stay below.",
    "you need a range or a worst case (delivery times, budgets, load), or the spread grows with the feature.", "you only need the average: least squares uses the data more efficiently.",
    None, None, {"quantile": 0.5, "alpha": 0.0}, None, [("quantile", "Which quantile to predict, between 0 and 1."), ("alpha", "Lasso-style penalty on the coefficients.")],
    ["Add the 0.25 and 0.75 lines. Do half of the families lie between them?", "Fit the 0.9 quantile of `mdvis` in the RAND health data. Which features raise the number of visits of heavy users?"],
    curve=("engel", "income", "foodexp", "This is the median line. Half of the families lie above it."))
reg("ransac", "RANSAC", "RANSACRegressor",
    "Fits a line to a few random points, counts how many other points agree with it, repeats, and keeps the line with the most supporters. Points that never agree are treated as outliers and ignored.",
    "a sizeable share of the rows is simply wrong (sensor glitches, bad matches).", "the data is noisy but has no true outliers: RANSAC then throws away good information.",
    "stackloss", "stack_loss", {"random_state": 0}, None,
    [("residual_threshold", "How close a point must be to count as a supporter. By default it is set from the spread of the target."), ("max_trials", "Random attempts."), ("min_samples", "Points per attempt."), ("random_state", "Seed, for repeatable results.")],
    ["Change `random_state` a few times. How stable is the line?", "Set `residual_threshold` to 50.0 and then 400.0 on the Engel data."],
    curve=("engel", "income", "foodexp", "RANSAC follows the dense crowd of ordinary families and ignores the unusual ones."))
reg("theil_sen", "Theil–Sen regression", "TheilSenRegressor",
    "Fits many lines through small random groups of points and takes the median of their slopes. A median hardly notices outliers, so up to roughly 29% bad rows are tolerated with one feature.",
    "you want a robust line without setting an outlier threshold.", "there are many features: robustness fades and the cost grows.",
    "stackloss", "stack_loss", {"random_state": 0}, None, [("n_subsamples", "How many random groups to fit."), ("random_state", "Seed, for repeatable results.")],
    ["Compare this line with the Huber and RANSAC notebooks. Which would you trust for a rich family?", "Plot the yearly Nile flow against `year` and fit the trend robustly."],
    curve=("engel", "income", "foodexp", "The median of many slopes gives a line that the rich outliers cannot tilt."))
reg("poisson_regression", "Poisson regression", "PoissonRegressor",
    "Regression for **counts**: 0, 1, 2, 3… It models the logarithm of the expected count, so predictions are never negative, and it expects larger counts to vary more.",
    "the target counts events: visits, calls, defects, goals.", "counts vary much more than their average (over-dispersion). Predicted averages stay useful, but do not trust error bars.",
    "randhie", "mdvis", {"alpha": 0.001}, ("alpha", [0.0001, 0.001, 0.01, 0.1, 1.0]),
    [("alpha", "Ridge penalty."), ("max_iter", "Solver iterations.")],
    ["Doctor visits are hard to predict from these columns, so R2 is low. Is the mean absolute error still better than guessing?", "Fit `LinearRegression` on the same data and count its negative predictions."], scale=True)
reg("gamma_regression", "Gamma regression", "GammaRegressor",
    "Regression for **positive, skewed amounts** such as durations and costs. It assumes the spread grows in proportion to the average, and predictions stay positive.",
    "the target is strictly positive with a long right tail: claim sizes, waiting times, incomes.", "the target contains zeros (use Poisson or Tweedie).",
    "strikes", "duration", {"alpha": 0.0}, None,
    [("alpha", "Ridge penalty."), ("max_iter", "Solver iterations.")],
    ["With one weak feature the score is poor, and that is an honest result. What else would you want to know about a strike?", "`dsml::learn::linear::GlmRegressor::tweedie(1.5, 0.0)` sits between Poisson and Gamma. Try it on `randhie`."],
    curve=("strikes", "iprod", "duration", "Strikes tend to be shorter when industrial production is unexpectedly high. The Gamma curve bends and can never go below zero."))
reg("sgd_regression", "SGD regression", "SGDRegressor",
    "Learns a linear model one row at a time with **stochastic gradient descent**: predict, look at the error, nudge the coefficients, repeat.",
    "there are too many rows to solve the equations in one go.", "the data is small: exact solvers are quicker and need no tuning.",
    "diabetes", "progression", {"random_state": 0}, ("alpha", [0.00001, 0.0001, 0.001, 0.01, 0.1]),
    [("eta0", "Starting step size. Too large diverges, too small crawls."), ("alpha", "Penalty strength."), ("loss", "`squared_error`, `huber`, `epsilon_insensitive`…"), ("max_iter", "Passes over the data.")],
    ["Remove the scaling step from the pipeline. What happens, and why?", "Compare the coefficients with `LinearRegression`."], scale=True)
reg("isotonic_regression", "Isotonic regression", "IsotonicRegression",
    "Fits the best curve that **only ever goes up** (or only down). It assumes nothing else about the shape, so the result is a staircase.",
    "you know the relationship is monotonic: dose and response, or raw score and probability.", "you need to extrapolate, or have more than one feature.",
    None, None, {}, None, [("increasing", "Direction of the curve (a field of the struct)."), ("y_min / y_max", "Clip the output to a range.")],
    ["Fit `co2` against the row number. How well does an upward staircase follow the yearly wave?", "Isotonic regression also repairs over-confident classifiers: see the calibration notebook in `03_ensembles_and_meta`."],
    curve=("engel", "income", "foodexp", "Food spending should not fall when income rises. Isotonic regression enforces exactly that."))
reg("knn_regression", "k-nearest-neighbours regression", "KNeighborsRegressor",
    "Predicts the average of the *k* most similar training rows. There is no training beyond storing the data.",
    "the relationship is irregular and you have plenty of rows with few features.", "there are many features (everything becomes equally far away) or predictions must be instant.",
    "diabetes", "progression", {"n_neighbors": 15}, ("n_neighbors", [1, 3, 5, 10, 20, 40]),
    [("n_neighbors", "How many neighbours vote. Small follows noise, large blurs detail."), ("weights", "`uniform`, or `distance` to trust closer rows more."), ("metric", "How distance is measured.")],
    ["Set `n_neighbors` to 1 and look at the curve. What does over-fitting look like?", "Drop the scaling step. Which feature takes over the distance?"], scale=True,
    curve=("engel", "income", "foodexp", "The prediction is a local average, so it bends with the data and goes flat at the edges."))
reg("decision_tree_regression", "Decision tree regression", "DecisionTreeRegressor",
    "Asks a chain of yes/no questions (\"is bmi above 27?\") and answers with the average of the training rows that end up in the same leaf.",
    "you need rules a person can read, or have mixed features with interactions.", "you want the best accuracy: one tree is unstable, and a forest of them is better.",
    "diabetes", "progression", {"max_depth": 3}, ("max_depth", [1, 2, 3, 5, 8, 15]),
    [("max_depth", "Longest chain of questions. The main guard against over-fitting."), ("min_samples_leaf", "Smallest allowed leaf."), ("ccp_alpha", "Prune branches that add little.")],
    ["Use `dsml::learn::tree::DecisionTreeRegressor` directly and print `export_text(None)` to read the rules.", "At which depth does the cross-validated score start to fall? That is over-fitting."],
    curve=("engel", "income", "foodexp", "Each flat step is one leaf of the tree."))
reg("random_forest_regression", "Random forest regression", "RandomForestRegressor",
    "Averages hundreds of deep trees. Each one sees a random sample of rows and a random subset of features at every split, so their mistakes differ and cancel out.",
    "you want strong results on tabular data with almost no tuning.", "you must extrapolate beyond the training range: averages of leaves cannot.",
    "diabetes", "progression", {"n_estimators": 200, "random_state": 0}, ("min_samples_leaf", [1, 3, 5, 10, 20]),
    [("n_estimators", "Number of trees. More is never worse, only slower."), ("max_features", "Features tried at each split."), ("min_samples_leaf", "Larger leaves give smoother predictions."), ("random_state", "Seed.")],
    ["Compare 10, 100 and 500 trees. Where does the gain stop?", "Compare the importance chart with the linear-regression coefficients. Do they agree on `bmi`?"])
reg("extra_trees_regression", "Extra trees regression", "ExtraTreesRegressor",
    "Like a random forest, but the split points are drawn at random instead of searched for. Trees become cheaper and more different from each other, which often smooths the result.",
    "a random forest works but over-fits a little, or training time matters.", "many features are pure noise: random splits waste effort on them.",
    "diabetes", "progression", {"n_estimators": 200, "random_state": 0}, ("min_samples_leaf", [1, 3, 5, 10, 20]),
    [("n_estimators", "Number of trees."), ("max_features", "Features tried at each split."), ("min_samples_leaf", "Smallest leaf.")],
    ["Time this against `RandomForestRegressor` with 1,000 trees.", "Which of the two scores better here in 5-fold cross-validation?"])
reg("adaboost_regression", "AdaBoost regression", "AdaBoostRegressor",
    "Trains small trees one after another. Rows that were predicted badly get more weight in the next round, and the final answer is a weighted median of all trees.",
    "you want a simple boosted model that is hard to misconfigure.", "the data has outliers: AdaBoost keeps raising their weight.",
    "diabetes", "progression", {"n_estimators": 100, "random_state": 0}, ("max_depth", [1, 2, 3, 5, 8]),
    [("n_estimators", "Number of rounds."), ("learning_rate", "How much each round counts."), ("max_depth", "Size of each small tree.")],
    ["Lower `learning_rate` to 0.1 and raise `n_estimators`. Does it help?", "Compare with gradient boosting on the same data."])
reg("gradient_boosting_regression", "Gradient boosting regression", "GradientBoostingRegressor",
    "Builds small trees in sequence, each one predicting the *errors* left by the trees before it. Many small corrections add up to a precise model.",
    "you want top accuracy on small or medium tables and can tune a little.", "there are hundreds of thousands of rows (use the histogram version).",
    "diabetes", "progression", {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 3, "random_state": 0}, ("n_estimators", [10, 30, 100, 300, 600]),
    [("learning_rate", "Size of each correction. Smaller needs more trees but generalises better."), ("n_estimators", "Number of trees. Too many over-fits, unlike in a forest."), ("max_depth", "Size of each tree."), ("subsample", "Use a random part of the rows per tree.")],
    ["The sweep shows the score falling with too many trees. Halve `learning_rate`: where is the peak now?", "Set `subsample` to 0.5."])
reg("hist_gradient_boosting_regression", "Histogram gradient boosting regression", "HistGradientBoostingRegressor",
    "Gradient boosting that first sorts every feature into at most 255 bins. Finding splits becomes much cheaper, so it scales to millions of rows, the same idea as LightGBM and XGBoost's `hist` mode. It also accepts missing values directly.",
    "the table is large or has gaps.", "you only have a few hundred rows: plain gradient boosting or a forest is as good.",
    "randhie", "mdvis", {"max_iter": 60, "learning_rate": 0.05, "min_samples_leaf": 40}, ("max_iter", [10, 30, 60, 150, 300]),
    [("max_iter", "Number of trees."), ("learning_rate", "Size of each correction."), ("max_leaf_nodes", "Size of each tree."), ("min_samples_leaf", "Smallest leaf."), ("loss", "`squared_error`, `poisson`, `quantile`…")],
    ["Doctor visits are counts. Set `loss` to `poisson` and compare.", "Set `max_bins` to 16. How much accuracy does the coarser histogram cost?"])
reg("svr", "Support vector regression", "SVR",
    "Fits a tube around the data and only pays for points outside it. With an RBF kernel the tube can bend. Only the points on or outside the tube, the *support vectors*, shape the result.",
    "you have a small or medium data set with a smooth, curved relationship.", "there are tens of thousands of rows: training cost grows faster than the data.",
    "diabetes", "progression", {"c": 50.0, "epsilon": 5.0}, ("c", [0.1, 1.0, 10.0, 50.0, 200.0, 1000.0]),
    [("c", "Price of leaving the tube. Larger follows the data more closely."), ("epsilon", "Half-width of the tube, in units of the target."), ("kernel", "`rbf`, `linear`, `poly`, `sigmoid`."), ("gamma", "Reach of each point: `scale`, `auto` or a number as text.")],
    ["Set `kernel` to `linear`. Is the bend worth it here?", "`epsilon` is in units of the target. What would you choose for `foodexp`?"], scale=True,
    curve=("engel", "income", "foodexp", "The kernel lets the curve flatten where richer families stop spending proportionally more."))
reg("mlp_regression", "Neural network regression (MLP)", "MLPRegressor",
    "A multi-layer perceptron: layers of simple units, each a weighted sum followed by a bend (ReLU). Trained with gradient descent, it can approximate any smooth function.",
    "the relationship is complex and you have plenty of data.", "the table is small: boosted trees and linear models usually win, as you may see here.",
    "diabetes", "progression", {"hidden_layer_sizes": "32,16", "alpha": 0.01, "learning_rate_init": 0.003, "max_iter": 150}, ("alpha", [0.0001, 0.01, 0.1, 1.0]),
    [("hidden_layer_sizes", "Units per layer, for example `64,32`."), ("alpha", "Weight decay, which fights over-fitting."), ("learning_rate_init", "Step size."), ("early_stopping", "Stop when a held-out part stops improving.")],
    ["Try `hidden_layer_sizes` of `4` and `256,256`. Which over-fits?", "Turn on `early_stopping`."], scale=True)
book(R, "gaussian_process_regression", "Gaussian process regression", "dsml::probabilistic::gp::GaussianProcessRegressor",
     "Imagines every smooth curve that could explain the data and averages those that fit. Far from the data the possible curves disagree, so the model *knows when it does not know*.",
     "data is scarce and you need trustworthy uncertainty, as in experiments and simulations.", "there are more than a few thousand rows: the cost grows with the cube of the data.",
     "nile", [md("## Fit a curve with an error band\n\nWe standardise year and volume, fit the process, and ask for predictions up to 1990, twenty years past the last measurement."),
              rs(USES + '''use dsml::probabilistic::gp::GaussianProcessRegressor;

let df = read_csv("../data/nile.csv", &CsvOptions::default())?;
let (year, vol) = (df.to_matrix(Some(&["year"]))?.col(0), df.to_matrix(Some(&["volume"]))?.col(0));
let mean = vol.iter().sum::<f64>() / 100.0;
let sd = (vol.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 100.0).sqrt();
let t = |y: f64| (y - 1920.0) / 10.0; // decades
let x = Matrix::column(&year.iter().map(|&y| t(y)).collect::<Vec<_>>());
let z: Vec<f64> = vol.iter().map(|v| (v - mean) / sd).collect();

let mut gp = GaussianProcessRegressor::new(1.0, 0.5);
gp.optimize = true; // choose the length scale and the noise from the data
gp.fit(&x, &z)?;
let grid: Vec<f64> = (0..240).map(|i| 1871.0 + i as f64 / 2.0).collect();
let (mu, s) = gp.predict_dist(&Matrix::column(&grid.iter().map(|&y| t(y)).collect::<Vec<_>>()))?;
println!("log marginal likelihood {:.1}", gp.log_marginal_likelihood_);
for y in [1920.0, 1970.0, 1990.0] {
    let i = ((y - 1871.0) * 2.0) as usize;
    println!("{y}: {:.0} ± {:.0}", mean + sd * mu[i], sd * s[i]);
}
nb::emit("year", &year); nb::emit("vol", &vol); nb::emit("grid", &grid);
nb::emit("mu", &mu.iter().map(|m| mean + sd * m).collect::<Vec<_>>());
nb::emit("sd", &s.iter().map(|v| sd * v).collect::<Vec<_>>());'''),
              py('''
mu, sd = np.array(rs["mu"]), np.array(rs["sd"])
plt.scatter(rs["year"], rs["vol"], s=14, color="grey", label="measured")
plt.plot(rs["grid"], mu, color="#4c72b0", label="prediction")
plt.fill_between(rs["grid"], mu - 2 * sd, mu + 2 * sd, alpha=0.2, label="±2 standard deviations")
plt.axvline(1970, ls="--", color="k", lw=1); plt.xlabel("year"); plt.ylabel("flow"); plt.legend(); plt.tight_layout(); plt.show()''')],
     ["Set `optimize` to false and try length scales of 0.1 and 5. What goes wrong in each case?", "Remove 1900–1920 before fitting. What happens to the band there?"],
     [("length_scale", "How quickly the curve may wiggle."), ("noise", "How noisy the measurements are."), ("optimize", "Choose both from the data.")])

book(R, "bayesian_linear_regression", "Bayesian linear regression", "dsml::probabilistic::bayes::BayesianLinearRegression",
     "Linear regression that returns a *distribution* over lines instead of one line. Each prediction comes with an error bar that widens away from the data.",
     "you want honest uncertainty from a simple model, or need to blend in prior knowledge.", "the relationship is not linear: the error bars are only right if the model is.",
     "engel", [md("## Fit and read the uncertainty\n\nWe pretend that only 12 families were surveyed, then compare with all 235."),
               rs(USES + '''use dsml::probabilistic::bayes::BayesianLinearRegression;

let df = read_csv("../data/engel.csv", &CsvOptions::default())?;
let k = 1000.0; // work in thousands of francs, so that both columns are near 1
let (inc, food) = (df.to_matrix(Some(&["income"]))?.scale(1.0 / k), df.to_matrix(Some(&["foodexp"]))?.scale(1.0 / k).col(0));
let grid = Matrix::from_fn(100, 1, |i, _| 0.3 + 4.7 * i as f64 / 99.0);
for (name, n) in [("few", 12), ("all", 235)] {
    let rows: Vec<usize> = (0..n).map(|i| i * 235 / n).collect();
    let y: Vec<f64> = rows.iter().map(|&i| food[i]).collect();
    let mut m = BayesianLinearRegression::new(1.0, 75.0); // prior precision, noise precision
    m.fit(&inc.select_rows(&rows), &y)?;
    let (mu, sd) = m.predict_dist(&grid)?;
    println!("{n:>3} families: food spending at income 4000 is {:.0} ± {:.0}", k * mu[78], k * sd[78]);
    nb::emit(name, &(mu, sd, inc.select_rows(&rows).col(0), y));
}
nb::emit("grid", &grid.col(0));'''),
               py('''
fig, ax = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
for a, k in zip(ax, ["few", "all"]):
    mu, sd, x, y = map(np.array, rs[k])
    a.scatter(x, y, s=14, color="grey"); a.plot(rs["grid"], mu); a.fill_between(rs["grid"], mu - 2 * sd, mu + 2 * sd, alpha=0.2)
    a.set_title(f"{len(x)} families"); a.set_xlabel("income (thousands)")
ax[0].set_ylabel("food spending (thousands)"); plt.tight_layout(); plt.show()''')],
     ["Raise the prior precision (first argument) to 100. Which way does the line move, and why?", "The noise precision is 1 / variance of the errors. Estimate it from the residuals instead of using 75."],
     [("alpha", "Prior precision: how strongly the weights are pulled to zero before seeing data."), ("beta", "Noise precision, 1 / variance of the measurement error.")])

# ================================ classification ================================
clf("logistic_regression", "Logistic regression", "LogisticRegression",
    "Adds up weighted features and squeezes the sum into a probability between 0 and 1. Despite its name it is a classifier, and usually the first one to try.",
    "you want calibrated probabilities and an explainable model.", "classes are separated by a curved boundary and you cannot add suitable features.",
    "breast_cancer", "diagnosis", {"c": 1.0}, ("c", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]),
    [("c", "Inverse penalty strength: smaller is simpler."), ("class_weight_balanced", "Give rare classes more weight."), ("max_iter", "Solver iterations.")],
    ["In this task a missed cancer is worse than a false alarm. Use `predict_proba` and lower the threshold from 0.5 to 0.2.", "Try the `anes96` data (target `vote`). Which answers predict the vote best?"], scale=True)
clf("sgd_classifier", "SGD classifier", "SGDClassifier",
    "A linear classifier trained one row at a time with stochastic gradient descent. The loss decides its character: `hinge` gives a linear SVM, `log_loss` gives logistic regression.",
    "there are very many rows or features.", "the data is small: exact solvers are more accurate and need no tuning.",
    "digits", "digit", {"random_state": 0}, ("alpha", [0.00001, 0.0001, 0.001, 0.01, 0.1]),
    [("loss", "`hinge`, `log_loss`, `modified_huber`…"), ("alpha", "Penalty strength."), ("eta0", "Starting step size."), ("max_iter", "Passes over the data.")],
    ["Change `loss` to `log_loss`. Does the accuracy change?", "Which digits are confused most often? Does that match how people write them?"], scale=True)
clf("linear_svc", "Linear support vector classifier", "LinearSVC",
    "Finds the straight boundary with the widest possible margin between the classes. Only the rows near the boundary matter.",
    "there are many features, as with text or measurements, and a straight boundary is plausible.", "you need probabilities: it returns only a side and a distance.",
    "breast_cancer", "diagnosis", {"c": 0.1}, ("c", [0.001, 0.01, 0.1, 1.0, 10.0]),
    [("c", "Price of a margin violation. Smaller gives a wider, more forgiving margin."), ("loss", "`squared_hinge` or `hinge`."), ("max_iter", "Solver iterations.")],
    ["Compare its mistakes with those of logistic regression. Are they the same patients?", "Use the kernel version (`SVC`) with `kernel = rbf`. Is a curved boundary better?"], scale=True)
clf("decision_tree_classifier", "Decision tree classifier", "DecisionTreeClassifier",
    "Asks a chain of yes/no questions and answers with the majority class of the training rows that reached the same leaf.",
    "a person must be able to read and check the rules.", "small changes in the data must not change the model: trees are unstable.",
    "iris", "species", {"max_depth": 3}, ("max_depth", [1, 2, 3, 5, 10]),
    [("max_depth", "Longest chain of questions."), ("min_samples_leaf", "Smallest allowed leaf."), ("criterion", "`gini` or `entropy`."), ("ccp_alpha", "Prune branches that add little.")],
    ["Follow the printed rules by hand for one flower.", "Set `max_depth` to 1. Which species can a single question separate?"],
    extra=[md("## Read the rules\n\nThis is what makes trees special: the whole model fits on the screen."),
           rs(USES + '''use dsml::learn::tree::DecisionTreeClassifier;

let df = read_csv("../data/iris.csv", &CsvOptions::default())?;
let (features, y, classes) = df.split_target("species")?;
let mut tree = DecisionTreeClassifier::new().with_max_depth(3);
tree.fit(&features.to_matrix(None)?, &y)?;
println!("classes in order: {:?}", classes.unwrap());
println!("{}", tree.export_text(Some(features.names())));''')])
clf("random_forest_classifier", "Random forest classifier", "RandomForestClassifier",
    "Lets hundreds of trees vote. Each tree sees a random sample of rows and tries a random subset of features at every split, so their mistakes differ and cancel out.",
    "you want a strong model for tabular data with almost no tuning.", "you need a tiny or instantly explainable model.",
    "wine", "cultivar", {"n_estimators": 200, "random_state": 0}, ("n_estimators", [1, 5, 20, 100, 300]),
    [("n_estimators", "Number of trees."), ("max_features", "Features tried at each split (`sqrt` by default)."), ("min_samples_leaf", "Smallest leaf."), ("random_state", "Seed.")],
    ["Remove the two most important features. How far does accuracy fall?", "Try `breast_cancer` (target `diagnosis`)."])
clf("extra_trees_classifier", "Extra trees classifier", "ExtraTreesClassifier",
    "A random forest whose split points are drawn at random instead of optimised. Trees are cheaper and differ more, which often smooths the vote.",
    "a random forest over-fits a little, or training must be fast.", "most features are noise.",
    "digits", "digit", {"n_estimators": 200, "random_state": 0}, ("n_estimators", [5, 20, 100, 300]),
    [("n_estimators", "Number of trees."), ("max_features", "Features tried at each split."), ("min_samples_leaf", "Smallest leaf.")],
    ["Compare with `RandomForestClassifier` on the same digits.", "The least useful pixels never appear in the chart. Where on the 8×8 grid are they?"])
clf("adaboost_classifier", "AdaBoost classifier", "AdaBoostClassifier",
    "Trains tiny trees (often a single question each) in sequence. Rows that were misclassified get more weight, so each new tree focuses on the hard cases. The final answer is a weighted vote.",
    "you want a simple booster with few settings.", "labels are noisy: it keeps chasing the wrong ones.",
    "breast_cancer", "diagnosis", {"n_estimators": 100, "random_state": 0}, ("n_estimators", [1, 5, 20, 50, 100, 200]),
    [("n_estimators", "Number of rounds."), ("learning_rate", "How much each round counts."), ("max_depth", "Size of each small tree; 1 is a single question.")],
    ["With one round the model is a single question. How accurate is that?", "Flip 10% of the training labels and compare with a random forest."])
clf("gradient_boosting_classifier", "Gradient boosting classifier", "GradientBoostingClassifier",
    "Builds small trees in sequence, each one correcting the probabilities predicted by the trees before it.",
    "you want top accuracy on small or medium tables.", "there are hundreds of thousands of rows (use the histogram version).",
    "wine", "cultivar", {"n_estimators": 60, "learning_rate": 0.1, "max_depth": 2, "random_state": 0}, ("learning_rate", [0.01, 0.03, 0.1, 0.3, 1.0]),
    [("learning_rate", "Size of each correction."), ("n_estimators", "Number of rounds; one tree per class and round."), ("max_depth", "Size of each tree."), ("subsample", "Random part of the rows per tree.")],
    ["Pair a small `learning_rate` with more trees. Does it beat the default?", "Try `anes96` with target `vote`."])
clf("hist_gradient_boosting_classifier", "Histogram gradient boosting classifier", "HistGradientBoostingClassifier",
    "Gradient boosting on binned features: every column is first reduced to at most 255 levels, which makes training fast enough for millions of rows. The same idea powers LightGBM and XGBoost's `hist` mode. Missing values are handled directly.",
    "the table is large, or has gaps.", "you have only a few hundred rows.",
    "digits", "digit", {"max_iter": 60, "learning_rate": 0.1}, ("learning_rate", [0.03, 0.1, 0.3]),
    [("max_iter", "Number of rounds."), ("learning_rate", "Size of each correction."), ("max_leaf_nodes", "Size of each tree."), ("early_stopping", "Stop when a held-out part stops improving.")],
    ["Turn on `early_stopping` and raise `max_iter` to 500.", "Blank out 20% of the pixels with NaN. How much accuracy is lost?"])
clf("knn_classifier", "k-nearest-neighbours classifier", "KNeighborsClassifier",
    "Finds the *k* most similar training rows and lets them vote. There is nothing to train.",
    "classes form irregular clusters and there are few features.", "you have many features, or predictions must be instant on large data.",
    "digits", "digit", {"n_neighbors": 5}, ("n_neighbors", [1, 3, 5, 10, 30, 100]),
    [("n_neighbors", "How many neighbours vote."), ("weights", "`uniform`, or `distance` to trust closer rows more."), ("metric", "`euclidean`, `manhattan`, `cosine`…")],
    ["Try `metric` = `manhattan`.", "Use `iris` without scaling, then with it. Does scaling matter when all columns share a unit?"])
clf("nearest_centroid", "Nearest centroid", "NearestCentroid",
    "Computes the average row of each class and assigns new rows to the closest average. The whole model is one row per class.",
    "you need an extremely small, fast baseline.", "a class consists of several separate groups.",
    "digits", "digit", {}, None, [("shrink_threshold", "Pull class averages towards the overall average, which ignores noisy features.")],
    ["Compare the accuracy with k-nearest neighbours. What does the average hide?", "Plot the average image of each digit with pandas: `df.groupby('digit').mean()`."])
clf("gaussian_nb", "Gaussian naive Bayes", "GaussianNB",
    "Describes each feature in each class with a bell curve, assumes the features are independent, and combines them with Bayes' rule.",
    "you have few rows and numeric features.", "features are strongly related: probabilities become over-confident, though the predicted class is often still right.",
    "wine", "cultivar", {}, None, [("var_smoothing", "Adds a little width to every bell curve for stability.")],
    ["Print `predict_proba` for a few wines. Do the probabilities look too certain?", "Try `breast_cancer`, whose features are heavily correlated."])
TEXTNB = '''
use dsml::prelude::*;
use dsml::learn::{naive_bayes::DiscreteNB, text::CountVectorizer};

let raw = std::fs::read_to_string("../data/sms_spam.tsv")?;
let (labels, docs): (Vec<f64>, Vec<String>) = raw.lines().filter_map(|l| l.split_once('\\t'))
    .map(|(l, t)| ((l == "spam") as u8 as f64, t.to_string())).unzip();
let cut = 4000; // the messages are in random order: train on the first 4,000
let mut words = CountVectorizer::new();
words.max_features = Some(1500);
words.binary = @BINARY@;
let x_train = words.fit_transform(&docs[..cut].to_vec())?;
let x_test = words.transform(&docs[cut..].to_vec())?;

let mut model = DiscreteNB::new("@KIND@");
model.alpha = 1.0;
model.fit(&x_train, &labels[..cut])?;
let pred = model.predict(&x_test)?;
use dsml::evaluation::classification::{accuracy_score, confusion_matrix, classification_report};
let truth = &labels[cut..];
println!("accuracy {:.3} (always answering \\"ham\\": {:.3})", accuracy_score(truth, &pred)?, truth.iter().filter(|&&v| v == 0.0).count() as f64 / truth.len() as f64);
println!("{}", classification_report(truth, &pred)?);

let new = ["Congratulations! You have won a free prize, call now to claim".to_string(), "Are we still meeting for lunch tomorrow?".to_string()];
let p = model.predict_proba(&words.transform(&new.to_vec())?)?;
for (i, t) in new.iter().enumerate() { println!("P(spam) = {:.3}  {t}", p.get(i, 1)); }
nb::emit("classes", &["ham", "spam"]);
nb::emit("confusion", &confusion_matrix(truth, &pred)?.1.to_rows());
nb::emit("importance", &Vec::<f64>::new());
'''


def textnb(slug, title, kind, what, good, bad, binary, tries):
    book(C, slug, title, 'dsml::learn::naive_bayes::DiscreteNB::new("%s")' % kind, what, good, bad, "sms",
         [md("## Build a spam filter\n\nEach message becomes a row of word counts, one column per word. The first 4,000 messages train the filter; the remaining 1,574 test it. In the report, class 1 is spam."),
          rs(fill(TEXTNB, KIND=kind, BINARY=binary)), py(CLF_PLOT)], tries,
         [("alpha", "Smoothing: pretend every word was seen `alpha` extra times, so an unseen word never forces a probability of zero."), ("fit_prior", "Use how common each class is.")])


textnb("multinomial_nb", "Multinomial naive Bayes", "multinomial",
       "Learns how often each word appears in each class, then multiplies the evidence of all words in a new message. It is the classic spam filter.",
       "features are counts, above all word counts.", "features are negative or continuous measurements.", "false",
       ["Set `alpha` to 0.01 and to 10. Which mistakes change?", "Write your own message and see how the filter scores it."])
textnb("complement_nb", "Complement naive Bayes", "complement",
       "A variant of multinomial naive Bayes that learns each class from *all the other classes*. That makes it steadier when one class is much rarer, as spam is here.",
       "classes are imbalanced and features are counts.", "classes are balanced: the plain version is just as good.", "false",
       ["Compare precision and recall for spam with the multinomial notebook. Which would you prefer in your inbox?", "Train on only 300 messages. Which variant copes better?"])
textnb("bernoulli_nb", "Bernoulli naive Bayes", "bernoulli",
       "Looks only at whether a word is present or absent. Unlike the multinomial version, an *absent* word also counts as evidence.",
       "features are yes/no flags, or documents are short.", "how often a word occurs matters, as in long documents.", "true",
       ["Set `binary` to false. Does anything change, and why? (Hint: the model binarises too.)", "Compare with the multinomial version on the longest messages."])
clf("categorical_nb", "Categorical naive Bayes", "CategoricalNB",
    "Naive Bayes for columns that hold categories coded as 0, 1, 2… It counts how often each category appears in each class.",
    "survey answers, grades and other coded categories.", "columns are continuous: bin them first.",
    "anes96", "vote", {"alpha": 1.0}, ("alpha", [0.01, 0.1, 1.0, 10.0, 100.0]),
    [("alpha", "Smoothing for categories never seen in a class."), ("fit_prior", "Use how common each class is.")],
    ["Drop `PID` (party identification) from the columns. How well can the rest predict the vote?", "Is accuracy on a 1996 survey a promise about elections today? Think about what has changed."],
    columns=["TVnews", "selfLR", "ClinLR", "DoleLR", "PID", "educ", "income"])
clf("linear_discriminant_analysis", "Linear discriminant analysis", "LinearDiscriminantAnalysis",
    "Describes every class with a bell-shaped cloud of the *same* shape and draws the straight boundaries between them. It can also project the data onto the directions that separate classes best.",
    "you have several classes and roughly bell-shaped features.", "class clouds have very different shapes (use QDA).",
    "wine", "cultivar", {}, None, [("shrinkage", "Blend the measured cloud shape with a simple one. Helps when rows are few."), ("n_components", "Dimensions kept when used as a transformer.")],
    ["Raise `shrinkage` to 0.5. Does it help with only 178 wines?", "Colour the plot by the predicted class and find the misplaced wines."],
    extra=[md("## Use it to draw a map\n\nLDA can squeeze the 13 measurements into two axes chosen to keep the cultivars apart."),
           rs(USES + '''use dsml::learn::discriminant::LinearDiscriminantAnalysis;

let df = read_csv("../data/wine.csv", &CsvOptions::default())?;
let (features, y, _) = df.split_target("cultivar")?;
let mut lda = LinearDiscriminantAnalysis::default();
lda.n_components = Some(2);
let z = lda.fit_transform(&features.to_matrix(None)?, Some(&y))?;
println!("projected to {:?}", z.shape());
nb::emit("z", &z.to_rows()); nb::emit("label", &y);'''),
           py('''
z = np.array(rs["z"]); plt.scatter(z[:, 0], z[:, 1], c=rs["label"], cmap="viridis", s=22)
plt.xlabel("LDA axis 1"); plt.ylabel("LDA axis 2"); plt.title("Wines, coloured by cultivar"); plt.tight_layout(); plt.show()''')])
clf("quadratic_discriminant_analysis", "Quadratic discriminant analysis", "QuadraticDiscriminantAnalysis",
    "Like linear discriminant analysis, but every class has its own cloud shape, so the boundaries can curve.",
    "classes differ in spread as well as position, and you have enough rows for each.", "there are few rows per class: the many extra numbers it estimates become unreliable.",
    "wine", "cultivar", {"reg_param": 0.1}, ("reg_param", [0.0, 0.01, 0.1, 0.5, 1.0]),
    [("reg_param", "Shrink every cloud towards a sphere: 0 is full flexibility, 1 is none.")],
    ["Compare with LDA. Are curved boundaries worth it here?", "Use only 40 training rows. Which value of `reg_param` works now?"], scale=True)
clf("svc", "Support vector classifier (SVC)", "SVC",
    "Finds the boundary with the widest margin. With an RBF kernel it measures similarity to selected training rows, the *support vectors*, so the boundary can take any smooth shape.",
    "you have small or medium data with a complex boundary.", "there are more than some tens of thousands of rows.",
    "digits", "digit", {"c": 5.0}, ("c", [0.01, 0.1, 1.0, 5.0, 50.0]),
    [("c", "Price of a mistake on the training rows."), ("kernel", "`rbf`, `linear`, `poly`, `sigmoid`."), ("gamma", "Reach of each support vector: `scale`, `auto` or a number as text."), ("probability", "Also estimate probabilities (slower).")],
    ["Set `gamma` to `1.0`. Accuracy collapses: why?", "Compare `linear` and `rbf` kernels."])
clf("mlp_classifier", "Neural network classifier (MLP)", "MLPClassifier",
    "A multi-layer perceptron: layers of weighted sums, each followed by a bend (ReLU), ending in one probability per class. Trained with gradient descent.",
    "you have many rows, or raw inputs such as pixels.", "the table is small or you need to explain each decision.",
    "digits", "digit", {"hidden_layer_sizes": "64", "max_iter": 40}, ("hidden_layer_sizes", ["4", "16", "64", "64,64"]),
    [("hidden_layer_sizes", "Units per layer, for example `64,32`."), ("alpha", "Weight decay."), ("learning_rate_init", "Step size."), ("dropout", "Randomly switch units off while training."), ("early_stopping", "Stop when a held-out part stops improving.")],
    ["Train for 5 epochs, then 200. When does the test accuracy stop improving?", "See `15_vision/cnn_classifier` for a network that knows pixels have neighbours."], scale=True)

SEMI = USES + '''
let df = read_csv("../data/digits.csv", &CsvOptions::default())?;
let (features, y, _) = df.split_target("digit")?;
let x = features.to_matrix(None)?;

let mut rows = vec![];
for known in [20usize, 50, 100, 300] {
    // keep only the first `known` labels; -1 means "unknown"
    let partial: Vec<f64> = y.iter().enumerate().map(|(i, &v)| if i < known { v } else { -1.0 }).collect();
    let mut model = dsml::make_estimator("@NAME@", &params!{"kernel" => "knn", "n_neighbors" => 7})?;
    model.fit(&x, &partial)?;
    let hidden: Vec<usize> = (known..y.len()).collect();
    let truth: Vec<f64> = hidden.iter().map(|&i| y[i]).collect();
    let acc = |p: Vec<f64>| p.iter().zip(&truth).filter(|(a, b)| a == b).count() as f64 / truth.len() as f64;
    let semi = acc(model.predict(&x.select_rows(&hidden))?);
    // the same few labels, without the help of the unlabelled digits
    let mut knn = dsml::make_estimator("KNeighborsClassifier", &params!{"n_neighbors" => 1})?;
    knn.fit(&x.select_rows(&(0..known).collect::<Vec<_>>()), &y[..known])?;
    let alone = acc(knn.predict(&x.select_rows(&hidden))?);
    println!("{known:>3} labels of {}: @NAME@ {semi:.3}, nearest neighbour on the labels alone {alone:.3}", y.len());
    rows.push((known, semi, alone));
}
nb::emit("rows", &rows);'''
for slug, title, name, what, good, tries, st in [
    ("label_propagation", "Label propagation", "LabelPropagation", "Starts from a few labelled rows and lets the labels flow to similar unlabelled rows, step by step, until everything is labelled. Known labels never change.",
     "labels are expensive, unlabelled data is plentiful, and similar rows share a class.", ["Change `n_neighbors` to 3 and 30.", "Make 10% of the known labels wrong. Compare with label spreading."], [("kernel", "`knn` or `rbf`: how similarity is measured."), ("n_neighbors", "Neighbours for `knn`."), ("gamma", "Reach for `rbf`.")]),
    ("label_spreading", "Label spreading", "LabelSpreading", "Like label propagation, but softer: at every step each row keeps part of its original label and takes the rest from its neighbours. Even given labels can be revised, which protects against wrong ones.",
     "labels are few *and* some may be wrong.", ["Make 10% of the known labels wrong and compare with label propagation.", "Try `alpha` 0.01 and 0.9."], [("alpha", "How much each row listens to its neighbours (0 to 1)."), ("kernel", "`knn` or `rbf`."), ("n_neighbors", "Neighbours for `knn`.")]),
]:
    book(C, slug, title, 'dsml::make_estimator("%s", …)' % name, what, good, "classes overlap heavily: labels leak across the boundary.", "digits",
         [md("## Learn from a handful of labels\n\nImagine that labelling a digit costs money. We reveal only a few labels, let the method spread them over all 1,797 images, and score the hidden ones."),
          rs(fill(SEMI, NAME=name)),
          py('''
k, semi, alone = zip(*rs["rows"])
plt.plot(k, semi, "o-", label="%s"); plt.plot(k, alone, "s--", label="labelled digits only"); plt.xscale("log")
plt.xlabel("number of labelled digits"); plt.ylabel("accuracy on the rest"); plt.legend(); plt.tight_layout(); plt.show()''' % name)], tries, st)
