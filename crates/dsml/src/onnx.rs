//! Export fitted DSML estimators to ONNX.
//!
//! The exporter reads a model's saved state (the same tree DSMF artifacts store), so it works on
//! any `&dyn Estimator`, including models loaded from disk. Supported models:
//!
//! | DSML model | ONNX graph |
//! |---|---|
//! | `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` | `Gemm` |
//! | `LogisticRegression` | `Gemm` → `Softmax` |
//! | `DecisionTree*`, `RandomForest*`, `ExtraTrees*` | `ai.onnx.ml.TreeEnsembleRegressor` (averaged leaf values / class probabilities) |
//! | `GradientBoostingRegressor` / `GradientBoostingClassifier` | `TreeEnsembleRegressor` (+ `Sigmoid` / `Softmax` for classifiers) |
//! | `MLPRegressor` / `MLPClassifier` | standardisation → `MatMul`/`Add` + activations (relu, tanh, sigmoid, leaky_relu, gelu-tanh, silu, identity) |
//!
//! The graph input is `X: float32[N, n_features]`. Regressors output `variable: float32[N]`.
//! Classifiers output `label: float32[N]` (the original class values) and
//! `probabilities: float32[N, n_classes]`. Computation is in float32, so predictions match DSML's
//! float64 results to about 1e-5 relative error. A tree split can flip only when an input lies
//! within float32 rounding of a threshold.
//!
//! Tree splits send NaN to the left (`<=`) branch, as DSML does
//! (`nodes_missing_value_tracks_true = 1`).

use dsml_core::state::{get_field, State};
use dsml_core::{DsmlError, Estimator, Matrix, Result, Transformer};
use dsml_deep::layers::Mlp;
use dsml_deep::params::ParamStore;
use dsml_learn::tree::Tree;
use dsml_serialization::onnx::{model_bytes, Attr, Dim, Elem, Graph};

const ML: &str = "ai.onnx.ml";

/// Model names [`export_onnx`] accepts.
pub const SUPPORTED: &[&str] = &[
    "LinearRegression",
    "Ridge",
    "Lasso",
    "ElasticNet",
    "LogisticRegression",
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "ExtraTreesClassifier",
    "ExtraTreesRegressor",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "MLPClassifier",
    "MLPRegressor",
    "BayesianRidge",
    "HuberRegressor",
    "QuantileRegressor",
    "TheilSenRegressor",
    "PoissonRegressor",
    "GammaRegressor",
    "TweedieRegressor",
    "SGDRegressor",
    "SGDClassifier",
    "LinearSVC",
    "GaussianNB",
    "LinearDiscriminantAnalysis",
    "Pipeline",
];

/// Transformer names [`export_transformer_onnx`] accepts (and that may precede the final model
/// of an exported `Pipeline`).
pub const SUPPORTED_TRANSFORMERS: &[&str] = &[
    "StandardScaler",
    "MinMaxScaler",
    "MaxAbsScaler",
    "RobustScaler",
    "PCA",
];

fn f32s(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

/// Class label output: ArgMax over probabilities, then gather the original class values.
fn add_label(g: &mut Graph, probs: &str, classes: &[f64]) {
    g.rename_output(probs, "probabilities");
    let cls = g.constant_f32("classes", &[classes.len() as i64], f32s(classes));
    let idx = g.op(
        "ArgMax",
        &["probabilities"],
        vec![("axis", Attr::Int(1)), ("keepdims", Attr::Int(0))],
    );
    let label = g.op("Gather", &[&cls, &idx], vec![("axis", Attr::Int(0))]);
    g.rename_output(&label, "label");
    g.outputs
        .push(("label".into(), Elem::Float, vec![Dim::Sym("N".into())]));
    g.outputs.push((
        "probabilities".into(),
        Elem::Float,
        vec![Dim::Sym("N".into()), Dim::Fixed(classes.len() as i64)],
    ));
}

/// Classifiers without probabilities (hinge-loss SGD / LinearSVC): `label` plus raw `scores`.
fn add_label_from_scores(g: &mut Graph, z: &str, classes: &[f64]) {
    g.rename_output(z, "scores");
    let cls = g.constant_f32("classes", &[classes.len() as i64], f32s(classes));
    let idx = if classes.len() == 2 {
        // one decision column: class 1 when the score is positive
        let zero = g.constant_f32("zero", &[], vec![0.0]);
        let pos = g.op("Greater", &["scores", &zero], vec![]);
        let i = g.op("Cast", &[&pos], vec![("to", Attr::Int(7))]);
        let shape = g.constant_i64("shape", &[1], vec![-1]);
        g.op("Reshape", &[&i, &shape], vec![])
    } else {
        g.op(
            "ArgMax",
            &["scores"],
            vec![("axis", Attr::Int(1)), ("keepdims", Attr::Int(0))],
        )
    };
    let label = g.op("Gather", &[&cls, &idx], vec![("axis", Attr::Int(0))]);
    g.rename_output(&label, "label");
    g.outputs
        .push(("label".into(), Elem::Float, vec![Dim::Sym("N".into())]));
    g.outputs.push((
        "scores".into(),
        Elem::Float,
        vec![Dim::Sym("N".into()), Dim::Sym("K".into())],
    ));
}

/// Number of input features of a fitted transformer.
fn transformer_inputs(t: &dyn Transformer) -> Result<usize> {
    let s = t.save_state()?;
    let key = match t.name() {
        "StandardScaler" => "scale_",
        "MinMaxScaler" => "data_min_",
        "MaxAbsScaler" => "max_abs_",
        "RobustScaler" => "center_",
        "PCA" => "mean_",
        other => {
            return Err(DsmlError::unsupported(format!(
                "ONNX export is not available for transformer {other} (supported: {})",
                SUPPORTED_TRANSFORMERS.join(", ")
            )))
        }
    };
    let v: Vec<f64> = get_field(&s, key)?;
    if v.is_empty() {
        return Err(DsmlError::not_fitted(t.name()));
    }
    Ok(v.len())
}

/// Append the nodes of a fitted transformer; returns the output name and its width.
fn transformer_nodes(g: &mut Graph, t: &dyn Transformer, x: &str) -> Result<(String, usize)> {
    let d = transformer_inputs(t)?;
    let s = t.save_state()?;
    let dims = [d as i64];
    let out = match t.name() {
        "StandardScaler" => {
            let mut h = x.to_string();
            if get_field::<bool>(&s, "with_mean")? {
                let m: Vec<f64> = get_field(&s, "mean_")?;
                let mc = g.constant_f32("mean", &dims, f32s(&m));
                h = g.op("Sub", &[&h, &mc], vec![]);
            }
            if get_field::<bool>(&s, "with_std")? {
                let sc: Vec<f64> = get_field(&s, "scale_")?;
                let c = g.constant_f32("scale", &dims, f32s(&sc));
                h = g.op("Div", &[&h, &c], vec![]);
            }
            if h == x {
                h = g.op("Identity", &[x], vec![]);
            }
            (h, d)
        }
        "MinMaxScaler" => {
            let lo: Vec<f64> = get_field(&s, "data_min_")?;
            let hi: Vec<f64> = get_field(&s, "data_max_")?;
            let a: f64 = get_field(&s, "feature_min")?;
            let b: f64 = get_field(&s, "feature_max")?;
            let sc: Vec<f64> = lo
                .iter()
                .zip(&hi)
                .map(|(l, h)| if h - l > 0.0 { (b - a) / (h - l) } else { 0.0 })
                .collect();
            let off: Vec<f64> = lo.iter().zip(&sc).map(|(l, k)| a - l * k).collect();
            let kc = g.constant_f32("scale", &dims, f32s(&sc));
            let oc = g.constant_f32("offset", &dims, f32s(&off));
            let m = g.op("Mul", &[x, &kc], vec![]);
            let mut h = g.op("Add", &[&m, &oc], vec![]);
            if get_field::<bool>(&s, "clip")? {
                let ac = g.constant_f32("min", &[], vec![a as f32]);
                let bc = g.constant_f32("max", &[], vec![b as f32]);
                h = g.op("Clip", &[&h, &ac, &bc], vec![]);
            }
            (h, d)
        }
        "MaxAbsScaler" => {
            let m: Vec<f64> = get_field(&s, "max_abs_")?;
            let c = g.constant_f32("max_abs", &dims, f32s(&m));
            (g.op("Div", &[x, &c], vec![]), d)
        }
        "RobustScaler" => {
            let c: Vec<f64> = get_field(&s, "center_")?;
            let sc: Vec<f64> = get_field(&s, "scale_")?;
            let cc = g.constant_f32("center", &dims, f32s(&c));
            let scc = g.constant_f32("scale", &dims, f32s(&sc));
            let h = g.op("Sub", &[x, &cc], vec![]);
            (g.op("Div", &[&h, &scc], vec![]), d)
        }
        "PCA" => {
            let m: Vec<f64> = get_field(&s, "mean_")?;
            let comp: Matrix = get_field(&s, "components_")?;
            let k = comp.nrows();
            let ct = comp.transpose();
            let mc = g.constant_f32("mean", &dims, f32s(&m));
            let w = g.constant_f32("components_t", &[d as i64, k as i64], f32s(ct.as_slice()));
            let h = g.op("Sub", &[x, &mc], vec![]);
            let mut z = g.op("MatMul", &[&h, &w], vec![]);
            if get_field::<bool>(&s, "whiten")? {
                let ev: Vec<f64> = get_field(&s, "explained_variance_")?;
                let sd: Vec<f64> = ev.iter().map(|e| e.sqrt().max(1e-12)).collect();
                let c = g.constant_f32("sqrt_explained_variance", &[k as i64], f32s(&sd));
                z = g.op("Div", &[&z, &c], vec![]);
            }
            (z, k)
        }
        _ => unreachable!("checked by transformer_inputs"),
    };
    Ok(out)
}

/// Export a fitted transformer as an ONNX model: input `X: float32[N, d]`, output
/// `variable: float32[N, k]`.
pub fn export_transformer_onnx(t: &dyn Transformer) -> Result<Vec<u8>> {
    let d = transformer_inputs(t)?;
    let mut g = Graph::new(t.name());
    add_input(&mut g, d);
    let (out, k) = transformer_nodes(&mut g, t, "X")?;
    let out = if out == "X" {
        g.op("Identity", &["X"], vec![])
    } else {
        out
    };
    g.rename_output(&out, "variable");
    g.outputs.push((
        "variable".into(),
        Elem::Float,
        vec![Dim::Sym("N".into()), Dim::Fixed(k as i64)],
    ));
    Ok(model_bytes(
        &g,
        &[("", 17)],
        env!("CARGO_PKG_VERSION"),
        &format!("DSML {}", t.name()),
    ))
}

fn add_regression_output(g: &mut Graph, col: &str) {
    let shape = g.constant_i64("shape", &[1], vec![-1]);
    let out = g.op("Reshape", &[col, &shape], vec![]);
    g.rename_output(&out, "variable");
    g.outputs
        .push(("variable".into(), Elem::Float, vec![Dim::Sym("N".into())]));
}

/// Flatten trees into TreeEnsembleRegressor attributes; `leaf(tree_index, node) -> [(target, weight)]`.
fn tree_ensemble(
    g: &mut Graph,
    x: &str,
    trees: &[Tree],
    n_targets: usize,
    base: &[f64],
    aggregate: &str,
    leaf: impl Fn(usize, &[f64]) -> Vec<(usize, f64)>,
) -> String {
    let (mut tid, mut nid, mut feat, mut thr, mut modes, mut tru, mut fals, mut miss) = (
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
    );
    let (mut t_tid, mut t_nid, mut t_ids, mut t_w) = (vec![], vec![], vec![], vec![]);
    for (t, tree) in trees.iter().enumerate() {
        for (i, n) in tree.nodes.iter().enumerate() {
            tid.push(t as i64);
            nid.push(i as i64);
            if n.is_leaf() {
                feat.push(0);
                thr.push(0.0f32);
                modes.push("LEAF".to_string());
                tru.push(0);
                fals.push(0);
                miss.push(0);
                for (target, w) in leaf(t, &n.value) {
                    t_tid.push(t as i64);
                    t_nid.push(i as i64);
                    t_ids.push(target as i64);
                    t_w.push(w as f32);
                }
            } else {
                feat.push(n.feature as i64);
                thr.push(n.threshold as f32);
                modes.push("BRANCH_LEQ".to_string());
                tru.push(n.left as i64);
                fals.push(n.right as i64);
                miss.push(1);
            }
        }
    }
    g.op_in(
        "TreeEnsembleRegressor",
        ML,
        &[x],
        vec![
            ("n_targets", Attr::Int(n_targets as i64)),
            ("aggregate_function", Attr::Str(aggregate.into())),
            ("base_values", Attr::Floats(f32s(base))),
            ("post_transform", Attr::Str("NONE".into())),
            ("nodes_treeids", Attr::Ints(tid)),
            ("nodes_nodeids", Attr::Ints(nid)),
            ("nodes_featureids", Attr::Ints(feat)),
            ("nodes_values", Attr::Floats(thr)),
            ("nodes_modes", Attr::Strs(modes)),
            ("nodes_truenodeids", Attr::Ints(tru)),
            ("nodes_falsenodeids", Attr::Ints(fals)),
            ("nodes_missing_value_tracks_true", Attr::Ints(miss)),
            ("target_treeids", Attr::Ints(t_tid)),
            ("target_nodeids", Attr::Ints(t_nid)),
            ("target_ids", Attr::Ints(t_ids)),
            ("target_weights", Attr::Floats(t_w)),
        ],
    )
}

fn activation(g: &mut Graph, x: &str, name: &str) -> Result<String> {
    Ok(match name {
        "relu" => g.op("Relu", &[x], vec![]),
        "tanh" => g.op("Tanh", &[x], vec![]),
        "sigmoid" | "logistic" => g.op("Sigmoid", &[x], vec![]),
        "identity" | "linear" => x.to_string(),
        "leaky_relu" => g.op("LeakyRelu", &[x], vec![("alpha", Attr::Float(0.01))]),
        "silu" | "swish" => {
            let s = g.op("Sigmoid", &[x], vec![]);
            g.op("Mul", &[x, &s], vec![])
        }
        "gelu" => {
            // 0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))
            let c3 = g.constant_f32("c", &[], vec![0.044715]);
            let k = g.constant_f32("c", &[], vec![0.797_884_6]);
            let half = g.constant_f32("c", &[], vec![0.5]);
            let one = g.constant_f32("c", &[], vec![1.0]);
            let x2 = g.op("Mul", &[x, x], vec![]);
            let x3 = g.op("Mul", &[&x2, x], vec![]);
            let a = g.op("Mul", &[&x3, &c3], vec![]);
            let b = g.op("Add", &[x, &a], vec![]);
            let u = g.op("Mul", &[&b, &k], vec![]);
            let t = g.op("Tanh", &[&u], vec![]);
            let t1 = g.op("Add", &[&t, &one], vec![]);
            let hx = g.op("Mul", &[x, &half], vec![]);
            g.op("Mul", &[&hx, &t1], vec![])
        }
        other => {
            return Err(DsmlError::unsupported(format!(
                "ONNX export of activation `{other}`"
            )))
        }
    })
}

/// Feature count of a fitted estimator (MLPs report it through their input standardisation).
fn n_features(model: &dyn Estimator, s: &State) -> Result<usize> {
    let name = model.name();
    let d = match model.n_features_in() {
        Some(d) => d,
        None if name.starts_with("MLP") => get_field::<Vec<f32>>(s.field("net")?, "mean")?.len(),
        None => return Err(DsmlError::not_fitted(name)),
    };
    if d == 0 {
        return Err(DsmlError::not_fitted(name));
    }
    Ok(d)
}

/// Export a fitted estimator (or a `Pipeline` of exportable transformers ending in one) as an
/// ONNX model (opset 17 + `ai.onnx.ml` 3).
pub fn export_onnx(model: &dyn Estimator) -> Result<Vec<u8>> {
    let name = model.name();
    if !SUPPORTED.contains(&name) {
        return Err(DsmlError::unsupported(format!(
            "ONNX export is not available for {name} (supported: {})",
            SUPPORTED.join(", ")
        )));
    }
    crate::register_all();
    let s = model.save_state()?;
    let mut g = Graph::new(name);
    if name == "Pipeline" {
        let steps: Vec<(String, Box<dyn Transformer>)> = get_field(&s, "steps")?;
        let est: Box<dyn Estimator> = get_field(&s, "estimator")?;
        let est_state = est.save_state()?;
        let d_est = n_features(est.as_ref(), &est_state)?;
        let d_in = match steps.first() {
            Some((_, t)) => transformer_inputs(t.as_ref())?,
            None => d_est,
        };
        add_input(&mut g, d_in);
        let mut x = "X".to_string();
        for (_, t) in &steps {
            x = transformer_nodes(&mut g, t.as_ref(), &x)?.0;
        }
        estimator_nodes(&mut g, est.as_ref(), &est_state, &x, d_est)?;
    } else {
        let d = n_features(model, &s)?;
        add_input(&mut g, d);
        estimator_nodes(&mut g, model, &s, "X", d)?;
    }
    Ok(model_bytes(
        &g,
        &[("", 17), (ML, 3)],
        env!("CARGO_PKG_VERSION"),
        &format!("DSML {name}"),
    ))
}

fn add_input(g: &mut Graph, d: usize) {
    g.inputs.push((
        "X".into(),
        Elem::Float,
        vec![Dim::Sym("N".into()), Dim::Fixed(d as i64)],
    ));
}

/// Append the nodes computing `model`'s outputs from the float tensor `x` (`[N, d]`).
fn estimator_nodes(
    g: &mut Graph,
    model: &dyn Estimator,
    s: &State,
    x: &str,
    d: usize,
) -> Result<()> {
    let name = model.name();
    match name {
        "LinearRegression" | "Ridge" | "Lasso" | "ElasticNet" | "BayesianRidge"
        | "HuberRegressor" | "QuantileRegressor" | "TheilSenRegressor" => {
            let coef: Vec<f64> = get_field(s, "coef_")?;
            let b: f64 = get_field(s, "intercept_")?;
            let w = g.constant_f32("coef", &[d as i64, 1], f32s(&coef));
            let bb = g.constant_f32("intercept", &[1], vec![b as f32]);
            let y = g.op("Gemm", &[x, &w, &bb], vec![]);
            add_regression_output(g, &y);
        }
        "LogisticRegression" => {
            let coef: Matrix = get_field(s, "coef_")?;
            let b: Vec<f64> = get_field(s, "intercept_")?;
            let classes: Vec<f64> = get_field(s, "classes")?;
            let w = g.constant_f32(
                "coef",
                &[coef.nrows() as i64, d as i64],
                f32s(coef.as_slice()),
            );
            let bb = g.constant_f32("intercept", &[b.len() as i64], f32s(&b));
            let z = g.op("Gemm", &[x, &w, &bb], vec![("transB", Attr::Int(1))]);
            let p = g.op("Softmax", &[&z], vec![("axis", Attr::Int(1))]);
            add_label(g, &p, &classes);
        }
        "DecisionTreeClassifier"
        | "DecisionTreeRegressor"
        | "RandomForestClassifier"
        | "RandomForestRegressor"
        | "ExtraTreesClassifier"
        | "ExtraTreesRegressor" => {
            let trees: Vec<Tree> = if name.starts_with("DecisionTree") {
                vec![get_field(s, "tree_")?]
            } else {
                get_field(s, "trees")?
            };
            if trees.is_empty() || trees.iter().any(|t| t.nodes.is_empty()) {
                return Err(DsmlError::not_fitted(name));
            }
            let nt = trees.len() as f64;
            if model.is_classifier() {
                let classes: Vec<f64> = get_field(s, "classes")?;
                let k = classes.len();
                let p = tree_ensemble(g, x, &trees, k, &vec![0.0; k], "SUM", |_, v| {
                    v.iter().enumerate().map(|(c, &p)| (c, p / nt)).collect()
                });
                add_label(g, &p, &classes);
            } else {
                let y = tree_ensemble(g, x, &trees, 1, &[0.0], "SUM", |_, v| vec![(0, v[0] / nt)]);
                add_regression_output(g, &y);
            }
        }
        "GradientBoostingClassifier" | "GradientBoostingRegressor" => {
            let stages: Vec<Vec<Tree>> = get_field(s, "stages")?;
            let init: Vec<f64> = get_field(s, "init_")?;
            let lr: f64 = get_field(s, "learning_rate")?;
            let k = init.len();
            let mut trees = vec![];
            let mut target = vec![];
            for st in &stages {
                for (c, t) in st.iter().enumerate() {
                    trees.push(t.clone());
                    target.push(c);
                }
            }
            let raw = tree_ensemble(g, x, &trees, k, &init, "SUM", |t, v| {
                vec![(target[t], lr * v[0])]
            });
            if model.is_classifier() {
                let classes: Vec<f64> = get_field(s, "classes")?;
                let p = if k == 1 {
                    let p1 = g.op("Sigmoid", &[&raw], vec![]);
                    let one = g.constant_f32("one", &[], vec![1.0]);
                    let p0 = g.op("Sub", &[&one, &p1], vec![]);
                    g.op("Concat", &[&p0, &p1], vec![("axis", Attr::Int(1))])
                } else {
                    g.op("Softmax", &[&raw], vec![("axis", Attr::Int(1))])
                };
                add_label(g, &p, &classes);
            } else {
                add_regression_output(g, &raw);
            }
        }
        "MLPClassifier" | "MLPRegressor" => {
            let net = s.field("net")?;
            let ps: ParamStore = get_field(net, "ps")?;
            let mlp: Option<Mlp> = get_field(net, "mlp")?;
            let mlp = mlp.ok_or_else(|| DsmlError::not_fitted(name))?;
            let mean: Vec<f32> = get_field(net, "mean")?;
            let std: Vec<f32> = get_field(net, "std")?;
            let m = g.constant_f32("mean", &[d as i64], mean);
            let sd = g.constant_f32("std", &[d as i64], std);
            let c = g.op("Sub", &[x, &m], vec![]);
            let mut h = g.op("Div", &[&c, &sd], vec![]);
            let n_layers = mlp.layers.len();
            for (i, l) in mlp.layers.iter().enumerate() {
                let wt = ps
                    .tensors
                    .get(l.w)
                    .ok_or_else(|| DsmlError::serialization("MLP weight missing"))?;
                let w = g.constant_f32(
                    "w",
                    &[l.in_features as i64, l.out_features as i64],
                    wt.data.clone(),
                );
                h = g.op("MatMul", &[&h, &w], vec![]);
                if let Some(bi) = l.b {
                    let bt = ps
                        .tensors
                        .get(bi)
                        .ok_or_else(|| DsmlError::serialization("MLP bias missing"))?;
                    let b = g.constant_f32("b", &[l.out_features as i64], bt.data.clone());
                    h = g.op("Add", &[&h, &b], vec![]);
                }
                if i + 1 < n_layers {
                    h = activation(g, &h, &mlp.activation)?;
                }
            }
            if name == "MLPClassifier" {
                let classes: Vec<f64> = get_field(s, "classes")?;
                let p = g.op("Softmax", &[&h], vec![("axis", Attr::Int(1))]);
                add_label(g, &p, &classes);
            } else {
                let ym: f32 = get_field(net, "y_mean")?;
                let ys: f32 = get_field(net, "y_std")?;
                let a = g.constant_f32("y_std", &[], vec![ys]);
                let b = g.constant_f32("y_mean", &[], vec![ym]);
                let scaled = g.op("Mul", &[&h, &a], vec![]);
                let y = g.op("Add", &[&scaled, &b], vec![]);
                add_regression_output(g, &y);
            }
        }
        "PoissonRegressor" | "GammaRegressor" | "TweedieRegressor" => {
            // log link: exp(clamp(Xw + b, -50, 50)), as DSML predicts
            let coef: Vec<f64> = get_field(s, "coef_")?;
            let b: f64 = get_field(s, "intercept_")?;
            let w = g.constant_f32("coef", &[d as i64, 1], f32s(&coef));
            let bb = g.constant_f32("intercept", &[1], vec![b as f32]);
            let eta = g.op("Gemm", &[x, &w, &bb], vec![]);
            let lo = g.constant_f32("lo", &[], vec![-50.0]);
            let hi = g.constant_f32("hi", &[], vec![50.0]);
            let c = g.op("Clip", &[&eta, &lo, &hi], vec![]);
            let y = g.op("Exp", &[&c], vec![]);
            add_regression_output(g, &y);
        }
        "SGDRegressor" | "SGDClassifier" | "LinearSVC" => {
            let coef: Matrix = get_field(s, "coef_")?;
            let b: Vec<f64> = get_field(s, "intercept_")?;
            let w = g.constant_f32(
                "coef",
                &[coef.nrows() as i64, d as i64],
                f32s(coef.as_slice()),
            );
            let bb = g.constant_f32("intercept", &[b.len() as i64], f32s(&b));
            let z = g.op("Gemm", &[x, &w, &bb], vec![("transB", Attr::Int(1))]);
            if name == "SGDRegressor" {
                add_regression_output(g, &z);
                return Ok(());
            }
            let classes: Vec<f64> = get_field(s, "classes")?;
            let loss: String = get_field(s, "loss")?;
            let probabilistic = matches!(loss.as_str(), "log_loss" | "log" | "modified_huber");
            let binary = classes.len() == 2;
            if probabilistic {
                let p1 = g.op("Sigmoid", &[&z], vec![]);
                let p = if binary {
                    let one = g.constant_f32("one", &[], vec![1.0]);
                    let p0 = g.op("Sub", &[&one, &p1], vec![]);
                    g.op("Concat", &[&p0, &p1], vec![("axis", Attr::Int(1))])
                } else {
                    let axes = g.constant_i64("axes", &[1], vec![1]);
                    let tot = g.op("ReduceSum", &[&p1, &axes], vec![("keepdims", Attr::Int(1))]);
                    g.op("Div", &[&p1, &tot], vec![])
                };
                add_label(g, &p, &classes);
            } else {
                add_label_from_scores(g, &z, &classes);
            }
        }
        "GaussianNB" => {
            // jll[n, c] = log prior_c - 1/2 sum_j log(2 pi var_cj) - sum_j (x_j - theta_cj)^2 / (2 var_cj)
            let theta: Matrix = get_field(s, "theta_")?;
            let var: Matrix = get_field(s, "var_")?;
            let counts: Vec<f64> = get_field(s, "class_count_")?;
            let eps: f64 = get_field(s, "epsilon")?;
            let classes: Vec<f64> = get_field(s, "classes")?;
            let k = classes.len();
            let total: f64 = counts.iter().sum();
            let mut konst = vec![0f64; k];
            let mut inv = vec![0f64; k * d];
            for c in 0..k {
                konst[c] = (counts[c] / total).max(1e-300).ln();
                for j in 0..d {
                    let v = var.get(c, j) + eps;
                    konst[c] -= 0.5 * (2.0 * std::f64::consts::PI * v).ln();
                    inv[c * d + j] = -0.5 / v;
                }
            }
            let ax1 = g.constant_i64("axis", &[1], vec![1]);
            let xu = g.op("Unsqueeze", &[x, &ax1], vec![]);
            let th = g.constant_f32("theta", &[k as i64, d as i64], f32s(theta.as_slice()));
            let diff = g.op("Sub", &[&xu, &th], vec![]);
            let sq = g.op("Mul", &[&diff, &diff], vec![]);
            let iv = g.constant_f32("neg_half_inv_var", &[k as i64, d as i64], f32s(&inv));
            let t = g.op("Mul", &[&sq, &iv], vec![]);
            let ax2 = g.constant_i64("axis", &[1], vec![2]);
            let r = g.op("ReduceSum", &[&t, &ax2], vec![("keepdims", Attr::Int(0))]);
            let kc = g.constant_f32("log_prior", &[k as i64], f32s(&konst));
            let jll = g.op("Add", &[&r, &kc], vec![]);
            let p = g.op("Softmax", &[&jll], vec![("axis", Attr::Int(1))]);
            add_label(g, &p, &classes);
        }
        "LinearDiscriminantAnalysis" => {
            let coef: Matrix = get_field(s, "coef")?;
            let b: Vec<f64> = get_field(s, "intercept")?;
            let classes: Vec<f64> = get_field(s, "classes")?;
            let w = g.constant_f32(
                "coef",
                &[coef.nrows() as i64, d as i64],
                f32s(coef.as_slice()),
            );
            let bb = g.constant_f32("intercept", &[b.len() as i64], f32s(&b));
            let z = g.op("Gemm", &[x, &w, &bb], vec![("transB", Attr::Int(1))]);
            let p = g.op("Softmax", &[&z], vec![("axis", Attr::Int(1))]);
            add_label(g, &p, &classes);
        }
        other => {
            return Err(DsmlError::unsupported(format!(
                "ONNX export is not available for {other} (supported: {})",
                SUPPORTED.join(", ")
            )))
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_serialization::onnx::{decode_fields, PbValue};

    fn fixture() -> (Matrix, Vec<f64>) {
        dsml_data::datasets::make_classification(80, 4, 3, 3, 1.5, 0)
    }

    #[test]
    fn exports_every_supported_model_kind() {
        let (x, y) = fixture();
        let yr: Vec<f64> = x
            .rows_iter()
            .map(|r| (r[0] * 0.5 - r[1] * 0.2).exp())
            .collect();
        for &name in SUPPORTED {
            let Ok(mut m) = crate::make_estimator(name, &Default::default()) else {
                // built directly elsewhere: the registry exposes Poisson/Gamma, and Pipeline
                // needs its steps (covered by tests/onnx_interop.rs)
                assert!(matches!(name, "TweedieRegressor" | "Pipeline"), "{name}");
                continue;
            };
            let _ = m.set_params(
                &[("n_estimators".to_string(), dsml_core::ParamValue::Int(5))]
                    .into_iter()
                    .collect(),
            );
            let target = if m.is_classifier() { &y } else { &yr };
            m.fit(&x, target).unwrap();
            let bytes = export_onnx(m.as_ref()).unwrap_or_else(|e| panic!("{name}: {e}"));
            let top = decode_fields(&bytes).unwrap();
            assert!(
                top.iter()
                    .any(|(f, v)| *f == 7 && matches!(v, PbValue::Bytes(b) if !b.is_empty())),
                "{name}"
            );
        }
        let svc = crate::make_estimator("SVC", &Default::default()).unwrap();
        assert!(export_onnx(svc.as_ref()).is_err());
    }
}
