//! Operator-level check of DSML's ONNX interpreter against onnxruntime.
//!
//! With `DSML_ONNX_OPS_DIR` set, this test builds one small model per case, runs it with DSML's
//! interpreter and writes `<case>.onnx`, the input (`<case>.x`, float32) and DSML's output
//! (`<case>.y`, float64) plus `manifest.txt`; `scripts/onnx_ops_check.py DIR` then runs every
//! model in onnxruntime and compares. Without the variable it still runs every case through the
//! interpreter (so they must at least execute), but writes nothing.

use dsml_serialization::onnx::{model_bytes, Attr, Dim, Elem, Graph};
use dsml_serialization::onnx_runtime::{OTensor, OnnxModel};

struct Case {
    name: String,
    graph: Graph,
    x_shape: Vec<usize>,
    x: Vec<f32>,
    ml: bool,
}

fn input(shape: &[usize], seed: u32) -> Vec<f32> {
    let n: usize = shape.iter().product();
    (0..n)
        .map(|i| {
            let t = (i as f32 * 0.731 + seed as f32 * 1.37).sin() * 2.0;
            // avoid exact ties at rounding boundaries
            t + 0.013
        })
        .collect()
}

fn ints(v: &[i64]) -> Attr {
    Attr::Ints(v.to_vec())
}

/// One node `op(X, consts...) -> Y`.
fn single(
    name: &str,
    op: &str,
    shape: &[usize],
    consts: &[(&[i64], Vec<f32>)],
    int_consts: &[(&[i64], Vec<i64>)],
    attrs: Vec<(&str, Attr)>,
    out: Elem,
) -> Case {
    let mut g = Graph::new(name);
    g.inputs.push(("X".into(), Elem::Float, vec![]));
    let mut ins = vec!["X".to_string()];
    for (d, v) in consts {
        ins.push(g.constant_f32("c", d, v.clone()));
    }
    for (d, v) in int_consts {
        ins.push(g.constant_i64("i", d, v.clone()));
    }
    let refs: Vec<&str> = ins.iter().map(|s| s.as_str()).collect();
    g.op_multi(op, "", &refs, &["Y"], attrs);
    g.outputs.push(("Y".into(), out, vec![]));
    Case {
        name: name.into(),
        graph: g,
        x_shape: shape.to_vec(),
        x: input(shape, name.len() as u32),
        ml: false,
    }
}

fn ml(name: &str, op: &str, shape: &[usize], attrs: Vec<(&str, Attr)>, two: bool) -> Case {
    let mut g = Graph::new(name);
    g.inputs.push(("X".into(), Elem::Float, vec![]));
    if two {
        g.op_multi(op, "ai.onnx.ml", &["X"], &["L", "Y"], attrs);
    } else {
        g.op_multi(op, "ai.onnx.ml", &["X"], &["Y"], attrs);
    }
    g.outputs.push(("Y".into(), Elem::Float, vec![]));
    Case {
        name: name.into(),
        graph: g,
        x_shape: shape.to_vec(),
        x: input(shape, name.len() as u32),
        ml: true,
    }
}

fn cases() -> Vec<Case> {
    let s = [2usize, 3, 4];
    let f = Elem::Float;
    let mut v = vec![];
    for op in [
        "Neg",
        "Abs",
        "Exp",
        "Sqrt",
        "Reciprocal",
        "Floor",
        "Ceil",
        "Round",
        "Sign",
        "Erf",
        "Sin",
        "Cos",
        "Relu",
        "Sigmoid",
        "Tanh",
        "Softplus",
        "Softsign",
        "Identity",
    ] {
        let mut c = single(&format!("u_{op}"), op, &s, &[], &[], vec![], f);
        if op == "Sqrt" {
            c.x.iter_mut().for_each(|x| *x = x.abs());
        }
        v.push(c);
    }
    let mut c = single("u_Log", "Log", &s, &[], &[], vec![], f);
    c.x.iter_mut().for_each(|x| *x = x.abs() + 0.1);
    v.push(c);
    v.push(single(
        "LeakyRelu",
        "LeakyRelu",
        &s,
        &[],
        &[],
        vec![("alpha", Attr::Float(0.2))],
        f,
    ));
    v.push(single(
        "Elu",
        "Elu",
        &s,
        &[],
        &[],
        vec![("alpha", Attr::Float(0.7))],
        f,
    ));
    v.push(single("Selu", "Selu", &s, &[], &[], vec![], f));
    v.push(single(
        "HardSigmoid",
        "HardSigmoid",
        &s,
        &[],
        &[],
        vec![("alpha", Attr::Float(0.3)), ("beta", Attr::Float(0.4))],
        f,
    ));
    let b4 = (&[4i64][..], vec![0.5f32, -1.0, 2.0, 0.25]);
    let b31 = (&[3i64, 1][..], vec![1.5f32, -0.5, 3.0]);
    for op in ["Add", "Sub", "Mul", "Div", "Min", "Max", "Sum", "Mean"] {
        v.push(single(
            &format!("b_{op}_last"),
            op,
            &s,
            std::slice::from_ref(&b4),
            &[],
            vec![],
            f,
        ));
        v.push(single(
            &format!("b_{op}_mid"),
            op,
            &s,
            std::slice::from_ref(&b31),
            &[],
            vec![],
            f,
        ));
    }
    let mut c = single("b_Pow", "Pow", &s, &[(&[1], vec![2.0])], &[], vec![], f);
    c.x.iter_mut().for_each(|x| *x = x.abs());
    v.push(c);
    v.push(single(
        "Clip",
        "Clip",
        &s,
        &[(&[], vec![-0.5]), (&[], vec![1.0])],
        &[],
        vec![],
        f,
    ));
    for ax in [-1i64, 0, 1] {
        v.push(single(
            &format!("Softmax_{ax}"),
            "Softmax",
            &s,
            &[],
            &[],
            vec![("axis", Attr::Int(ax))],
            f,
        ));
        v.push(single(
            &format!("LogSoftmax_{ax}"),
            "LogSoftmax",
            &s,
            &[],
            &[],
            vec![("axis", Attr::Int(ax))],
            f,
        ));
    }
    v.push(single(
        "Gemm_tB",
        "Gemm",
        &[3, 4],
        &[(&[2, 4], input(&[8], 3)), (&[2], vec![0.1, -0.2])],
        &[],
        vec![
            ("transB", Attr::Int(1)),
            ("alpha", Attr::Float(0.5)),
            ("beta", Attr::Float(2.0)),
        ],
        f,
    ));
    v.push(single(
        "Gemm_tA",
        "Gemm",
        &[4, 3],
        &[(&[4, 2], input(&[8], 4)), (&[1, 2], vec![0.1, -0.2])],
        &[],
        vec![("transA", Attr::Int(1))],
        f,
    ));
    v.push(single(
        "MatMul_batch",
        "MatMul",
        &s,
        &[(&[4, 5], input(&[20], 5))],
        &[],
        vec![],
        f,
    ));
    v.push(single(
        "MatMul_bcast",
        "MatMul",
        &[2, 1, 3, 4],
        &[(&[2, 4, 2], input(&[16], 6))],
        &[],
        vec![],
        f,
    ));
    v.push(single(
        "MatMul_vec",
        "MatMul",
        &s,
        &[(&[4], vec![1.0, -1.0, 0.5, 2.0])],
        &[],
        vec![],
        f,
    ));
    // NN
    let img = [2usize, 4, 6, 5];
    v.push(single(
        "Conv_basic",
        "Conv",
        &img,
        &[
            (&[3, 4, 3, 3], input(&[108], 7)),
            (&[3], vec![0.1, 0.2, -0.3]),
        ],
        &[],
        vec![("pads", ints(&[1, 1, 1, 1]))],
        f,
    ));
    v.push(single(
        "Conv_strided_dilated",
        "Conv",
        &img,
        &[(&[2, 4, 2, 2], input(&[32], 8))],
        &[],
        vec![
            ("strides", ints(&[2, 1])),
            ("dilations", ints(&[2, 2])),
            ("pads", ints(&[0, 1, 1, 0])),
        ],
        f,
    ));
    v.push(single(
        "Conv_groups",
        "Conv",
        &img,
        &[(&[4, 2, 3, 1], input(&[24], 9))],
        &[],
        vec![("group", Attr::Int(2))],
        f,
    ));
    v.push(single(
        "Conv_same_upper",
        "Conv",
        &img,
        &[(&[2, 4, 3, 3], input(&[72], 10))],
        &[],
        vec![
            ("auto_pad", Attr::Str("SAME_UPPER".into())),
            ("strides", ints(&[2, 2])),
        ],
        f,
    ));
    v.push(single(
        "Conv1d",
        "Conv",
        &[2, 3, 9],
        &[(&[2, 3, 3], input(&[18], 11))],
        &[],
        vec![("pads", ints(&[2, 0])), ("strides", ints(&[2]))],
        f,
    ));
    v.push(single(
        "MaxPool_ceil",
        "MaxPool",
        &img,
        &[],
        &[],
        vec![
            ("kernel_shape", ints(&[3, 2])),
            ("strides", ints(&[2, 2])),
            ("ceil_mode", Attr::Int(1)),
        ],
        f,
    ));
    v.push(single(
        "MaxPool_pad",
        "MaxPool",
        &img,
        &[],
        &[],
        vec![
            ("kernel_shape", ints(&[3, 3])),
            ("pads", ints(&[1, 1, 1, 1])),
        ],
        f,
    ));
    for inc in [0, 1] {
        v.push(single(
            &format!("AveragePool_pad{inc}"),
            "AveragePool",
            &img,
            &[],
            &[],
            vec![
                ("kernel_shape", ints(&[3, 3])),
                ("strides", ints(&[2, 2])),
                ("pads", ints(&[1, 1, 1, 1])),
                ("count_include_pad", Attr::Int(inc)),
            ],
            f,
        ));
    }
    v.push(single(
        "GlobalAveragePool",
        "GlobalAveragePool",
        &img,
        &[],
        &[],
        vec![],
        f,
    ));
    v.push(single(
        "GlobalMaxPool",
        "GlobalMaxPool",
        &img,
        &[],
        &[],
        vec![],
        f,
    ));
    let c4 = |s: u32| (&[4i64][..], input(&[4], s));
    v.push(single(
        "BatchNormalization",
        "BatchNormalization",
        &img,
        &[c4(1), c4(2), c4(3), (&[4], vec![0.5, 1.0, 2.0, 0.1])],
        &[],
        vec![("epsilon", Attr::Float(1e-3))],
        f,
    ));
    v.push(single(
        "InstanceNormalization",
        "InstanceNormalization",
        &img,
        &[c4(4), c4(5)],
        &[],
        vec![],
        f,
    ));
    v.push(single(
        "LayerNormalization",
        "LayerNormalization",
        &s,
        &[
            (&[3, 4], input(&[12], 12)),
            (&[4], vec![0.1, 0.0, -0.1, 0.2]),
        ],
        &[],
        vec![("axis", Attr::Int(-2))],
        f,
    ));
    // shapes
    v.push(single(
        "Reshape",
        "Reshape",
        &s,
        &[],
        &[(&[3], vec![0, -1, 2])],
        vec![],
        f,
    ));
    v.push(single(
        "Transpose",
        "Transpose",
        &s,
        &[],
        &[],
        vec![("perm", ints(&[2, 0, 1]))],
        f,
    ));
    v.push(single(
        "Transpose_default",
        "Transpose",
        &s,
        &[],
        &[],
        vec![],
        f,
    ));
    v.push(single(
        "Flatten",
        "Flatten",
        &img,
        &[],
        &[],
        vec![("axis", Attr::Int(2))],
        f,
    ));
    v.push(single(
        "Squeeze",
        "Squeeze",
        &[2, 1, 3, 1],
        &[],
        &[(&[1], vec![-1])],
        vec![],
        f,
    ));
    v.push(single(
        "Unsqueeze",
        "Unsqueeze",
        &s,
        &[],
        &[(&[2], vec![0, -1])],
        vec![],
        f,
    ));
    v.push(single(
        "Concat",
        "Concat",
        &s,
        &[(&[2, 2, 4], input(&[16], 13))],
        &[],
        vec![("axis", Attr::Int(1))],
        f,
    ));
    v.push(single(
        "Slice",
        "Slice",
        &s,
        &[],
        &[
            (&[2], vec![-1, 3]),
            (&[2], vec![-100, 0]),
            (&[2], vec![2, 1]),
            (&[2], vec![-2, -1]),
        ],
        vec![],
        f,
    ));
    v.push(single(
        "Slice_simple",
        "Slice",
        &s,
        &[],
        &[(&[1], vec![1]), (&[1], vec![i64::MAX])],
        vec![],
        f,
    ));
    v.push(single(
        "Gather",
        "Gather",
        &s,
        &[],
        &[(&[2, 2], vec![2, 0, -1, 1])],
        vec![("axis", Attr::Int(1))],
        f,
    ));
    v.push(single(
        "Tile",
        "Tile",
        &s,
        &[],
        &[(&[3], vec![2, 1, 3])],
        vec![],
        f,
    ));
    v.push(single(
        "Expand",
        "Expand",
        &[3, 1],
        &[],
        &[(&[3], vec![2, 1, 4])],
        vec![],
        f,
    ));
    {
        // Pad's inputs are (data, pads, constant_value)
        let mut g = Graph::new("Pad");
        g.inputs.push(("X".into(), Elem::Float, vec![]));
        let pads = g.constant_i64("p", &[6], vec![0, 1, 2, 1, 0, 3]);
        let cv = g.constant_f32("v", &[], vec![0.75]);
        g.op_multi("Pad", "", &["X", &pads, &cv], &["Y"], vec![]);
        g.outputs.push(("Y".into(), f, vec![]));
        v.push(Case {
            name: "Pad".into(),
            graph: g,
            x_shape: s.to_vec(),
            x: input(&s, 24),
            ml: false,
        });
    }
    v.push(single(
        "Shape",
        "Shape",
        &s,
        &[],
        &[],
        vec![("start", Attr::Int(1))],
        Elem::Int64,
    ));
    // reductions (opset 17: axes is an attribute except for ReduceSum)
    for op in [
        "ReduceMean",
        "ReduceMax",
        "ReduceMin",
        "ReduceProd",
        "ReduceL2",
        "ReduceL1",
        "ReduceSumSquare",
        "ReduceLogSumExp",
    ] {
        v.push(single(
            &format!("{op}_axes"),
            op,
            &s,
            &[],
            &[],
            vec![("axes", ints(&[0, -1])), ("keepdims", Attr::Int(1))],
            f,
        ));
        v.push(single(
            &format!("{op}_all"),
            op,
            &s,
            &[],
            &[],
            vec![("keepdims", Attr::Int(0))],
            f,
        ));
    }
    v.push(single(
        "ReduceSum_axes",
        "ReduceSum",
        &s,
        &[],
        &[(&[1], vec![1])],
        vec![("keepdims", Attr::Int(0))],
        f,
    ));
    v.push(single(
        "ArgMax",
        "ArgMax",
        &s,
        &[],
        &[],
        vec![("axis", Attr::Int(1))],
        Elem::Int64,
    ));
    v.push(single(
        "ArgMin_last",
        "ArgMin",
        &s,
        &[],
        &[],
        vec![
            ("axis", Attr::Int(-1)),
            ("keepdims", Attr::Int(0)),
            ("select_last_index", Attr::Int(1)),
        ],
        Elem::Int64,
    ));
    v.push(single(
        "Cast_int64",
        "Cast",
        &s,
        &[],
        &[],
        vec![("to", Attr::Int(7))],
        Elem::Int64,
    ));
    // a small chain: Where(X > 0, X, 0.1 * X) then Cast to float
    {
        let mut g = Graph::new("Where_chain");
        g.inputs.push(("X".into(), Elem::Float, vec![]));
        let z = g.constant_f32("z", &[], vec![0.0]);
        let k = g.constant_f32("k", &[1], vec![0.1]);
        let cond = g.op("Greater", &["X", &z], vec![]);
        let neg = g.op("Mul", &["X", &k], vec![]);
        let w = g.op("Where", &[&cond, "X", &neg], vec![]);
        let e = g.op("Equal", &[&w, "X"], vec![]);
        let n = g.op("Not", &[&e], vec![]);
        let cf = g.op("Cast", &[&n], vec![("to", Attr::Int(1))]);
        g.op_multi("Add", "", &[&w, &cf], &["Y"], vec![]);
        g.outputs.push(("Y".into(), f, vec![]));
        v.push(Case {
            name: "Where_chain".into(),
            graph: g,
            x_shape: s.to_vec(),
            x: input(&s, 21),
            ml: false,
        });
    }
    {
        let mut g = Graph::new("Split_Range");
        g.inputs.push(("X".into(), Elem::Float, vec![]));
        let sp = g.constant_i64("sp", &[2], vec![1, 3]);
        g.op_multi(
            "Split",
            "",
            &["X", &sp],
            &["a", "b"],
            vec![("axis", Attr::Int(2))],
        );
        let st = g.constant_f32("st", &[], vec![0.5]);
        let li = g.constant_f32("li", &[], vec![2.0]);
        let de = g.constant_f32("de", &[], vec![0.5]);
        let r = g.op("Range", &[&st, &li, &de], vec![]);
        let b = g.op("Mul", &["b", &r], vec![]);
        g.op_multi(
            "Concat",
            "",
            &["a", &b],
            &["Y"],
            vec![("axis", Attr::Int(2))],
        );
        g.outputs.push(("Y".into(), f, vec![]));
        v.push(Case {
            name: "Split_Range".into(),
            graph: g,
            x_shape: s.to_vec(),
            x: input(&s, 22),
            ml: false,
        });
    }
    {
        let mut g = Graph::new("ConstantOfShape");
        g.inputs.push(("X".into(), Elem::Float, vec![]));
        let sh = g.op("Shape", &["X"], vec![]);
        let c = g.op("ConstantOfShape", &[&sh], vec![]);
        let one = g.constant_f32("one", &[1], vec![1.5]);
        let c1 = g.op("Add", &[&c, &one], vec![]);
        g.op_multi("Mul", "", &["X", &c1], &["Y"], vec![]);
        g.outputs.push(("Y".into(), f, vec![]));
        v.push(Case {
            name: "ConstantOfShape".into(),
            graph: g,
            x_shape: s.to_vec(),
            x: input(&s, 23),
            ml: false,
        });
    }
    // ai.onnx.ml
    let m = [5usize, 3];
    v.push(ml(
        "ml_Scaler",
        "Scaler",
        &m,
        vec![
            ("offset", Attr::Floats(vec![0.5, -1.0, 0.0])),
            ("scale", Attr::Floats(vec![2.0, 0.5, -1.0])),
        ],
        false,
    ));
    for norm in ["MAX", "L1", "L2"] {
        v.push(ml(
            &format!("ml_Normalizer_{norm}"),
            "Normalizer",
            &m,
            vec![("norm", Attr::Str(norm.into()))],
            false,
        ));
    }
    v.push(ml(
        "ml_LinearRegressor",
        "LinearRegressor",
        &m,
        vec![
            (
                "coefficients",
                Attr::Floats(vec![1.0, -2.0, 0.5, 0.3, 0.2, 0.1]),
            ),
            ("intercepts", Attr::Floats(vec![0.5, -0.5])),
            ("targets", Attr::Int(2)),
        ],
        false,
    ));
    for pt in ["NONE", "SOFTMAX", "LOGISTIC"] {
        v.push(ml(
            &format!("ml_LinearClassifier_{pt}"),
            "LinearClassifier",
            &m,
            vec![
                (
                    "coefficients",
                    Attr::Floats(vec![1.0, -2.0, 0.5, 0.3, 0.2, 0.1, -1.0, 0.0, 1.0]),
                ),
                ("intercepts", Attr::Floats(vec![0.5, -0.5, 0.0])),
                ("classlabels_ints", ints(&[3, 5, 7])),
                ("post_transform", Attr::Str(pt.into())),
            ],
            true,
        ));
    }
    v.push(ml(
        "ml_LinearClassifier_binary",
        "LinearClassifier",
        &m,
        vec![
            ("coefficients", Attr::Floats(vec![1.0, -2.0, 0.5])),
            ("intercepts", Attr::Floats(vec![0.25])),
            ("classlabels_ints", ints(&[0, 1])),
            ("post_transform", Attr::Str("LOGISTIC".into())),
        ],
        true,
    ));
    v.push(ml(
        "ml_Binarizer",
        "Binarizer",
        &m,
        vec![("threshold", Attr::Float(0.3))],
        false,
    ));
    v
}

#[test]
fn operators_match_onnxruntime() {
    let dir = std::env::var("DSML_ONNX_OPS_DIR")
        .ok()
        .map(std::path::PathBuf::from);
    if let Some(d) = &dir {
        std::fs::create_dir_all(d).unwrap();
    }
    let mut manifest = String::new();
    let mut cases = cases();
    let mut errors = vec![];
    for c in &mut cases {
        c.graph.inputs[0].2 = c.x_shape.iter().map(|&d| Dim::Fixed(d as i64)).collect();
        let opsets: &[(&str, i64)] = if c.ml {
            &[("", 17), ("ai.onnx.ml", 3)]
        } else {
            &[("", 17)]
        };
        let bytes = model_bytes(&c.graph, opsets, "test", "");
        let model = OnnxModel::from_bytes(&bytes).unwrap();
        let x = OTensor::f32(c.x_shape.clone(), &c.x).unwrap();
        let out = match model.run(&[("X", x)]) {
            Ok(o) => o,
            Err(e) => {
                errors.push(format!("{}: {e}", c.name));
                continue;
            }
        };
        let y = &out["Y"];
        assert!(y.data.iter().all(|v| !v.is_nan()), "{}: NaN output", c.name);
        if let Some(d) = &dir {
            // declare the output shape DSML computed, so onnxruntime checks it too
            c.graph.outputs[0].2 = y.shape.iter().map(|&d| Dim::Fixed(d as i64)).collect();
            let bytes = model_bytes(&c.graph, opsets, "test", "");
            std::fs::write(d.join(format!("{}.onnx", c.name)), &bytes).unwrap();
            let xb: Vec<u8> = c.x.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(d.join(format!("{}.x", c.name)), xb).unwrap();
            let yb: Vec<u8> = y.data.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(d.join(format!("{}.y", c.name)), yb).unwrap();
            let join = |s: &[usize]| {
                if s.is_empty() {
                    "-".to_string()
                } else {
                    s.iter()
                        .map(|v| v.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                }
            };
            manifest += &format!("{} {} {}\n", c.name, join(&c.x_shape), join(&y.shape));
        }
    }
    if let Some(d) = &dir {
        std::fs::write(d.join("manifest.txt"), manifest).unwrap();
    }
    eprintln!("{} ONNX operator cases ran", cases.len());
    assert!(errors.is_empty(), "{errors:#?}");
}
