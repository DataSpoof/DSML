//! ONNX import: parse an ONNX `ModelProto` and run it with a reference interpreter, std-only.
//!
//! [`OnnxModel::from_bytes`] decodes the graph (nodes, initializers, inputs, outputs, opsets) with
//! a bounds-checked protobuf reader; [`OnnxModel::run`] evaluates the nodes in order. Numeric
//! values are held as `f64` internally and tagged with their ONNX element type, so `float32`
//! models give results within float32 rounding of onnxruntime.
//!
//! Supported operators (default domain, opsets 7–21 semantics):
//!
//! * element-wise: `Add Sub Mul Div Pow Mod Neg Abs Exp Log Sqrt Reciprocal Floor Ceil Round Sign
//!   Erf Sin Cos Relu LeakyRelu Elu Selu Sigmoid HardSigmoid Tanh Softplus Softsign Gelu
//!   Clip Min Max Sum Mean Where Equal Less LessOrEqual Greater GreaterOrEqual Not And Or Xor
//!   Cast CastLike Identity Dropout IsNaN`;
//! * linear algebra and NN: `MatMul Gemm Conv MaxPool AveragePool GlobalAveragePool
//!   GlobalMaxPool BatchNormalization LayerNormalization InstanceNormalization Softmax LogSoftmax`;
//! * shapes: `Reshape Transpose Flatten Squeeze Unsqueeze Concat Split Slice Gather Shape Size
//!   ConstantOfShape Constant Expand Tile Range Pad` (constant padding);
//! * reductions: `ReduceSum ReduceMean ReduceMax ReduceMin ReduceProd ReduceL2 ArgMax ArgMin`;
//! * `ai.onnx.ml`: `TreeEnsembleRegressor TreeEnsembleClassifier LinearRegressor LinearClassifier
//!   Scaler Normalizer Binarizer Imputer ArrayFeatureExtractor`.
//!
//! Not supported: control flow (`If`, `Loop`, `Scan`), string tensors, sequence/map types (for
//! example `ZipMap`), external tensor data, and training operators. Unsupported operators fail
//! with an "unsupported" error naming the operator. Tensor sizes are capped by [`MAX_ELEMENTS`].

use dsml_core::{DsmlError, Result};
use std::collections::BTreeMap;

/// Largest tensor (in elements) the interpreter will create.
pub const MAX_ELEMENTS: usize = 1 << 28;

fn bad(msg: impl std::fmt::Display) -> DsmlError {
    DsmlError::serialization(format!("invalid ONNX model: {msg}"))
}

fn unsup(msg: impl std::fmt::Display) -> DsmlError {
    DsmlError::unsupported(format!("ONNX import: {msg}"))
}

// ---------------------------------------------------------------- protobuf reading

#[derive(Clone, Debug)]
enum Pb<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

fn read_varint(b: &[u8], p: &mut usize) -> Result<u64> {
    let mut v = 0u64;
    for shift in (0..64).step_by(7) {
        let x = *b.get(*p).ok_or_else(|| bad("truncated varint"))?;
        *p += 1;
        v |= ((x & 0x7F) as u64) << shift;
        if x & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err(bad("varint too long"))
}

fn fields(b: &[u8]) -> Result<Vec<(u32, Pb<'_>)>> {
    let mut out = vec![];
    let mut p = 0usize;
    while p < b.len() {
        let k = read_varint(b, &mut p)?;
        let (field, wire) = ((k >> 3) as u32, k & 7);
        let v = match wire {
            0 => Pb::Varint(read_varint(b, &mut p)?),
            1 => {
                let x = b.get(p..p + 8).ok_or_else(|| bad("truncated fixed64"))?;
                p += 8;
                Pb::Fixed64(u64::from_le_bytes(x.try_into().expect("8")))
            }
            2 => {
                let n = read_varint(b, &mut p)? as usize;
                let end = p.checked_add(n).ok_or_else(|| bad("length overflow"))?;
                let x = b.get(p..end).ok_or_else(|| bad("truncated field"))?;
                p = end;
                Pb::Bytes(x)
            }
            5 => {
                let x = b.get(p..p + 4).ok_or_else(|| bad("truncated fixed32"))?;
                p += 4;
                Pb::Fixed32(u32::from_le_bytes(x.try_into().expect("4")))
            }
            _ => return Err(bad(format!("unsupported wire type {wire}"))),
        };
        out.push((field, v));
    }
    Ok(out)
}

fn as_str(v: &Pb) -> Result<String> {
    match v {
        Pb::Bytes(b) => Ok(String::from_utf8_lossy(b).into_owned()),
        _ => Err(bad("expected a string")),
    }
}

fn as_int(v: &Pb) -> Result<i64> {
    match v {
        Pb::Varint(x) => Ok(*x as i64),
        _ => Err(bad("expected an integer")),
    }
}

/// Repeated varints, packed or not.
fn push_ints(v: &Pb, out: &mut Vec<i64>) -> Result<()> {
    match v {
        Pb::Varint(x) => out.push(*x as i64),
        Pb::Bytes(b) => {
            let mut p = 0;
            while p < b.len() {
                out.push(read_varint(b, &mut p)? as i64);
            }
        }
        _ => return Err(bad("expected repeated integers")),
    }
    Ok(())
}

fn push_f32s(v: &Pb, out: &mut Vec<f64>) -> Result<()> {
    match v {
        Pb::Fixed32(x) => out.push(f32::from_bits(*x) as f64),
        Pb::Bytes(b) => {
            if b.len() % 4 != 0 {
                return Err(bad("packed floats"));
            }
            out.extend(
                b.chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().expect("4")) as f64),
            );
        }
        _ => return Err(bad("expected repeated floats")),
    }
    Ok(())
}

fn push_f64s(v: &Pb, out: &mut Vec<f64>) -> Result<()> {
    match v {
        Pb::Fixed64(x) => out.push(f64::from_bits(*x)),
        Pb::Bytes(b) => {
            if b.len() % 8 != 0 {
                return Err(bad("packed doubles"));
            }
            out.extend(
                b.chunks_exact(8)
                    .map(|c| f64::from_le_bytes(c.try_into().expect("8"))),
            );
        }
        _ => return Err(bad("expected repeated doubles")),
    }
    Ok(())
}

// ---------------------------------------------------------------- tensors

/// ONNX element type codes.
pub mod dtype {
    pub const FLOAT: i32 = 1;
    pub const UINT8: i32 = 2;
    pub const INT8: i32 = 3;
    pub const UINT16: i32 = 4;
    pub const INT16: i32 = 5;
    pub const INT32: i32 = 6;
    pub const INT64: i32 = 7;
    pub const BOOL: i32 = 9;
    pub const FLOAT16: i32 = 10;
    pub const DOUBLE: i32 = 11;
    pub const UINT32: i32 = 12;
    pub const UINT64: i32 = 13;
    pub const BFLOAT16: i32 = 16;
}

fn is_float(dt: i32) -> bool {
    matches!(
        dt,
        dtype::FLOAT | dtype::DOUBLE | dtype::FLOAT16 | dtype::BFLOAT16
    )
}

/// Round a value to what its element type can hold.
fn coerce(dt: i32, v: f64) -> f64 {
    match dt {
        dtype::FLOAT => v as f32 as f64,
        dtype::FLOAT16 => {
            dsml_core::dtype::f16_to_f32(dsml_core::dtype::f32_to_f16(v as f32)) as f64
        }
        dtype::BFLOAT16 => {
            dsml_core::dtype::bf16_to_f32(dsml_core::dtype::f32_to_bf16(v as f32)) as f64
        }
        dtype::DOUBLE => v,
        dtype::BOOL => (v != 0.0) as u8 as f64,
        _ => {
            if v.is_nan() {
                0.0
            } else {
                let t = v.trunc();
                match dt {
                    dtype::UINT8 => (t as i64 as u8) as f64,
                    dtype::INT8 => (t as i64 as i8) as f64,
                    dtype::UINT16 => (t as i64 as u16) as f64,
                    dtype::INT16 => (t as i64 as i16) as f64,
                    dtype::INT32 => (t as i64 as i32) as f64,
                    dtype::UINT32 => (t as i64 as u32) as f64,
                    _ => t,
                }
            }
        }
    }
}

/// A tensor: ONNX element type, shape and values (held as `f64`).
#[derive(Clone, Debug, PartialEq)]
pub struct OTensor {
    pub dtype: i32,
    pub shape: Vec<usize>,
    pub data: Vec<f64>,
}

impl OTensor {
    fn new(dtype: i32, shape: Vec<usize>, data: Vec<f64>) -> Result<Self> {
        let n = numel(&shape)?;
        if n != data.len() {
            return Err(bad(format!(
                "tensor of shape {shape:?} has {} values",
                data.len()
            )));
        }
        Ok(OTensor { dtype, shape, data })
    }
    /// A `float32` tensor.
    pub fn f32(shape: Vec<usize>, data: &[f32]) -> Result<Self> {
        OTensor::new(
            dtype::FLOAT,
            shape,
            data.iter().map(|&v| v as f64).collect(),
        )
    }
    /// A `float64` tensor.
    pub fn f64(shape: Vec<usize>, data: Vec<f64>) -> Result<Self> {
        OTensor::new(dtype::DOUBLE, shape, data)
    }
    /// An `int64` tensor.
    pub fn i64(shape: Vec<usize>, data: &[i64]) -> Result<Self> {
        OTensor::new(
            dtype::INT64,
            shape,
            data.iter().map(|&v| v as f64).collect(),
        )
    }
    fn scalar(dtype: i32, v: f64) -> Self {
        OTensor {
            dtype,
            shape: vec![],
            data: vec![v],
        }
    }
    /// Values as `f32`.
    pub fn to_f32(&self) -> Vec<f32> {
        self.data.iter().map(|&v| v as f32).collect()
    }
    fn ints(&self) -> Vec<i64> {
        self.data.iter().map(|&v| v as i64).collect()
    }
    fn len(&self) -> usize {
        self.data.len()
    }
    fn with(&self, data: Vec<f64>) -> OTensor {
        OTensor {
            dtype: self.dtype,
            shape: self.shape.clone(),
            data,
        }
    }
}

fn numel(shape: &[usize]) -> Result<usize> {
    let n = shape
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))
        .ok_or_else(|| DsmlError::resource("ONNX tensor too large"))?;
    if n > MAX_ELEMENTS {
        return Err(DsmlError::resource(format!(
            "ONNX tensor of {n} elements exceeds the limit"
        )));
    }
    Ok(n)
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

fn parse_tensor(b: &[u8]) -> Result<(String, OTensor)> {
    let mut dims = vec![];
    let mut dt = 0i32;
    let mut name = String::new();
    let mut raw: Option<&[u8]> = None;
    let mut vals: Vec<f64> = vec![];
    let mut ints: Vec<i64> = vec![];
    for (f, v) in fields(b)? {
        match f {
            1 => push_ints(&v, &mut dims)?,
            2 => dt = as_int(&v)? as i32,
            4 => push_f32s(&v, &mut vals)?,
            5 | 7 | 11 => push_ints(&v, &mut ints)?,
            6 => return Err(unsup("string tensors")),
            8 => name = as_str(&v)?,
            9 => {
                if let Pb::Bytes(x) = v {
                    raw = Some(x);
                }
            }
            10 => push_f64s(&v, &mut vals)?,
            13 => return Err(unsup("tensors with external data")),
            14 if as_int(&v)? == 1 => return Err(unsup("tensors with external data")),
            _ => {}
        }
    }
    let shape: Vec<usize> = dims
        .iter()
        .map(|&d| usize::try_from(d).map_err(|_| bad("negative tensor dimension")))
        .collect::<Result<_>>()?;
    let n = numel(&shape)?;
    let data: Vec<f64> = if let Some(r) = raw {
        let w = match dt {
            dtype::FLOAT | dtype::INT32 | dtype::UINT32 => 4,
            dtype::DOUBLE | dtype::INT64 | dtype::UINT64 => 8,
            dtype::FLOAT16 | dtype::BFLOAT16 | dtype::INT16 | dtype::UINT16 => 2,
            dtype::INT8 | dtype::UINT8 | dtype::BOOL => 1,
            other => return Err(unsup(format!("tensor element type {other}"))),
        };
        if r.len() != n * w {
            return Err(bad(format!("tensor `{name}`: raw_data size")));
        }
        r.chunks_exact(w)
            .map(|c| match dt {
                dtype::FLOAT => f32::from_le_bytes(c.try_into().expect("4")) as f64,
                dtype::INT32 => i32::from_le_bytes(c.try_into().expect("4")) as f64,
                dtype::UINT32 => u32::from_le_bytes(c.try_into().expect("4")) as f64,
                dtype::DOUBLE => f64::from_le_bytes(c.try_into().expect("8")),
                dtype::INT64 => i64::from_le_bytes(c.try_into().expect("8")) as f64,
                dtype::UINT64 => u64::from_le_bytes(c.try_into().expect("8")) as f64,
                dtype::FLOAT16 => {
                    dsml_core::dtype::f16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64
                }
                dtype::BFLOAT16 => {
                    dsml_core::dtype::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64
                }
                dtype::INT16 => i16::from_le_bytes([c[0], c[1]]) as f64,
                dtype::UINT16 => u16::from_le_bytes([c[0], c[1]]) as f64,
                dtype::INT8 => c[0] as i8 as f64,
                _ => c[0] as f64,
            })
            .collect()
    } else if !vals.is_empty() {
        vals
    } else {
        match dt {
            dtype::FLOAT16 => ints
                .iter()
                .map(|&v| dsml_core::dtype::f16_to_f32(v as u16) as f64)
                .collect(),
            dtype::BFLOAT16 => ints
                .iter()
                .map(|&v| dsml_core::dtype::bf16_to_f32(v as u16) as f64)
                .collect(),
            dtype::UINT64 => ints.iter().map(|&v| v as u64 as f64).collect(),
            _ => ints.iter().map(|&v| v as f64).collect(),
        }
    };
    if data.len() != n {
        return Err(bad(format!(
            "tensor `{name}` has {} values for shape {shape:?}",
            data.len()
        )));
    }
    Ok((
        name,
        OTensor {
            dtype: dt,
            shape,
            data,
        },
    ))
}

// ---------------------------------------------------------------- graph

/// An attribute value.
#[derive(Clone, Debug)]
pub enum AttrValue {
    Float(f64),
    Int(i64),
    Str(String),
    Tensor(OTensor),
    Floats(Vec<f64>),
    Ints(Vec<i64>),
    Strs(Vec<String>),
    Graph,
}

/// One graph node.
#[derive(Clone, Debug)]
pub struct NodeDef {
    pub op_type: String,
    pub domain: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: BTreeMap<String, AttrValue>,
}

/// A graph input or output: name, element type and shape (`None` for symbolic dimensions).
#[derive(Clone, Debug)]
pub struct ValueInfo {
    pub name: String,
    pub dtype: i32,
    pub shape: Vec<Option<usize>>,
}

/// A loaded ONNX model.
#[derive(Clone, Debug)]
pub struct OnnxModel {
    pub ir_version: i64,
    pub producer: String,
    /// (domain, version); the default domain is `""`.
    pub opsets: Vec<(String, i64)>,
    pub nodes: Vec<NodeDef>,
    pub initializers: BTreeMap<String, OTensor>,
    /// Graph inputs that are not initializers.
    pub inputs: Vec<ValueInfo>,
    pub outputs: Vec<ValueInfo>,
}

fn parse_attr(b: &[u8]) -> Result<(String, AttrValue)> {
    let mut name = String::new();
    let mut ty = 0i64;
    let (mut f, mut i, mut s, mut t) = (None, None, None, None);
    let mut floats = vec![];
    let mut ints = vec![];
    let mut strs = vec![];
    let mut graph = false;
    for (k, v) in fields(b)? {
        match k {
            1 => name = as_str(&v)?,
            2 => {
                if let Pb::Fixed32(x) = v {
                    f = Some(f32::from_bits(x) as f64);
                }
            }
            3 => i = Some(as_int(&v)?),
            4 => s = Some(as_str(&v)?),
            5 => {
                if let Pb::Bytes(x) = v {
                    t = Some(parse_tensor(x)?.1);
                }
            }
            6 | 11 => graph = true,
            7 => push_f32s(&v, &mut floats)?,
            8 => push_ints(&v, &mut ints)?,
            9 => strs.push(as_str(&v)?),
            20 => ty = as_int(&v)?,
            _ => {}
        }
    }
    let val = match ty {
        1 => AttrValue::Float(f.unwrap_or(0.0)),
        2 => AttrValue::Int(i.unwrap_or(0)),
        3 => AttrValue::Str(s.unwrap_or_default()),
        4 => AttrValue::Tensor(t.ok_or_else(|| bad("tensor attribute without a tensor"))?),
        5 | 10 => AttrValue::Graph,
        6 => AttrValue::Floats(floats),
        7 => AttrValue::Ints(ints),
        8 => AttrValue::Strs(strs),
        _ => {
            // Old writers may omit the type: infer it from what is present.
            if let Some(t) = t {
                AttrValue::Tensor(t)
            } else if graph {
                AttrValue::Graph
            } else if let Some(f) = f {
                AttrValue::Float(f)
            } else if let Some(i) = i {
                AttrValue::Int(i)
            } else if let Some(s) = s {
                AttrValue::Str(s)
            } else if !floats.is_empty() {
                AttrValue::Floats(floats)
            } else if !strs.is_empty() {
                AttrValue::Strs(strs)
            } else {
                AttrValue::Ints(ints)
            }
        }
    };
    Ok((name, val))
}

fn parse_value_info(b: &[u8]) -> Result<ValueInfo> {
    let mut vi = ValueInfo {
        name: String::new(),
        dtype: 0,
        shape: vec![],
    };
    for (k, v) in fields(b)? {
        match (k, v) {
            (1, v) => vi.name = as_str(&v)?,
            (2, Pb::Bytes(tp)) => {
                for (k2, v2) in fields(tp)? {
                    if let (1, Pb::Bytes(tt)) = (k2, v2) {
                        for (k3, v3) in fields(tt)? {
                            match (k3, v3) {
                                (1, v) => vi.dtype = as_int(&v)? as i32,
                                (2, Pb::Bytes(sh)) => {
                                    for (k4, v4) in fields(sh)? {
                                        if let (1, Pb::Bytes(dim)) = (k4, v4) {
                                            let mut d = None;
                                            for (k5, v5) in fields(dim)? {
                                                if k5 == 1 {
                                                    d = usize::try_from(as_int(&v5)?).ok();
                                                }
                                            }
                                            vi.shape.push(d);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(vi)
}

impl OnnxModel {
    /// Parse an ONNX `ModelProto`.
    pub fn from_bytes(bytes: &[u8]) -> Result<OnnxModel> {
        let mut m = OnnxModel {
            ir_version: 0,
            producer: String::new(),
            opsets: vec![],
            nodes: vec![],
            initializers: BTreeMap::new(),
            inputs: vec![],
            outputs: vec![],
        };
        let mut graph: Option<&[u8]> = None;
        for (k, v) in fields(bytes)? {
            match (k, v) {
                (1, v) => m.ir_version = as_int(&v)?,
                (2, v) => m.producer = as_str(&v)?,
                (7, Pb::Bytes(g)) => graph = Some(g),
                (8, Pb::Bytes(os)) => {
                    let mut dom = String::new();
                    let mut ver = 0;
                    for (k2, v2) in fields(os)? {
                        match k2 {
                            1 => dom = as_str(&v2)?,
                            2 => ver = as_int(&v2)?,
                            _ => {}
                        }
                    }
                    m.opsets.push((dom, ver));
                }
                _ => {}
            }
        }
        let g = graph.ok_or_else(|| bad("no graph"))?;
        let mut all_inputs = vec![];
        for (k, v) in fields(g)? {
            let Pb::Bytes(b) = v else { continue };
            match k {
                1 => {
                    let mut n = NodeDef {
                        op_type: String::new(),
                        domain: String::new(),
                        inputs: vec![],
                        outputs: vec![],
                        attrs: BTreeMap::new(),
                    };
                    for (k2, v2) in fields(b)? {
                        match k2 {
                            1 => n.inputs.push(as_str(&v2)?),
                            2 => n.outputs.push(as_str(&v2)?),
                            4 => n.op_type = as_str(&v2)?,
                            5 => {
                                if let Pb::Bytes(a) = v2 {
                                    let (name, val) = parse_attr(a)?;
                                    n.attrs.insert(name, val);
                                }
                            }
                            7 => n.domain = as_str(&v2)?,
                            _ => {}
                        }
                    }
                    m.nodes.push(n);
                }
                5 => {
                    let (name, t) = parse_tensor(b)?;
                    m.initializers.insert(name, t);
                }
                11 => all_inputs.push(parse_value_info(b)?),
                12 => m.outputs.push(parse_value_info(b)?),
                _ => {}
            }
        }
        m.inputs = all_inputs
            .into_iter()
            .filter(|i| !m.initializers.contains_key(&i.name))
            .collect();
        if m.outputs.is_empty() {
            return Err(bad("graph has no outputs"));
        }
        Ok(m)
    }

    /// Load from a file.
    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<OnnxModel> {
        OnnxModel::from_bytes(&std::fs::read(path)?)
    }

    fn opset(&self, domain: &str) -> i64 {
        let d = if domain == "ai.onnx" { "" } else { domain };
        self.opsets
            .iter()
            .find(|(k, _)| k == d || (d.is_empty() && k == "ai.onnx"))
            .map(|o| o.1)
            .unwrap_or(if d.is_empty() { 21 } else { 3 })
    }

    /// Evaluate the graph. Returns every graph output by name.
    pub fn run(&self, inputs: &[(&str, OTensor)]) -> Result<BTreeMap<String, OTensor>> {
        let mut env: BTreeMap<String, OTensor> = self.initializers.clone();
        for (name, t) in inputs {
            env.insert(name.to_string(), t.clone());
        }
        for vi in &self.inputs {
            if !env.contains_key(&vi.name) {
                return Err(DsmlError::invalid(format!(
                    "ONNX input `{}` was not provided",
                    vi.name
                )));
            }
        }
        for node in &self.nodes {
            let ins: Vec<Option<&OTensor>> = node
                .inputs
                .iter()
                .map(|n| {
                    if n.is_empty() {
                        Ok(None)
                    } else {
                        env.get(n).map(Some).ok_or_else(|| {
                            bad(format!(
                                "`{}` uses `{n}` before it is computed",
                                node.op_type
                            ))
                        })
                    }
                })
                .collect::<Result<_>>()?;
            let opset = self.opset(&node.domain);
            let outs = eval(node, &ins, opset).map_err(|e| match e {
                DsmlError::Unsupported(_) | DsmlError::ResourceLimit(_) => e,
                DsmlError::Serialization(m) => DsmlError::Serialization(format!(
                    "{m} (node {}, {})",
                    node.outputs.join(","),
                    node.op_type
                )),
                other => bad(format!(
                    "node {} ({}): {other}",
                    node.outputs.join(","),
                    node.op_type
                )),
            })?;
            for (name, t) in node.outputs.iter().zip(outs) {
                if !name.is_empty() {
                    env.insert(name.clone(), t);
                }
            }
        }
        self.outputs
            .iter()
            .map(|o| {
                env.get(&o.name)
                    .cloned()
                    .map(|t| (o.name.clone(), t))
                    .ok_or_else(|| bad(format!("output `{}` is never computed", o.name)))
            })
            .collect()
    }
}

/// Parse an ONNX model.
pub fn load_onnx(bytes: &[u8]) -> Result<OnnxModel> {
    OnnxModel::from_bytes(bytes)
}

// ---------------------------------------------------------------- attribute helpers

struct A<'a>(&'a BTreeMap<String, AttrValue>);

impl A<'_> {
    fn i(&self, k: &str, d: i64) -> i64 {
        match self.0.get(k) {
            Some(AttrValue::Int(v)) => *v,
            Some(AttrValue::Float(v)) => *v as i64,
            _ => d,
        }
    }
    fn f(&self, k: &str, d: f64) -> f64 {
        match self.0.get(k) {
            Some(AttrValue::Float(v)) => *v,
            Some(AttrValue::Int(v)) => *v as f64,
            _ => d,
        }
    }
    fn s(&self, k: &str, d: &str) -> String {
        match self.0.get(k) {
            Some(AttrValue::Str(v)) => v.clone(),
            _ => d.to_string(),
        }
    }
    fn ints(&self, k: &str) -> Option<Vec<i64>> {
        match self.0.get(k) {
            Some(AttrValue::Ints(v)) => Some(v.clone()),
            Some(AttrValue::Int(v)) => Some(vec![*v]),
            _ => None,
        }
    }
    fn floats(&self, k: &str) -> Option<Vec<f64>> {
        match self.0.get(k) {
            Some(AttrValue::Floats(v)) => Some(v.clone()),
            Some(AttrValue::Float(v)) => Some(vec![*v]),
            Some(AttrValue::Tensor(t)) => Some(t.data.clone()),
            _ => None,
        }
    }
    fn strs(&self, k: &str) -> Option<Vec<String>> {
        match self.0.get(k) {
            Some(AttrValue::Strs(v)) => Some(v.clone()),
            _ => None,
        }
    }
    fn tensor(&self, k: &str) -> Option<&OTensor> {
        match self.0.get(k) {
            Some(AttrValue::Tensor(t)) => Some(t),
            _ => None,
        }
    }
}

fn axis(a: i64, rank: usize) -> Result<usize> {
    let r = rank as i64;
    let v = if a < 0 { a + r } else { a };
    if v < 0 || v >= r.max(1) {
        return Err(bad(format!("axis {a} out of range for rank {rank}")));
    }
    Ok(v as usize)
}

fn req<'a>(ins: &[Option<&'a OTensor>], i: usize) -> Result<&'a OTensor> {
    ins.get(i)
        .copied()
        .flatten()
        .ok_or_else(|| bad(format!("missing input {i}")))
}

fn opt<'a>(ins: &[Option<&'a OTensor>], i: usize) -> Option<&'a OTensor> {
    ins.get(i).copied().flatten()
}

// ---------------------------------------------------------------- broadcasting

fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![0; n];
    for i in 0..n {
        let da = if i + a.len() >= n {
            a[i + a.len() - n]
        } else {
            1
        };
        let db = if i + b.len() >= n {
            b[i + b.len() - n]
        } else {
            1
        };
        out[i] = if da == db || db == 1 {
            da
        } else if da == 1 {
            db
        } else {
            return Err(bad(format!("shapes {a:?} and {b:?} do not broadcast")));
        };
    }
    Ok(out)
}

/// Offsets into a tensor of shape `src` for every element of the broadcast shape `out`.
fn broadcast_index(src: &[usize], out: &[usize]) -> Result<Vec<usize>> {
    let n = numel(out)?;
    let r = out.len();
    let ss = strides(src);
    let mut st = vec![0usize; r];
    for i in 0..src.len() {
        let j = i + r - src.len();
        st[j] = if src[i] == 1 { 0 } else { ss[i] };
    }
    let mut idx = vec![0usize; r];
    let mut res = Vec::with_capacity(n);
    let mut off = 0usize;
    for _ in 0..n {
        res.push(off);
        for d in (0..r).rev() {
            idx[d] += 1;
            off += st[d];
            if idx[d] < out[d] {
                break;
            }
            off -= st[d] * idx[d];
            idx[d] = 0;
        }
    }
    Ok(res)
}

fn binary(a: &OTensor, b: &OTensor, out_dt: i32, f: impl Fn(f64, f64) -> f64) -> Result<OTensor> {
    let shape = broadcast_shape(&a.shape, &b.shape)?;
    let data: Vec<f64> = if a.shape == b.shape {
        a.data.iter().zip(&b.data).map(|(&x, &y)| f(x, y)).collect()
    } else {
        let ia = broadcast_index(&a.shape, &shape)?;
        let ib = broadcast_index(&b.shape, &shape)?;
        ia.iter()
            .zip(&ib)
            .map(|(&i, &j)| f(a.data[i], b.data[j]))
            .collect()
    };
    Ok(OTensor {
        dtype: out_dt,
        shape,
        data: data.into_iter().map(|v| coerce(out_dt, v)).collect(),
    })
}

fn unary(a: &OTensor, f: impl Fn(f64) -> f64) -> OTensor {
    let dt = a.dtype;
    a.with(a.data.iter().map(|&v| coerce(dt, f(v))).collect())
}

fn expand_to(a: &OTensor, shape: &[usize]) -> Result<OTensor> {
    let idx = broadcast_index(&a.shape, shape)?;
    Ok(OTensor {
        dtype: a.dtype,
        shape: shape.to_vec(),
        data: idx.iter().map(|&i| a.data[i]).collect(),
    })
}

// ---------------------------------------------------------------- math helpers

fn erf(x: f64) -> f64 {
    // Maclaurin series for small |x|, continued fraction for the tail (as dsml-numerical).
    if x.abs() < 2.0 {
        let mut sum = x;
        let mut term = x;
        let x2 = x * x;
        let mut n = 0.0;
        while term.abs() > 1e-17 * sum.abs().max(1e-300) && n < 200.0 {
            n += 1.0;
            term *= -x2 / n;
            sum += term / (2.0 * n + 1.0);
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        let s = x.signum();
        let z = x.abs();
        // erfc(z) via Lentz continued fraction.
        let tiny = 1e-300;
        let mut f = z;
        let mut c = z;
        let mut d = 0.0;
        for i in 1..300 {
            let a = i as f64 / 2.0;
            d = z + a * d;
            d = if d.abs() < tiny { tiny } else { d };
            c = z + a / c;
            c = if c.abs() < tiny { tiny } else { c };
            d = 1.0 / d;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        let erfc = (-z * z).exp() / std::f64::consts::PI.sqrt() / f;
        s * (1.0 - erfc)
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Round half to even, as ONNX `Round`.
fn round_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}

// ---------------------------------------------------------------- operators

fn eval(node: &NodeDef, ins: &[Option<&OTensor>], opset: i64) -> Result<Vec<OTensor>> {
    let a = A(&node.attrs);
    let op = node.op_type.as_str();
    let ml = node.domain == "ai.onnx.ml";
    if ml {
        return eval_ml(op, &a, ins);
    }
    if !node.domain.is_empty() && node.domain != "ai.onnx" {
        return Err(unsup(format!("operator domain `{}`", node.domain)));
    }
    let one = |t: OTensor| Ok(vec![t]);
    match op {
        "Identity" | "Dropout" => {
            let x = req(ins, 0)?.clone();
            if op == "Dropout" && node.outputs.len() > 1 {
                let mask = OTensor {
                    dtype: dtype::BOOL,
                    shape: x.shape.clone(),
                    data: vec![1.0; x.len()],
                };
                return Ok(vec![x, mask]);
            }
            one(x)
        }
        "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Mod" => {
            let (x, y) = (req(ins, 0)?, req(ins, 1)?);
            let dt = x.dtype;
            let int = !is_float(dt);
            let fmod = a.i("fmod", 0) == 1;
            binary(x, y, dt, |p, q| match op {
                "Add" => p + q,
                "Sub" => p - q,
                "Mul" => p * q,
                "Div" => {
                    if int {
                        if q == 0.0 {
                            0.0
                        } else {
                            (p / q).trunc()
                        }
                    } else {
                        p / q
                    }
                }
                "Pow" => p.powf(q),
                _ => {
                    if fmod || !int {
                        p % q
                    } else if q == 0.0 {
                        0.0
                    } else {
                        let m = p % q;
                        if m != 0.0 && (m < 0.0) != (q < 0.0) {
                            m + q
                        } else {
                            m
                        }
                    }
                }
            })
            .map(|t| vec![t])
        }
        "Equal" | "Less" | "LessOrEqual" | "Greater" | "GreaterOrEqual" | "And" | "Or" | "Xor" => {
            let (x, y) = (req(ins, 0)?, req(ins, 1)?);
            binary(x, y, dtype::BOOL, |p, q| {
                let r = match op {
                    "Equal" => p == q,
                    "Less" => p < q,
                    "LessOrEqual" => p <= q,
                    "Greater" => p > q,
                    "GreaterOrEqual" => p >= q,
                    "And" => p != 0.0 && q != 0.0,
                    "Or" => p != 0.0 || q != 0.0,
                    _ => (p != 0.0) != (q != 0.0),
                };
                r as u8 as f64
            })
            .map(|t| vec![t])
        }
        "Not" => {
            let x = req(ins, 0)?;
            one(unary(x, |v| (v == 0.0) as u8 as f64))
        }
        "IsNaN" => {
            let x = req(ins, 0)?;
            one(OTensor {
                dtype: dtype::BOOL,
                shape: x.shape.clone(),
                data: x.data.iter().map(|v| v.is_nan() as u8 as f64).collect(),
            })
        }
        "Neg" | "Abs" | "Exp" | "Log" | "Sqrt" | "Reciprocal" | "Floor" | "Ceil" | "Round"
        | "Sign" | "Erf" | "Sin" | "Cos" | "Relu" | "Sigmoid" | "Tanh" | "Softplus"
        | "Softsign" => {
            let x = req(ins, 0)?;
            one(unary(x, |v| match op {
                "Neg" => -v,
                "Abs" => v.abs(),
                "Exp" => v.exp(),
                "Log" => v.ln(),
                "Sqrt" => v.sqrt(),
                "Reciprocal" => 1.0 / v,
                "Floor" => v.floor(),
                "Ceil" => v.ceil(),
                "Round" => round_even(v),
                "Sign" => {
                    if v > 0.0 {
                        1.0
                    } else if v < 0.0 {
                        -1.0
                    } else {
                        0.0
                    }
                }
                "Erf" => erf(v),
                "Sin" => v.sin(),
                "Cos" => v.cos(),
                "Relu" => v.max(0.0),
                "Sigmoid" => sigmoid(v),
                "Tanh" => v.tanh(),
                "Softplus" => {
                    if v > 30.0 {
                        v
                    } else {
                        v.exp().ln_1p()
                    }
                }
                _ => v / (1.0 + v.abs()),
            }))
        }
        "LeakyRelu" => {
            let al = a.f("alpha", 0.01);
            one(unary(req(ins, 0)?, |v| if v < 0.0 { al * v } else { v }))
        }
        "Elu" => {
            let al = a.f("alpha", 1.0);
            one(unary(req(ins, 0)?, |v| {
                if v < 0.0 {
                    al * (v.exp() - 1.0)
                } else {
                    v
                }
            }))
        }
        "Selu" => {
            let al = a.f("alpha", 1.673_263_192_176_818_8);
            let g = a.f("gamma", 1.050_701_022_148_132_3);
            one(unary(req(ins, 0)?, |v| {
                if v <= 0.0 {
                    g * (al * v.exp() - al)
                } else {
                    g * v
                }
            }))
        }
        "HardSigmoid" => {
            let (al, be) = (a.f("alpha", 0.2), a.f("beta", 0.5));
            one(unary(req(ins, 0)?, |v| (al * v + be).clamp(0.0, 1.0)))
        }
        "Gelu" => {
            let tanh = a.s("approximate", "none") == "tanh";
            one(unary(req(ins, 0)?, |v| {
                if tanh {
                    0.5 * v
                        * (1.0
                            + ((2.0 / std::f64::consts::PI).sqrt() * (v + 0.044715 * v * v * v))
                                .tanh())
                } else {
                    0.5 * v * (1.0 + erf(v / std::f64::consts::SQRT_2))
                }
            }))
        }
        "Clip" => {
            let x = req(ins, 0)?;
            let (lo, hi) = if opset >= 11 {
                (
                    opt(ins, 1).map(|t| t.data[0]).unwrap_or(f64::NEG_INFINITY),
                    opt(ins, 2).map(|t| t.data[0]).unwrap_or(f64::INFINITY),
                )
            } else {
                (a.f("min", f64::NEG_INFINITY), a.f("max", f64::INFINITY))
            };
            one(unary(x, |v| if v.is_nan() { v } else { v.max(lo).min(hi) }))
        }
        "Min" | "Max" | "Sum" | "Mean" => {
            let xs: Vec<&OTensor> = ins.iter().flatten().copied().collect();
            let mut acc = (*xs.first().ok_or_else(|| bad("no inputs"))?).clone();
            for x in &xs[1..] {
                let dt = acc.dtype;
                acc = binary(&acc, x, dt, |p, q| match op {
                    "Min" => {
                        if p.is_nan() || q.is_nan() {
                            f64::NAN
                        } else {
                            p.min(q)
                        }
                    }
                    "Max" => {
                        if p.is_nan() || q.is_nan() {
                            f64::NAN
                        } else {
                            p.max(q)
                        }
                    }
                    _ => p + q,
                })?;
            }
            if op == "Mean" {
                let n = xs.len() as f64;
                let dt = acc.dtype;
                acc = acc.with(acc.data.iter().map(|v| coerce(dt, v / n)).collect());
            }
            one(acc)
        }
        "Where" => {
            let (c, x, y) = (req(ins, 0)?, req(ins, 1)?, req(ins, 2)?);
            let shape = broadcast_shape(&broadcast_shape(&c.shape, &x.shape)?, &y.shape)?;
            let (ic, ix, iy) = (
                broadcast_index(&c.shape, &shape)?,
                broadcast_index(&x.shape, &shape)?,
                broadcast_index(&y.shape, &shape)?,
            );
            let data = (0..ic.len())
                .map(|k| {
                    if c.data[ic[k]] != 0.0 {
                        x.data[ix[k]]
                    } else {
                        y.data[iy[k]]
                    }
                })
                .collect();
            one(OTensor {
                dtype: x.dtype,
                shape,
                data,
            })
        }
        "Cast" | "CastLike" => {
            let x = req(ins, 0)?;
            let to = if op == "Cast" {
                a.i("to", dtype::FLOAT as i64) as i32
            } else {
                req(ins, 1)?.dtype
            };
            one(OTensor {
                dtype: to,
                shape: x.shape.clone(),
                data: x.data.iter().map(|&v| coerce(to, v)).collect(),
            })
        }
        "MatMul" => one(matmul(req(ins, 0)?, req(ins, 1)?)?),
        "Gemm" => {
            let (x, w) = (req(ins, 0)?, req(ins, 1)?);
            if x.shape.len() != 2 || w.shape.len() != 2 {
                return Err(bad("Gemm needs 2-D inputs"));
            }
            let (ta, tb) = (a.i("transA", 0) == 1, a.i("transB", 0) == 1);
            let (al, be) = (a.f("alpha", 1.0), a.f("beta", 1.0));
            let (m, k) = if ta {
                (x.shape[1], x.shape[0])
            } else {
                (x.shape[0], x.shape[1])
            };
            let (k2, n) = if tb {
                (w.shape[1], w.shape[0])
            } else {
                (w.shape[0], w.shape[1])
            };
            if k != k2 {
                return Err(bad(format!("Gemm inner dimensions {k} and {k2}")));
            }
            let xa = |i: usize, p: usize| {
                if ta {
                    x.data[p * m + i]
                } else {
                    x.data[i * k + p]
                }
            };
            let wb = |p: usize, j: usize| {
                if tb {
                    w.data[j * k + p]
                } else {
                    w.data[p * n + j]
                }
            };
            let mut out = vec![0f64; numel(&[m, n])?];
            for i in 0..m {
                for j in 0..n {
                    let mut s = 0.0;
                    for p in 0..k {
                        s += xa(i, p) * wb(p, j);
                    }
                    out[i * n + j] = al * s;
                }
            }
            if let Some(c) = opt(ins, 2) {
                let cb = expand_to(c, &[m, n])?;
                for (o, cv) in out.iter_mut().zip(&cb.data) {
                    *o += be * cv;
                }
            }
            let dt = x.dtype;
            one(OTensor {
                dtype: dt,
                shape: vec![m, n],
                data: out.into_iter().map(|v| coerce(dt, v)).collect(),
            })
        }
        "Softmax" | "LogSoftmax" => {
            let x = req(ins, 0)?;
            let r = x.shape.len();
            let ax = axis(a.i("axis", if opset >= 13 { -1 } else { 1 }), r)?;
            // opset < 13 flattens to 2-D at `axis`; opset >= 13 works along one axis.
            let (outer, n, inner) = if opset >= 13 {
                (
                    x.shape[..ax].iter().product::<usize>(),
                    x.shape[ax],
                    x.shape[ax + 1..].iter().product::<usize>(),
                )
            } else {
                (
                    x.shape[..ax].iter().product::<usize>(),
                    x.shape[ax..].iter().product::<usize>(),
                    1,
                )
            };
            let mut out = x.data.clone();
            for o in 0..outer {
                for i in 0..inner {
                    let at = |j: usize| o * n * inner + j * inner + i;
                    let mx = (0..n)
                        .map(|j| x.data[at(j)])
                        .fold(f64::NEG_INFINITY, f64::max);
                    let s: f64 = (0..n).map(|j| (x.data[at(j)] - mx).exp()).sum();
                    for j in 0..n {
                        out[at(j)] = if op == "Softmax" {
                            (x.data[at(j)] - mx).exp() / s
                        } else {
                            x.data[at(j)] - mx - s.ln()
                        };
                    }
                }
            }
            let dt = x.dtype;
            one(x.with(out.into_iter().map(|v| coerce(dt, v)).collect()))
        }
        "Reshape" => {
            let x = req(ins, 0)?;
            let spec = if opset >= 5 {
                req(ins, 1)?.ints()
            } else {
                a.ints("shape").unwrap_or_default()
            };
            let allowzero = a.i("allowzero", 0) == 1;
            one(reshape(x, &spec, allowzero)?)
        }
        "Flatten" => {
            let x = req(ins, 0)?;
            let r = x.shape.len();
            let ax = {
                let v = a.i("axis", 1);
                let v = if v < 0 { v + r as i64 } else { v };
                if v < 0 || v > r as i64 {
                    return Err(bad("Flatten axis"));
                }
                v as usize
            };
            let d0: usize = x.shape[..ax].iter().product();
            let d1: usize = x.shape[ax..].iter().product();
            let mut t = x.clone();
            t.shape = vec![d0, d1];
            one(t)
        }
        "Transpose" => {
            let x = req(ins, 0)?;
            let r = x.shape.len();
            let perm: Vec<usize> = match a.ints("perm") {
                Some(p) => p.iter().map(|&v| axis(v, r)).collect::<Result<_>>()?,
                None => (0..r).rev().collect(),
            };
            one(transpose(x, &perm)?)
        }
        "Squeeze" | "Unsqueeze" => {
            let x = req(ins, 0)?;
            let axes: Option<Vec<i64>> = if opset >= 13 {
                opt(ins, 1).map(|t| t.ints())
            } else {
                a.ints("axes")
            };
            let mut t = x.clone();
            if op == "Squeeze" {
                let r = x.shape.len();
                let ax: Vec<usize> = match axes {
                    Some(v) => v.iter().map(|&v| axis(v, r)).collect::<Result<_>>()?,
                    None => (0..r).filter(|&i| x.shape[i] == 1).collect(),
                };
                for &i in &ax {
                    if x.shape[i] != 1 {
                        return Err(bad("Squeeze of a non-1 dimension"));
                    }
                }
                t.shape = (0..r)
                    .filter(|i| !ax.contains(i))
                    .map(|i| x.shape[i])
                    .collect();
            } else {
                let axes = axes.ok_or_else(|| bad("Unsqueeze without axes"))?;
                let r = x.shape.len() + axes.len();
                let mut ax: Vec<usize> = axes.iter().map(|&v| axis(v, r)).collect::<Result<_>>()?;
                ax.sort_unstable();
                let mut shape = x.shape.clone();
                for &i in &ax {
                    if i > shape.len() {
                        return Err(bad("Unsqueeze axis"));
                    }
                    shape.insert(i, 1);
                }
                t.shape = shape;
            }
            one(t)
        }
        "Concat" => {
            let xs: Vec<&OTensor> = ins.iter().flatten().copied().collect();
            let first = *xs.first().ok_or_else(|| bad("Concat without inputs"))?;
            let r = first.shape.len();
            let ax = axis(a.i("axis", 0), r)?;
            let mut shape = first.shape.clone();
            shape[ax] = 0;
            for x in &xs {
                if x.shape.len() != r || (0..r).any(|i| i != ax && x.shape[i] != first.shape[i]) {
                    return Err(bad("Concat shapes differ"));
                }
                shape[ax] += x.shape[ax];
            }
            let outer: usize = first.shape[..ax].iter().product();
            let inner: usize = first.shape[ax + 1..].iter().product();
            let mut data = Vec::with_capacity(numel(&shape)?);
            for o in 0..outer {
                for x in &xs {
                    let blk = x.shape[ax] * inner;
                    data.extend_from_slice(&x.data[o * blk..(o + 1) * blk]);
                }
            }
            one(OTensor {
                dtype: first.dtype,
                shape,
                data,
            })
        }
        "Split" => {
            let x = req(ins, 0)?;
            let r = x.shape.len();
            let ax = axis(a.i("axis", 0), r)?;
            let n = node.outputs.len();
            let sizes: Vec<usize> = if let Some(s) = opt(ins, 1) {
                s.ints().iter().map(|&v| v as usize).collect()
            } else if let Some(s) = a.ints("split") {
                s.iter().map(|&v| v as usize).collect()
            } else {
                let k = a.i("num_outputs", n as i64).max(1) as usize;
                let per = x.shape[ax].div_ceil(k);
                (0..k)
                    .map(|i| per.min(x.shape[ax].saturating_sub(i * per)))
                    .collect()
            };
            if sizes.iter().sum::<usize>() != x.shape[ax] {
                return Err(bad("Split sizes"));
            }
            let mut start = 0;
            let mut outs = vec![];
            for s in sizes {
                outs.push(slice_axis(x, ax, start, s)?);
                start += s;
            }
            Ok(outs)
        }
        "Slice" => {
            let x = req(ins, 0)?;
            let (starts, ends, axes, steps) = if opset >= 10 {
                (
                    req(ins, 1)?.ints(),
                    req(ins, 2)?.ints(),
                    opt(ins, 3).map(|t| t.ints()),
                    opt(ins, 4).map(|t| t.ints()),
                )
            } else {
                (
                    a.ints("starts").unwrap_or_default(),
                    a.ints("ends").unwrap_or_default(),
                    a.ints("axes"),
                    None,
                )
            };
            one(slice(x, &starts, &ends, axes, steps)?)
        }
        "Gather" => {
            let (x, ind) = (req(ins, 0)?, req(ins, 1)?);
            let r = x.shape.len();
            let ax = axis(a.i("axis", 0), r)?;
            let outer: usize = x.shape[..ax].iter().product();
            let inner: usize = x.shape[ax + 1..].iter().product();
            let n = x.shape[ax] as i64;
            let mut shape = x.shape[..ax].to_vec();
            shape.extend_from_slice(&ind.shape);
            shape.extend_from_slice(&x.shape[ax + 1..]);
            let mut data = Vec::with_capacity(numel(&shape)?);
            for o in 0..outer {
                for &iv in &ind.data {
                    let mut i = iv as i64;
                    if i < 0 {
                        i += n;
                    }
                    if i < 0 || i >= n {
                        return Err(bad("Gather index out of range"));
                    }
                    let base = (o * n as usize + i as usize) * inner;
                    data.extend_from_slice(&x.data[base..base + inner]);
                }
            }
            one(OTensor {
                dtype: x.dtype,
                shape,
                data,
            })
        }
        "Shape" => {
            let x = req(ins, 0)?;
            let r = x.shape.len() as i64;
            let clampi = |v: i64| (if v < 0 { v + r } else { v }).clamp(0, r) as usize;
            let s = clampi(a.i("start", 0));
            let e = clampi(a.i("end", r));
            let dims: Vec<i64> = x.shape[s..e.max(s)].iter().map(|&d| d as i64).collect();
            one(OTensor::i64(vec![dims.len()], &dims)?)
        }
        "Size" => one(OTensor::scalar(dtype::INT64, req(ins, 0)?.len() as f64)),
        "Constant" => {
            if let Some(t) = a.tensor("value") {
                return one(t.clone());
            }
            if let Some(AttrValue::Float(v)) = node.attrs.get("value_float") {
                return one(OTensor::scalar(dtype::FLOAT, *v));
            }
            if let Some(AttrValue::Int(v)) = node.attrs.get("value_int") {
                return one(OTensor::scalar(dtype::INT64, *v as f64));
            }
            if let Some(AttrValue::Floats(v)) = node.attrs.get("value_floats") {
                return one(OTensor::new(dtype::FLOAT, vec![v.len()], v.clone())?);
            }
            if let Some(AttrValue::Ints(v)) = node.attrs.get("value_ints") {
                return one(OTensor::i64(vec![v.len()], v)?);
            }
            Err(unsup("Constant without a numeric value"))
        }
        "ConstantOfShape" => {
            let shape: Vec<usize> = req(ins, 0)?.ints().iter().map(|&v| v as usize).collect();
            let (dt, v) = match a.tensor("value") {
                Some(t) => (t.dtype, t.data.first().copied().unwrap_or(0.0)),
                None => (dtype::FLOAT, 0.0),
            };
            let n = numel(&shape)?;
            one(OTensor {
                dtype: dt,
                shape,
                data: vec![v; n],
            })
        }
        "Expand" => {
            let x = req(ins, 0)?;
            let s: Vec<usize> = req(ins, 1)?.ints().iter().map(|&v| v as usize).collect();
            let shape = broadcast_shape(&x.shape, &s)?;
            one(expand_to(x, &shape)?)
        }
        "Tile" => {
            let x = req(ins, 0)?;
            let reps: Vec<usize> = req(ins, 1)?.ints().iter().map(|&v| v as usize).collect();
            if reps.len() != x.shape.len() {
                return Err(bad("Tile repeats"));
            }
            let shape: Vec<usize> = x.shape.iter().zip(&reps).map(|(d, r)| d * r).collect();
            let n = numel(&shape)?;
            let os = strides(&shape);
            let xs = strides(&x.shape);
            let data = (0..n)
                .map(|lin| {
                    let mut off = 0;
                    for d in 0..shape.len() {
                        let i = (lin / os[d]) % shape[d];
                        off += (i % x.shape[d]) * xs[d];
                    }
                    x.data[off]
                })
                .collect();
            one(OTensor {
                dtype: x.dtype,
                shape,
                data,
            })
        }
        "Range" => {
            let (s, l, d) = (req(ins, 0)?, req(ins, 1)?, req(ins, 2)?);
            let (s0, l0, d0) = (s.data[0], l.data[0], d.data[0]);
            if d0 == 0.0 {
                return Err(bad("Range delta is zero"));
            }
            let n = ((l0 - s0) / d0).ceil().max(0.0) as usize;
            numel(&[n])?;
            let dt = s.dtype;
            one(OTensor {
                dtype: dt,
                shape: vec![n],
                data: (0..n).map(|i| coerce(dt, s0 + i as f64 * d0)).collect(),
            })
        }
        "Pad" => {
            let x = req(ins, 0)?;
            let mode = a.s("mode", "constant");
            if mode != "constant" {
                return Err(unsup(format!("Pad mode `{mode}`")));
            }
            let r = x.shape.len();
            let pads: Vec<i64> = if opset >= 11 {
                req(ins, 1)?.ints()
            } else {
                a.ints("pads").unwrap_or_default()
            };
            let cval = if opset >= 11 {
                opt(ins, 2).map(|t| t.data[0]).unwrap_or(0.0)
            } else {
                a.f("value", 0.0)
            };
            let axes: Vec<usize> = match opt(ins, 3) {
                Some(t) => t
                    .ints()
                    .iter()
                    .map(|&v| axis(v, r))
                    .collect::<Result<_>>()?,
                None => (0..r).collect(),
            };
            if pads.len() != 2 * axes.len() {
                return Err(bad("Pad pads length"));
            }
            let mut before = vec![0i64; r];
            let mut after = vec![0i64; r];
            for (k, &ax) in axes.iter().enumerate() {
                before[ax] = pads[k];
                after[ax] = pads[k + axes.len()];
            }
            let shape: Vec<usize> = (0..r)
                .map(|d| (x.shape[d] as i64 + before[d] + after[d]).max(0) as usize)
                .collect();
            let n = numel(&shape)?;
            let os = strides(&shape);
            let xs = strides(&x.shape);
            let data = (0..n)
                .map(|lin| {
                    let mut off = 0usize;
                    for d in 0..r {
                        let i = ((lin / os[d]) % shape[d]) as i64 - before[d];
                        if i < 0 || i >= x.shape[d] as i64 {
                            return cval;
                        }
                        off += i as usize * xs[d];
                    }
                    x.data[off]
                })
                .collect();
            one(OTensor {
                dtype: x.dtype,
                shape,
                data,
            })
        }
        "ReduceSum" | "ReduceMean" | "ReduceMax" | "ReduceMin" | "ReduceProd" | "ReduceL2"
        | "ReduceL1" | "ReduceSumSquare" | "ReduceLogSumExp" => {
            let x = req(ins, 0)?;
            let axes_from_input = (op == "ReduceSum" && opset >= 13) || opset >= 18;
            let axes = if axes_from_input {
                opt(ins, 1).map(|t| t.ints())
            } else {
                a.ints("axes")
            };
            let keep = a.i("keepdims", 1) == 1;
            let noop = a.i("noop_with_empty_axes", 0) == 1;
            if axes.as_ref().map_or(true, |v| v.is_empty()) && noop {
                return one(x.clone());
            }
            one(reduce(x, axes, keep, op)?)
        }
        "ArgMax" | "ArgMin" => {
            let x = req(ins, 0)?;
            let r = x.shape.len();
            let ax = axis(a.i("axis", 0), r)?;
            let keep = a.i("keepdims", 1) == 1;
            let last = a.i("select_last_index", 0) == 1;
            let outer: usize = x.shape[..ax].iter().product();
            let n = x.shape[ax];
            let inner: usize = x.shape[ax + 1..].iter().product();
            let mut data = Vec::with_capacity(outer * inner);
            for o in 0..outer {
                for i in 0..inner {
                    let mut best = 0usize;
                    for j in 1..n {
                        let v = x.data[(o * n + j) * inner + i];
                        let b = x.data[(o * n + best) * inner + i];
                        let better = if op == "ArgMax" { v > b } else { v < b };
                        if better || (last && v == b) {
                            best = j;
                        }
                    }
                    data.push(best as f64);
                }
            }
            let mut shape = x.shape.clone();
            if keep {
                shape[ax] = 1;
            } else {
                shape.remove(ax);
            }
            one(OTensor {
                dtype: dtype::INT64,
                shape,
                data,
            })
        }
        "BatchNormalization" => {
            let x = req(ins, 0)?;
            let (sc, b, mean, var) = (req(ins, 1)?, req(ins, 2)?, req(ins, 3)?, req(ins, 4)?);
            let eps = a.f("epsilon", 1e-5);
            if x.shape.len() < 2 {
                return Err(bad("BatchNormalization input rank"));
            }
            let c = x.shape[1];
            let inner: usize = x.shape[2..].iter().product();
            let dt = x.dtype;
            let data = x
                .data
                .iter()
                .enumerate()
                .map(|(k, &v)| {
                    let ch = (k / inner) % c;
                    coerce(
                        dt,
                        (v - mean.data[ch]) / (var.data[ch] + eps).sqrt() * sc.data[ch]
                            + b.data[ch],
                    )
                })
                .collect();
            one(x.with(data))
        }
        "InstanceNormalization" => {
            let x = req(ins, 0)?;
            let (sc, b) = (req(ins, 1)?, req(ins, 2)?);
            let eps = a.f("epsilon", 1e-5);
            let (n, c) = (x.shape[0], x.shape[1]);
            let inner: usize = x.shape[2..].iter().product();
            let mut out = x.data.clone();
            for i in 0..n * c {
                let s = &x.data[i * inner..(i + 1) * inner];
                let m = s.iter().sum::<f64>() / inner as f64;
                let v = s.iter().map(|q| (q - m).powi(2)).sum::<f64>() / inner as f64;
                let ch = i % c;
                for (o, &q) in out[i * inner..(i + 1) * inner].iter_mut().zip(s) {
                    *o = coerce(
                        x.dtype,
                        (q - m) / (v + eps).sqrt() * sc.data[ch] + b.data[ch],
                    );
                }
            }
            one(x.with(out))
        }
        "LayerNormalization" => {
            let x = req(ins, 0)?;
            let r = x.shape.len();
            let ax = axis(a.i("axis", -1), r)?;
            let eps = a.f("epsilon", 1e-5);
            let inner: usize = x.shape[ax..].iter().product();
            let outer = x.len() / inner.max(1);
            let sc = expand_to(req(ins, 1)?, &x.shape[ax..])?;
            let b = match opt(ins, 2) {
                Some(b) => Some(expand_to(b, &x.shape[ax..])?),
                None => None,
            };
            let mut out = x.data.clone();
            for o in 0..outer {
                let s = &x.data[o * inner..(o + 1) * inner];
                let m = s.iter().sum::<f64>() / inner as f64;
                let v = s.iter().map(|q| (q - m).powi(2)).sum::<f64>() / inner as f64;
                for j in 0..inner {
                    let mut y = (s[j] - m) / (v + eps).sqrt() * sc.data[j];
                    if let Some(b) = &b {
                        y += b.data[j];
                    }
                    out[o * inner + j] = coerce(x.dtype, y);
                }
            }
            one(x.with(out))
        }
        "Conv" => one(conv(&a, req(ins, 0)?, req(ins, 1)?, opt(ins, 2))?),
        "MaxPool" | "AveragePool" => {
            let x = req(ins, 0)?;
            let out = pool(&a, x, op == "MaxPool")?;
            if node.outputs.len() > 1 {
                return Err(unsup("MaxPool indices output"));
            }
            one(out)
        }
        "GlobalAveragePool" | "GlobalMaxPool" => {
            let x = req(ins, 0)?;
            if x.shape.len() < 3 {
                return Err(bad("global pooling needs N, C and spatial dimensions"));
            }
            let (n, c) = (x.shape[0], x.shape[1]);
            let inner: usize = x.shape[2..].iter().product();
            let data = (0..n * c)
                .map(|i| {
                    let s = &x.data[i * inner..(i + 1) * inner];
                    let v = if op == "GlobalMaxPool" {
                        s.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                    } else {
                        s.iter().sum::<f64>() / inner as f64
                    };
                    coerce(x.dtype, v)
                })
                .collect();
            let mut shape = vec![n, c];
            shape.extend(std::iter::repeat(1).take(x.shape.len() - 2));
            one(OTensor {
                dtype: x.dtype,
                shape,
                data,
            })
        }
        other => Err(unsup(format!("operator `{other}`"))),
    }
}

fn reshape(x: &OTensor, spec: &[i64], allowzero: bool) -> Result<OTensor> {
    let mut shape = Vec::with_capacity(spec.len());
    let mut infer = None;
    for (i, &d) in spec.iter().enumerate() {
        if d == -1 {
            if infer.is_some() {
                return Err(bad("Reshape with two -1 dimensions"));
            }
            infer = Some(i);
            shape.push(1);
        } else if d == 0 && !allowzero {
            shape.push(
                *x.shape
                    .get(i)
                    .ok_or_else(|| bad("Reshape 0 beyond input rank"))?,
            );
        } else if d < 0 {
            return Err(bad("negative Reshape dimension"));
        } else {
            shape.push(d as usize);
        }
    }
    if let Some(i) = infer {
        let known: usize = shape.iter().product();
        if known == 0 || x.len() % known != 0 {
            return Err(bad("Reshape cannot infer -1"));
        }
        shape[i] = x.len() / known;
    }
    if numel(&shape)? != x.len() {
        return Err(bad(format!("cannot reshape {:?} to {shape:?}", x.shape)));
    }
    let mut t = x.clone();
    t.shape = shape;
    Ok(t)
}

fn transpose(x: &OTensor, perm: &[usize]) -> Result<OTensor> {
    let r = x.shape.len();
    if perm.len() != r {
        return Err(bad("Transpose perm length"));
    }
    let shape: Vec<usize> = perm.iter().map(|&p| x.shape[p]).collect();
    let xs = strides(&x.shape);
    let os = strides(&shape);
    let n = x.len();
    let mut data = vec![0f64; n];
    for (lin, d) in data.iter_mut().enumerate() {
        let mut off = 0;
        for k in 0..r {
            let i = (lin / os[k]) % shape[k];
            off += i * xs[perm[k]];
        }
        *d = x.data[off];
    }
    Ok(OTensor {
        dtype: x.dtype,
        shape,
        data,
    })
}

fn slice_axis(x: &OTensor, ax: usize, start: usize, len: usize) -> Result<OTensor> {
    let outer: usize = x.shape[..ax].iter().product();
    let n = x.shape[ax];
    let inner: usize = x.shape[ax + 1..].iter().product();
    let mut data = Vec::with_capacity(outer * len * inner);
    for o in 0..outer {
        let base = (o * n + start) * inner;
        data.extend_from_slice(&x.data[base..base + len * inner]);
    }
    let mut shape = x.shape.clone();
    shape[ax] = len;
    Ok(OTensor {
        dtype: x.dtype,
        shape,
        data,
    })
}

fn slice(
    x: &OTensor,
    starts: &[i64],
    ends: &[i64],
    axes: Option<Vec<i64>>,
    steps: Option<Vec<i64>>,
) -> Result<OTensor> {
    let r = x.shape.len();
    let axes: Vec<usize> = match axes {
        Some(v) => v.iter().map(|&a| axis(a, r)).collect::<Result<_>>()?,
        None => (0..starts.len()).collect(),
    };
    if starts.len() != axes.len() || ends.len() != axes.len() {
        return Err(bad("Slice starts/ends/axes lengths"));
    }
    let steps = steps.unwrap_or_else(|| vec![1; axes.len()]);
    let mut st = vec![0i64; r];
    let mut sp = vec![1i64; r];
    let mut cnt: Vec<usize> = x.shape.clone();
    for (k, &ax) in axes.iter().enumerate() {
        let d = x.shape[ax] as i64;
        let step = steps[k];
        if step == 0 {
            return Err(bad("Slice step 0"));
        }
        let norm = |v: i64| if v < 0 { v + d } else { v };
        let (s, e) = if step > 0 {
            (norm(starts[k]).clamp(0, d), norm(ends[k]).clamp(0, d))
        } else {
            (
                norm(starts[k]).clamp(-1, d - 1),
                norm(ends[k]).clamp(-1, d - 1),
            )
        };
        let c = if step > 0 {
            ((e - s).max(0) + step - 1) / step
        } else {
            ((s - e).max(0) + (-step) - 1) / (-step)
        };
        st[ax] = s;
        sp[ax] = step;
        cnt[ax] = c as usize;
    }
    let n = numel(&cnt)?;
    let xs = strides(&x.shape);
    let os = strides(&cnt);
    let data = (0..n)
        .map(|lin| {
            let mut off = 0i64;
            for d in 0..r {
                let i = ((lin / os[d]) % cnt[d]) as i64;
                off += (st[d] + i * sp[d]) * xs[d] as i64;
            }
            x.data[off as usize]
        })
        .collect();
    Ok(OTensor {
        dtype: x.dtype,
        shape: cnt,
        data,
    })
}

fn reduce(x: &OTensor, axes: Option<Vec<i64>>, keep: bool, op: &str) -> Result<OTensor> {
    let r = x.shape.len();
    let axes: Vec<usize> = match axes {
        Some(v) if !v.is_empty() => v.iter().map(|&a| axis(a, r)).collect::<Result<_>>()?,
        _ => (0..r).collect(),
    };
    let out_shape_keep: Vec<usize> = (0..r)
        .map(|d| if axes.contains(&d) { 1 } else { x.shape[d] })
        .collect();
    let n_out = numel(&out_shape_keep)?;
    let init = match op {
        "ReduceMax" => f64::NEG_INFINITY,
        "ReduceMin" => f64::INFINITY,
        "ReduceProd" => 1.0,
        _ => 0.0,
    };
    let mut acc = vec![init; n_out];
    let mut cnt = vec![0usize; n_out];
    let xs = strides(&x.shape);
    let os = strides(&out_shape_keep);
    // For LogSumExp, first find the max per output for stability.
    let mut mx = vec![f64::NEG_INFINITY; n_out];
    let out_index = |lin: usize| -> usize {
        let mut o = 0;
        for d in 0..r {
            let i = (lin / xs[d]) % x.shape[d];
            if !axes.contains(&d) {
                o += i * os[d];
            }
        }
        o
    };
    if op == "ReduceLogSumExp" {
        for (lin, &v) in x.data.iter().enumerate() {
            let o = out_index(lin);
            mx[o] = mx[o].max(v);
        }
    }
    for (lin, &v) in x.data.iter().enumerate() {
        let o = out_index(lin);
        cnt[o] += 1;
        acc[o] = match op {
            "ReduceMax" => {
                if v.is_nan() || acc[o].is_nan() {
                    f64::NAN
                } else {
                    acc[o].max(v)
                }
            }
            "ReduceMin" => {
                if v.is_nan() || acc[o].is_nan() {
                    f64::NAN
                } else {
                    acc[o].min(v)
                }
            }
            "ReduceProd" => acc[o] * v,
            "ReduceL2" | "ReduceSumSquare" => acc[o] + v * v,
            "ReduceL1" => acc[o] + v.abs(),
            "ReduceLogSumExp" => acc[o] + (v - mx[o]).exp(),
            _ => acc[o] + v,
        };
    }
    let dt = x.dtype;
    let data: Vec<f64> = acc
        .iter()
        .enumerate()
        .map(|(o, &v)| {
            coerce(
                dt,
                match op {
                    "ReduceMean" => v / cnt[o].max(1) as f64,
                    "ReduceL2" => v.sqrt(),
                    "ReduceLogSumExp" => v.ln() + mx[o],
                    _ => v,
                },
            )
        })
        .collect();
    let shape = if keep {
        out_shape_keep
    } else {
        (0..r)
            .filter(|d| !axes.contains(d))
            .map(|d| x.shape[d])
            .collect()
    };
    Ok(OTensor {
        dtype: dt,
        shape,
        data,
    })
}

fn matmul(a: &OTensor, b: &OTensor) -> Result<OTensor> {
    let (mut sa, mut sb) = (a.shape.clone(), b.shape.clone());
    let a1 = sa.len() == 1;
    let b1 = sb.len() == 1;
    if a1 {
        sa.insert(0, 1);
    }
    if b1 {
        sb.push(1);
    }
    if sa.len() < 2 || sb.len() < 2 {
        return Err(bad("MatMul of a scalar"));
    }
    let (m, k) = (sa[sa.len() - 2], sa[sa.len() - 1]);
    let (k2, n) = (sb[sb.len() - 2], sb[sb.len() - 1]);
    if k != k2 {
        return Err(bad(format!("MatMul inner dimensions {k} and {k2}")));
    }
    let batch = broadcast_shape(&sa[..sa.len() - 2], &sb[..sb.len() - 2])?;
    let nb = numel(&batch)?;
    let ia = broadcast_index(&sa[..sa.len() - 2], &batch)?;
    let ib = broadcast_index(&sb[..sb.len() - 2], &batch)?;
    let mut data = vec![0f64; numel(&[nb, m, n])?];
    for bi in 0..nb {
        let ao = ia[bi] * m * k;
        let bo = ib[bi] * k * n;
        let out = &mut data[bi * m * n..(bi + 1) * m * n];
        for i in 0..m {
            for p in 0..k {
                let av = a.data[ao + i * k + p];
                if av == 0.0 {
                    continue;
                }
                let brow = &b.data[bo + p * n..bo + p * n + n];
                for (o, &bv) in out[i * n..i * n + n].iter_mut().zip(brow) {
                    *o += av * bv;
                }
            }
        }
    }
    let mut shape = batch;
    if !a1 {
        shape.push(m);
    }
    if !b1 {
        shape.push(n);
    }
    let dt = a.dtype;
    Ok(OTensor {
        dtype: dt,
        shape,
        data: data.into_iter().map(|v| coerce(dt, v)).collect(),
    })
}

/// Spatial geometry shared by Conv and pooling: output sizes and begin pads.
fn geometry(
    a: &A,
    in_sp: &[usize],
    kernel: &[usize],
    strides_: &[usize],
    dil: &[usize],
    ceil: bool,
) -> Result<(Vec<usize>, Vec<i64>)> {
    let nd = in_sp.len();
    let auto = a.s("auto_pad", "NOTSET");
    let mut pads = a.ints("pads").unwrap_or_else(|| vec![0; 2 * nd]);
    if pads.len() != 2 * nd {
        return Err(bad("pads length"));
    }
    let mut out = vec![0usize; nd];
    for d in 0..nd {
        let ek = ((kernel[d] - 1) * dil[d] + 1) as i64;
        let i = in_sp[d] as i64;
        let s = strides_[d] as i64;
        match auto.as_str() {
            "SAME_UPPER" | "SAME_LOWER" => {
                let o = (i + s - 1) / s;
                let total = ((o - 1) * s + ek - i).max(0);
                let (lo, hi) = if auto == "SAME_UPPER" {
                    (total / 2, total - total / 2)
                } else {
                    (total - total / 2, total / 2)
                };
                pads[d] = lo;
                pads[d + nd] = hi;
                out[d] = o as usize;
            }
            "VALID" => {
                pads[d] = 0;
                pads[d + nd] = 0;
                out[d] = ((i - ek) / s + 1).max(0) as usize;
            }
            _ => {
                let span = i + pads[d] + pads[d + nd] - ek;
                if span < 0 {
                    return Err(bad("kernel larger than the padded input"));
                }
                let mut o = if ceil {
                    (span + s - 1) / s + 1
                } else {
                    span / s + 1
                };
                // A ceil-mode window must start inside the input or left padding.
                if ceil && (o - 1) * s >= i + pads[d] {
                    o -= 1;
                }
                out[d] = o as usize;
            }
        }
    }
    Ok((out, pads[..nd].to_vec()))
}

fn conv(a: &A, x: &OTensor, w: &OTensor, b: Option<&OTensor>) -> Result<OTensor> {
    if x.shape.len() < 3 || w.shape.len() != x.shape.len() {
        return Err(bad("Conv input/weight ranks"));
    }
    let nd = x.shape.len() - 2;
    let (n, c) = (x.shape[0], x.shape[1]);
    let m = w.shape[0];
    let group = a.i("group", 1).max(1) as usize;
    let cg = w.shape[1];
    if c != cg * group || m % group != 0 {
        return Err(bad("Conv channel/group mismatch"));
    }
    let kernel: Vec<usize> = w.shape[2..].to_vec();
    let st: Vec<usize> = a
        .ints("strides")
        .map(|v| v.iter().map(|&s| s.max(1) as usize).collect())
        .unwrap_or_else(|| vec![1; nd]);
    let dil: Vec<usize> = a
        .ints("dilations")
        .map(|v| v.iter().map(|&s| s.max(1) as usize).collect())
        .unwrap_or_else(|| vec![1; nd]);
    let in_sp = &x.shape[2..];
    let (out_sp, pad) = geometry(a, in_sp, &kernel, &st, &dil, false)?;
    let mut shape = vec![n, m];
    shape.extend_from_slice(&out_sp);
    let total = numel(&shape)?;
    let osz: usize = out_sp.iter().product();
    let ksz: usize = kernel.iter().product();
    let isz: usize = in_sp.iter().product();
    let ks = strides(&kernel);
    let is_ = strides(in_sp);
    let os = strides(&out_sp);
    let mpg = m / group;
    let mut data = vec![0f64; total];
    for ni in 0..n {
        for mi in 0..m {
            let g = mi / mpg;
            let bias = b.map(|b| b.data[mi]).unwrap_or(0.0);
            for o in 0..osz {
                let mut s = bias;
                for ci in 0..cg {
                    let xc = ni * c * isz + (g * cg + ci) * isz;
                    let wc = (mi * cg + ci) * ksz;
                    'k: for kk in 0..ksz {
                        let mut off = 0usize;
                        for d in 0..nd {
                            let oi = (o / os[d]) % out_sp[d];
                            let ki = (kk / ks[d]) % kernel[d];
                            let pos = (oi * st[d] + ki * dil[d]) as i64 - pad[d];
                            if pos < 0 || pos >= in_sp[d] as i64 {
                                continue 'k;
                            }
                            off += pos as usize * is_[d];
                        }
                        s += x.data[xc + off] * w.data[wc + kk];
                    }
                }
                data[(ni * m + mi) * osz + o] = coerce(x.dtype, s);
            }
        }
    }
    Ok(OTensor {
        dtype: x.dtype,
        shape,
        data,
    })
}

fn pool(a: &A, x: &OTensor, max: bool) -> Result<OTensor> {
    if x.shape.len() < 3 {
        return Err(bad("pooling input rank"));
    }
    let nd = x.shape.len() - 2;
    let kernel: Vec<usize> = a
        .ints("kernel_shape")
        .ok_or_else(|| bad("pooling without kernel_shape"))?
        .iter()
        .map(|&k| k.max(1) as usize)
        .collect();
    if kernel.len() != nd {
        return Err(bad("kernel_shape rank"));
    }
    let st: Vec<usize> = a
        .ints("strides")
        .map(|v| v.iter().map(|&s| s.max(1) as usize).collect())
        .unwrap_or_else(|| vec![1; nd]);
    let dil: Vec<usize> = a
        .ints("dilations")
        .map(|v| v.iter().map(|&s| s.max(1) as usize).collect())
        .unwrap_or_else(|| vec![1; nd]);
    let ceil = a.i("ceil_mode", 0) == 1;
    let include_pad = a.i("count_include_pad", 0) == 1;
    let in_sp = &x.shape[2..];
    let (out_sp, pad) = geometry(a, in_sp, &kernel, &st, &dil, ceil)?;
    let pads_all = a.ints("pads").unwrap_or_else(|| vec![0; 2 * nd]);
    let (n, c) = (x.shape[0], x.shape[1]);
    let mut shape = vec![n, c];
    shape.extend_from_slice(&out_sp);
    let total = numel(&shape)?;
    let osz: usize = out_sp.iter().product();
    let ksz: usize = kernel.iter().product();
    let isz: usize = in_sp.iter().product();
    let ks = strides(&kernel);
    let is_ = strides(in_sp);
    let os = strides(&out_sp);
    let mut data = vec![0f64; total];
    for nc in 0..n * c {
        for o in 0..osz {
            let mut acc = if max { f64::NEG_INFINITY } else { 0.0 };
            let mut count = 0usize;
            let mut padded_count = 0usize;
            'k: for kk in 0..ksz {
                let mut off = 0usize;
                let mut inside_padded = true;
                for d in 0..nd {
                    let oi = (o / os[d]) % out_sp[d];
                    let ki = (kk / ks[d]) % kernel[d];
                    let pos = (oi * st[d] + ki * dil[d]) as i64 - pad[d];
                    let hi_pad = pads_all.get(d + nd).copied().unwrap_or(0);
                    if pos < -pad[d] || pos >= in_sp[d] as i64 + hi_pad {
                        inside_padded = false;
                    }
                    if pos < 0 || pos >= in_sp[d] as i64 {
                        if inside_padded {
                            padded_count += 1;
                        }
                        continue 'k;
                    }
                    off += pos as usize * is_[d];
                }
                let v = x.data[nc * isz + off];
                if max {
                    acc = acc.max(v);
                } else {
                    acc += v;
                }
                count += 1;
                padded_count += 1;
            }
            let v = if max {
                acc
            } else {
                acc / (if include_pad { padded_count } else { count }).max(1) as f64
            };
            data[nc * osz + o] = coerce(x.dtype, v);
        }
    }
    Ok(OTensor {
        dtype: x.dtype,
        shape,
        data,
    })
}

// ---------------------------------------------------------------- ai.onnx.ml

fn post_transform(kind: &str, scores: &mut [f64], n_cols: usize) -> Result<()> {
    match kind {
        "NONE" => {}
        "LOGISTIC" => scores.iter_mut().for_each(|v| *v = sigmoid(*v)),
        "SOFTMAX" | "SOFTMAX_ZERO" => {
            for row in scores.chunks_mut(n_cols.max(1)) {
                let zero = kind == "SOFTMAX_ZERO";
                let mx = row
                    .iter()
                    .filter(|v| !zero || **v != 0.0)
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut s = 0.0;
                for v in row.iter_mut() {
                    *v = if zero && *v == 0.0 {
                        0.0
                    } else {
                        (*v - mx).exp()
                    };
                    s += *v;
                }
                if s > 0.0 {
                    row.iter_mut().for_each(|v| *v /= s);
                }
            }
        }
        "PROBIT" => {
            // inverse normal CDF: sqrt(2) * erfinv(2p - 1), via Newton on erf.
            for v in scores.iter_mut() {
                let y = 2.0 * *v - 1.0;
                let mut z = 0.0f64;
                for _ in 0..60 {
                    let f = erf(z) - y;
                    let d = 2.0 / std::f64::consts::PI.sqrt() * (-z * z).exp();
                    if d == 0.0 {
                        break;
                    }
                    z -= f / d;
                }
                *v = std::f64::consts::SQRT_2 * z;
            }
        }
        other => return Err(unsup(format!("post_transform `{other}`"))),
    }
    Ok(())
}

struct TreeNode {
    feature: usize,
    value: f64,
    mode: u8, // 0 LEQ, 1 LT, 2 GTE, 3 GT, 4 EQ, 5 NEQ, 6 LEAF
    t: usize,
    f: usize,
    missing_true: bool,
    targets: Vec<(usize, f64)>,
}

/// Build per-tree node arrays from the flattened attribute lists.
fn build_trees(a: &A, prefix: &str) -> Result<Vec<Vec<TreeNode>>> {
    let get_i = |k: &str| a.ints(k).unwrap_or_default();
    let tree_ids = get_i("nodes_treeids");
    let node_ids = get_i("nodes_nodeids");
    let feat = get_i("nodes_featureids");
    let vals = a
        .floats("nodes_values")
        .or_else(|| a.floats("nodes_values_as_tensor"))
        .unwrap_or_default();
    let modes = a.strs("nodes_modes").unwrap_or_default();
    let tn = get_i("nodes_truenodeids");
    let fnn = get_i("nodes_falsenodeids");
    let miss = get_i("nodes_missing_value_tracks_true");
    let n = tree_ids.len();
    if [
        node_ids.len(),
        feat.len(),
        vals.len(),
        modes.len(),
        tn.len(),
        fnn.len(),
    ]
    .iter()
    .any(|&l| l != n)
    {
        return Err(bad("tree ensemble attribute lengths differ"));
    }
    let mut trees: BTreeMap<i64, BTreeMap<i64, usize>> = BTreeMap::new();
    for i in 0..n {
        trees.entry(tree_ids[i]).or_default().insert(node_ids[i], i);
    }
    let tid: Vec<i64> = trees.keys().copied().collect();
    let pos = |t: i64, nid: i64| -> Result<usize> {
        trees[&t]
            .keys()
            .position(|&k| k == nid)
            .ok_or_else(|| bad(format!("tree {t} has no node {nid}")))
    };
    let mut out: Vec<Vec<TreeNode>> = Vec::with_capacity(tid.len());
    for &t in &tid {
        let mut nodes = Vec::new();
        for &i in trees[&t].values() {
            let mode = match modes[i].as_str() {
                "BRANCH_LEQ" => 0,
                "BRANCH_LT" => 1,
                "BRANCH_GTE" => 2,
                "BRANCH_GT" => 3,
                "BRANCH_EQ" => 4,
                "BRANCH_NEQ" => 5,
                "LEAF" => 6,
                other => return Err(bad(format!("tree node mode `{other}`"))),
            };
            let (tt, ff) = if mode == 6 {
                (0, 0)
            } else {
                (pos(t, tn[i])?, pos(t, fnn[i])?)
            };
            nodes.push(TreeNode {
                feature: usize::try_from(feat[i]).map_err(|_| bad("negative feature id"))?,
                value: vals[i],
                mode,
                t: tt,
                f: ff,
                missing_true: miss.get(i).copied().unwrap_or(0) == 1,
                targets: vec![],
            });
        }
        out.push(nodes);
    }
    let ttree = get_i(&format!("{prefix}_treeids"));
    let tnode = get_i(&format!("{prefix}_nodeids"));
    let tidx = get_i(&format!("{prefix}_ids"));
    let tw = a
        .floats(&format!("{prefix}_weights"))
        .or_else(|| a.floats(&format!("{prefix}_weights_as_tensor")))
        .unwrap_or_default();
    if [tnode.len(), tidx.len(), tw.len()]
        .iter()
        .any(|&l| l != ttree.len())
    {
        return Err(bad("tree ensemble target attribute lengths differ"));
    }
    for k in 0..ttree.len() {
        let ti = tid
            .iter()
            .position(|&t| t == ttree[k])
            .ok_or_else(|| bad("target refers to an unknown tree"))?;
        let ni = pos(ttree[k], tnode[k])?;
        let class = usize::try_from(tidx[k]).map_err(|_| bad("negative target id"))?;
        out[ti][ni].targets.push((class, tw[k]));
    }
    Ok(out)
}

fn tree_leaf<'t>(tree: &'t [TreeNode], x: &[f64]) -> Result<&'t TreeNode> {
    let mut i = 0usize;
    for _ in 0..=tree.len() {
        let nd = tree.get(i).ok_or_else(|| bad("tree node index"))?;
        if nd.mode == 6 {
            return Ok(nd);
        }
        let v = *x.get(nd.feature).ok_or_else(|| bad("tree feature index"))?;
        let go_true = if v.is_nan() {
            nd.missing_true
        } else {
            // Thresholds are float32 in the file; compare as ONNX Runtime does (in float).
            let v = v as f32;
            let t = nd.value as f32;
            match nd.mode {
                0 => v <= t,
                1 => v < t,
                2 => v >= t,
                3 => v > t,
                4 => v == t,
                _ => v != t,
            }
        };
        i = if go_true { nd.t } else { nd.f };
    }
    Err(bad("tree has a cycle"))
}

fn as_matrix(x: &OTensor) -> Result<(usize, usize)> {
    match x.shape.len() {
        1 => Ok((1, x.shape[0])),
        2 => Ok((x.shape[0], x.shape[1])),
        _ => Err(bad("ai.onnx.ml operators need a 1-D or 2-D input")),
    }
}

fn eval_ml(op: &str, a: &A, ins: &[Option<&OTensor>]) -> Result<Vec<OTensor>> {
    let x = req(ins, 0)?;
    let f32_out = |shape: Vec<usize>, data: Vec<f64>| OTensor {
        dtype: dtype::FLOAT,
        shape,
        data: data.into_iter().map(|v| v as f32 as f64).collect(),
    };
    match op {
        "TreeEnsembleRegressor" | "TreeEnsembleClassifier" => {
            let cls = op == "TreeEnsembleClassifier";
            let trees = build_trees(a, if cls { "class" } else { "target" })?;
            let (rows, cols) = as_matrix(x)?;
            let labels: Option<Vec<i64>> = if cls {
                if a.strs("classlabels_strings").is_some() {
                    return Err(unsup("string class labels"));
                }
                Some(
                    a.ints("classlabels_int64s")
                        .ok_or_else(|| bad("no class labels"))?,
                )
            } else {
                None
            };
            let n_out = match &labels {
                Some(l) => l.len(),
                None => a.i("n_targets", 1).max(1) as usize,
            };
            let agg = a.s("aggregate_function", "SUM");
            let base = a
                .floats("base_values")
                .or_else(|| a.floats("base_values_as_tensor"));
            let max_target = trees
                .iter()
                .flatten()
                .flat_map(|n| n.targets.iter().map(|t| t.0))
                .max()
                .unwrap_or(0);
            // Binary classifiers may carry one score column.
            let binary = cls && n_out == 2 && max_target == 0
                || cls && n_out == 2 && {
                    trees
                        .iter()
                        .flatten()
                        .all(|n| n.targets.iter().all(|t| t.0 == 1))
                };
            let width = if cls {
                n_out.max(max_target + 1)
            } else {
                n_out
            };
            let mut scores = vec![0f64; rows * width];
            for r in 0..rows {
                let xr = &x.data[r * cols..(r + 1) * cols];
                let s = &mut scores[r * width..(r + 1) * width];
                let mut counts = vec![0usize; width];
                if agg == "MIN" || agg == "MAX" {
                    s.iter_mut().for_each(|v| {
                        *v = if agg == "MIN" {
                            f64::INFINITY
                        } else {
                            f64::NEG_INFINITY
                        }
                    });
                }
                for t in &trees {
                    let leaf = tree_leaf(t, xr)?;
                    for &(k, w) in &leaf.targets {
                        let slot = s.get_mut(k).ok_or_else(|| bad("target id out of range"))?;
                        *slot = match agg.as_str() {
                            "MIN" => slot.min(w),
                            "MAX" => slot.max(w),
                            _ => *slot + w,
                        };
                        counts[k] += 1;
                    }
                }
                for (k, v) in s.iter_mut().enumerate() {
                    if (agg == "MIN" || agg == "MAX") && counts[k] == 0 {
                        *v = 0.0;
                    }
                    if agg == "AVERAGE" {
                        *v /= trees.len().max(1) as f64;
                    }
                    if let Some(b) = &base {
                        *v += b.get(k).copied().unwrap_or(0.0);
                    }
                }
            }
            let pt = a.s("post_transform", "NONE");
            if !cls {
                post_transform(&pt, &mut scores, width)?;
                return Ok(vec![f32_out(vec![rows, width], scores)]);
            }
            let labels = labels.expect("classifier");
            if binary {
                // One score s per row for the positive class (ONNX Runtime's binary case).
                let mut out = Vec::with_capacity(rows * 2);
                let mut lab = Vec::with_capacity(rows);
                for r in 0..rows {
                    let s = scores[r * width + width - 1];
                    let mut pair = if pt == "NONE" { [1.0 - s, s] } else { [-s, s] };
                    if pt == "LOGISTIC" {
                        pair = [1.0 - sigmoid(s), sigmoid(s)];
                    } else if pt != "NONE" {
                        post_transform(&pt, &mut pair, 2)?;
                    }
                    lab.push(labels[(pair[1] > pair[0]) as usize] as f64);
                    out.extend_from_slice(&pair);
                }
                return Ok(vec![
                    OTensor {
                        dtype: dtype::INT64,
                        shape: vec![rows],
                        data: lab,
                    },
                    f32_out(vec![rows, 2], out),
                ]);
            }
            post_transform(&pt, &mut scores, width)?;
            let lab = (0..rows)
                .map(|r| {
                    let row = &scores[r * width..(r + 1) * width];
                    let best = (0..row.len()).fold(0, |b, j| if row[j] > row[b] { j } else { b });
                    labels.get(best).copied().unwrap_or(best as i64) as f64
                })
                .collect();
            Ok(vec![
                OTensor {
                    dtype: dtype::INT64,
                    shape: vec![rows],
                    data: lab,
                },
                f32_out(vec![rows, width], scores),
            ])
        }
        "LinearRegressor" | "LinearClassifier" => {
            let (rows, cols) = as_matrix(x)?;
            let coef = a
                .floats("coefficients")
                .ok_or_else(|| bad("no coefficients"))?;
            let inter = a.floats("intercepts").unwrap_or_default();
            let k = if op == "LinearRegressor" {
                a.i("targets", 1).max(1) as usize
            } else {
                coef.len() / cols.max(1)
            };
            if coef.len() != k * cols {
                return Err(bad("coefficient count"));
            }
            let mut s = vec![0f64; rows * k];
            for r in 0..rows {
                for j in 0..k {
                    let mut v = inter.get(j).copied().unwrap_or(0.0);
                    for c in 0..cols {
                        v += x.data[r * cols + c] * coef[j * cols + c];
                    }
                    s[r * k + j] = v;
                }
            }
            let pt = a.s("post_transform", "NONE");
            if op == "LinearRegressor" {
                post_transform(&pt, &mut s, k)?;
                return Ok(vec![f32_out(vec![rows, k], s)]);
            }
            let labels = a
                .ints("classlabels_ints")
                .ok_or_else(|| unsup("LinearClassifier without integer class labels"))?;
            if k == 1 && labels.len() == 2 {
                // Binary with one coefficient row: scores [-s, s].
                let mut out = Vec::with_capacity(rows * 2);
                let mut lab = Vec::with_capacity(rows);
                for &v in &s {
                    let mut pair = [-v, v];
                    if pt == "LOGISTIC" {
                        pair = [1.0 - sigmoid(v), sigmoid(v)];
                    } else {
                        post_transform(&pt, &mut pair, 2)?;
                    }
                    lab.push(labels[(v > 0.0) as usize] as f64);
                    out.extend_from_slice(&pair);
                }
                return Ok(vec![
                    OTensor {
                        dtype: dtype::INT64,
                        shape: vec![rows],
                        data: lab,
                    },
                    f32_out(vec![rows, 2], out),
                ]);
            }
            post_transform(&pt, &mut s, k)?;
            let lab = (0..rows)
                .map(|r| {
                    let row = &s[r * k..(r + 1) * k];
                    let best = (0..k).fold(0, |b, j| if row[j] > row[b] { j } else { b });
                    labels.get(best).copied().unwrap_or(best as i64) as f64
                })
                .collect();
            Ok(vec![
                OTensor {
                    dtype: dtype::INT64,
                    shape: vec![rows],
                    data: lab,
                },
                f32_out(vec![rows, k], s),
            ])
        }
        "Scaler" => {
            let (_, cols) = as_matrix(x)?;
            let off = a.floats("offset").unwrap_or_else(|| vec![0.0]);
            let sc = a.floats("scale").unwrap_or_else(|| vec![1.0]);
            let pick = |v: &[f64], c: usize| if v.len() == 1 { v[0] } else { v[c] };
            if (off.len() != 1 && off.len() != cols) || (sc.len() != 1 && sc.len() != cols) {
                return Err(bad("Scaler offset/scale length"));
            }
            let data = x
                .data
                .iter()
                .enumerate()
                .map(|(i, &v)| (v - pick(&off, i % cols)) * pick(&sc, i % cols))
                .collect();
            Ok(vec![f32_out(x.shape.clone(), data)])
        }
        "Normalizer" => {
            let (rows, cols) = as_matrix(x)?;
            let norm = a.s("norm", "MAX");
            let mut data = x.data.clone();
            for r in 0..rows {
                let row = &mut data[r * cols..(r + 1) * cols];
                let d = match norm.as_str() {
                    // ONNX Runtime divides by the largest value (not the largest magnitude).
                    "MAX" => row.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    "L1" => row.iter().map(|v| v.abs()).sum(),
                    "L2" => row.iter().map(|v| v * v).sum::<f64>().sqrt(),
                    other => return Err(bad(format!("Normalizer norm `{other}`"))),
                };
                if d != 0.0 && d.is_finite() {
                    row.iter_mut().for_each(|v| *v /= d);
                }
            }
            Ok(vec![f32_out(x.shape.clone(), data)])
        }
        "Binarizer" => {
            let t = a.f("threshold", 0.0);
            Ok(vec![x.with(
                x.data
                    .iter()
                    .map(|&v| if v > t { 1.0 } else { 0.0 })
                    .collect(),
            )])
        }
        "Imputer" => {
            let fill = a.floats("imputed_value_floats").unwrap_or_default();
            let rep = a.f("replaced_value_float", f64::NAN);
            let (_, cols) = as_matrix(x)?;
            let data = x
                .data
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let hit = if rep.is_nan() { v.is_nan() } else { v == rep };
                    if hit {
                        if fill.len() == 1 {
                            fill[0]
                        } else {
                            fill.get(i % cols).copied().unwrap_or(v)
                        }
                    } else {
                        v
                    }
                })
                .collect();
            Ok(vec![x.with(data)])
        }
        "ArrayFeatureExtractor" => {
            let idx = req(ins, 1)?;
            let r = x.shape.len();
            let last = *x.shape.last().ok_or_else(|| bad("scalar input"))?;
            let outer = x.len() / last.max(1);
            let mut data = Vec::with_capacity(outer * idx.len());
            for o in 0..outer {
                for &i in &idx.data {
                    let i = i as usize;
                    if i >= last {
                        return Err(bad("ArrayFeatureExtractor index"));
                    }
                    data.push(x.data[o * last + i]);
                }
            }
            let mut shape = x.shape[..r - 1].to_vec();
            shape.push(idx.len());
            if r == 1 {
                shape = vec![1, idx.len()];
            }
            Ok(vec![OTensor {
                dtype: x.dtype,
                shape,
                data,
            }])
        }
        other => Err(unsup(format!("operator `ai.onnx.ml.{other}`"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::{model_bytes, Attr, Dim, Elem, Graph};

    fn run1(g: &Graph, inputs: &[(&str, OTensor)]) -> BTreeMap<String, OTensor> {
        let bytes = model_bytes(g, &[("", 17), ("ai.onnx.ml", 3)], "test", "");
        OnnxModel::from_bytes(&bytes).unwrap().run(inputs).unwrap()
    }

    #[test]
    fn gemm_softmax_argmax_graph() {
        let mut g = Graph::new("t");
        g.inputs.push((
            "X".into(),
            Elem::Float,
            vec![Dim::Sym("N".into()), Dim::Fixed(2)],
        ));
        let w = g.constant_f32("w", &[2, 3], vec![1., 0., -1., 0., 1., 2.]);
        let b = g.constant_f32("b", &[3], vec![0.5, 0., 0.]);
        let y = g.op("Gemm", &["X", &w, &b], vec![]);
        let p = g.op("Softmax", &[&y], vec![("axis", Attr::Int(1))]);
        let k = g.op(
            "ArgMax",
            &[&p],
            vec![("axis", Attr::Int(1)), ("keepdims", Attr::Int(0))],
        );
        let p = g.op("Identity", &[&p], vec![]);
        g.rename_output(&p, "p");
        g.rename_output(&k, "k");
        g.outputs.push(("p".into(), Elem::Float, vec![]));
        g.outputs.push(("k".into(), Elem::Int64, vec![]));
        let x = OTensor::f32(vec![2, 2], &[1., 2., -3., 0.5]).unwrap();
        let out = run1(&g, &[("X", x)]);
        // rows: [1.5, 2, 3], [-2.5, 0.5, 4]
        assert_eq!(out["k"].data, vec![2.0, 2.0]);
        let p = &out["p"].data;
        let e = [1.5f64, 2.0, 3.0].map(|v| v.exp());
        let s: f64 = e.iter().sum();
        assert!((p[0] - e[0] / s).abs() < 1e-6);
        assert!((p[..3].iter().sum::<f64>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn conv_pool_and_shape_ops() {
        let mut g = Graph::new("t");
        g.inputs.push(("X".into(), Elem::Float, vec![]));
        let w = g.constant_f32("w", &[1, 1, 2, 2], vec![1., 1., 1., 1.]);
        let c = g.op(
            "Conv",
            &["X", &w],
            vec![
                ("pads", Attr::Ints(vec![1, 1, 1, 1])),
                ("strides", Attr::Ints(vec![2, 2])),
            ],
        );
        let m = g.op(
            "MaxPool",
            &["X"],
            vec![("kernel_shape", Attr::Ints(vec![2, 2]))],
        );
        let shape = g.constant_i64("s", &[2], vec![1, -1]);
        let f = g.op("Reshape", &[&m, &shape], vec![]);
        let t = g.op("Transpose", &[&f], vec![]);
        for (n, o) in [(&c, "c"), (&t, "t")] {
            g.rename_output(n, o);
            g.outputs.push((o.into(), Elem::Float, vec![]));
        }
        let x = OTensor::f32(vec![1, 1, 3, 3], &[1., 2., 3., 4., 5., 6., 7., 8., 9.]).unwrap();
        let out = run1(&g, &[("X", x)]);
        // padded 5x5 input, 2x2 ones kernel, stride 2 -> 2x2
        assert_eq!(out["c"].shape, vec![1, 1, 2, 2]);
        assert_eq!(out["c"].data, vec![1., 5., 11., 28.]);
        assert_eq!(out["t"].shape, vec![4, 1]);
        assert_eq!(out["t"].data, vec![5., 6., 8., 9.]);
    }

    #[test]
    fn tree_ensemble_and_errors() {
        let mut g = Graph::new("t");
        g.inputs.push(("X".into(), Elem::Float, vec![]));
        let y = g.op_in(
            "TreeEnsembleRegressor",
            "ai.onnx.ml",
            &["X"],
            vec![
                ("nodes_treeids", Attr::Ints(vec![0, 0, 0])),
                ("nodes_nodeids", Attr::Ints(vec![0, 1, 2])),
                ("nodes_featureids", Attr::Ints(vec![1, 0, 0])),
                ("nodes_values", Attr::Floats(vec![0.5, 0., 0.])),
                (
                    "nodes_modes",
                    Attr::Strs(vec!["BRANCH_LEQ".into(), "LEAF".into(), "LEAF".into()]),
                ),
                ("nodes_truenodeids", Attr::Ints(vec![1, 0, 0])),
                ("nodes_falsenodeids", Attr::Ints(vec![2, 0, 0])),
                ("target_treeids", Attr::Ints(vec![0, 0])),
                ("target_nodeids", Attr::Ints(vec![1, 2])),
                ("target_ids", Attr::Ints(vec![0, 0])),
                ("target_weights", Attr::Floats(vec![-1.0, 3.0])),
                ("n_targets", Attr::Int(1)),
            ],
        );
        g.rename_output(&y, "y");
        g.outputs.push(("y".into(), Elem::Float, vec![]));
        let x = OTensor::f32(vec![3, 2], &[0., 0.2, 0., 0.9, 0., f32::NAN]).unwrap();
        assert_eq!(run1(&g, &[("X", x)])["y"].data, vec![-1.0, 3.0, 3.0]);

        assert!(OnnxModel::from_bytes(b"\x0a\xff").is_err());
        let mut g = Graph::new("t");
        g.inputs.push(("X".into(), Elem::Float, vec![]));
        let y = g.op("Loop", &["X"], vec![]);
        g.rename_output(&y, "y");
        g.outputs.push(("y".into(), Elem::Float, vec![]));
        let bytes = model_bytes(&g, &[("", 17)], "test", "");
        let m = OnnxModel::from_bytes(&bytes).unwrap();
        let e = m
            .run(&[("X", OTensor::f32(vec![1], &[1.0]).unwrap())])
            .unwrap_err();
        assert!(e.to_string().contains("Loop"), "{e}");
        assert!(m.run(&[]).is_err());
    }

    #[test]
    fn broadcasting_slicing_and_reductions() {
        let a = OTensor::f32(vec![2, 1, 3], &[1., 2., 3., 4., 5., 6.]).unwrap();
        let b = OTensor::f32(vec![2, 1], &[10., 20.]).unwrap();
        let s = binary(&a, &b, dtype::FLOAT, |x, y| x + y).unwrap();
        assert_eq!(s.shape, vec![2, 2, 3]);
        assert_eq!(&s.data[..6], &[11., 12., 13., 21., 22., 23.]);
        let r = reduce(&s, Some(vec![-1]), false, "ReduceSum").unwrap();
        assert_eq!(r.shape, vec![2, 2]);
        assert_eq!(r.data, vec![36., 66., 45., 75.]);
        let x = OTensor::f32(vec![5], &[0., 1., 2., 3., 4.]).unwrap();
        let sl = slice(&x, &[-1], &[-6], None, Some(vec![-2])).unwrap();
        assert_eq!(sl.data, vec![4., 2., 0.]);
        let mm = matmul(
            &OTensor::f32(vec![2, 1, 2], &[1., 2., 3., 4.]).unwrap(),
            &OTensor::f32(vec![2], &[1., 1.]).unwrap(),
        )
        .unwrap();
        assert_eq!(mm.shape, vec![2, 1]);
        assert_eq!(mm.data, vec![3., 7.]);
        assert!((erf(0.5) - 0.520_499_877_813_046_5).abs() < 1e-12);
        assert!((erf(3.0) - 0.999_977_909_503_001_4).abs() < 1e-12);
        assert_eq!(round_even(2.5), 2.0);
        assert_eq!(round_even(-1.5), -2.0);
    }
}
