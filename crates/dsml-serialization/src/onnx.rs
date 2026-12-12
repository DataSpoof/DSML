//! ONNX model writing: a hand-written protobuf encoder plus a small graph builder, std-only.
//!
//! This module knows only the ONNX protobuf schema (`onnx.proto3`: ModelProto, GraphProto,
//! NodeProto, AttributeProto, TensorProto, ValueInfoProto). Converting DSML models into graphs
//! lives in the `dsml` crate (`dsml::onnx::export_onnx`). A minimal protobuf *reader*
//! ([`decode_fields`]) is included so tests can inspect what was written.

use dsml_core::{DsmlError, Result};

// ---------------------------------------------------------------- protobuf wire format

fn varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn key(out: &mut Vec<u8>, field: u32, wire: u8) {
    varint(out, ((field as u64) << 3) | wire as u64);
}

fn put_int(out: &mut Vec<u8>, field: u32, v: i64) {
    key(out, field, 0);
    varint(out, v as u64);
}

fn put_bytes(out: &mut Vec<u8>, field: u32, b: &[u8]) {
    key(out, field, 2);
    varint(out, b.len() as u64);
    out.extend_from_slice(b);
}

fn put_str(out: &mut Vec<u8>, field: u32, s: &str) {
    put_bytes(out, field, s.as_bytes());
}

fn put_f32(out: &mut Vec<u8>, field: u32, v: f32) {
    key(out, field, 5);
    out.extend_from_slice(&v.to_le_bytes());
}

/// A decoded protobuf field: (field number, value).
#[derive(Clone, Debug, PartialEq)]
pub enum PbValue {
    Varint(u64),
    Fixed64(u64),
    Bytes(Vec<u8>),
    Fixed32(u32),
}

/// Decode one level of protobuf fields (for tests and inspection).
pub fn decode_fields(mut b: &[u8]) -> Result<Vec<(u32, PbValue)>> {
    let bad = || DsmlError::serialization("malformed protobuf");
    let read_varint = |b: &mut &[u8]| -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let (&x, rest) = b.split_first().ok_or_else(bad)?;
            *b = rest;
            v |= ((x & 0x7F) as u64) << shift;
            if x & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(bad())
    };
    let mut out = vec![];
    while !b.is_empty() {
        let k = read_varint(&mut b)?;
        let (field, wire) = ((k >> 3) as u32, (k & 7) as u8);
        let v = match wire {
            0 => PbValue::Varint(read_varint(&mut b)?),
            1 => {
                let (x, rest) = (b.get(..8).ok_or_else(bad)?, &b[8..]);
                let v = u64::from_le_bytes(x.try_into().expect("8"));
                b = rest;
                PbValue::Fixed64(v)
            }
            2 => {
                let n = read_varint(&mut b)? as usize;
                let x = b.get(..n).ok_or_else(bad)?.to_vec();
                b = &b[n..];
                PbValue::Bytes(x)
            }
            5 => {
                let x = b.get(..4).ok_or_else(bad)?;
                let v = u32::from_le_bytes(x.try_into().expect("4"));
                b = &b[4..];
                PbValue::Fixed32(v)
            }
            _ => return Err(bad()),
        };
        out.push((field, v));
    }
    Ok(out)
}

// ---------------------------------------------------------------- graph model

/// Node attribute values.
#[derive(Clone, Debug)]
pub enum Attr {
    Float(f32),
    Int(i64),
    Str(String),
    Floats(Vec<f32>),
    Ints(Vec<i64>),
    Strs(Vec<String>),
}

/// One operator invocation.
#[derive(Clone, Debug)]
pub struct Node {
    pub op_type: String,
    pub domain: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: Vec<(String, Attr)>,
}

/// ONNX tensor element types used by DSML exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    Float = 1,
    Int64 = 7,
}

/// A dimension: fixed size or symbolic (for example the batch dimension `"N"`).
#[derive(Clone, Debug)]
pub enum Dim {
    Fixed(i64),
    Sym(String),
}

/// Constant tensor (initializer).
#[derive(Clone, Debug)]
pub enum TensorData {
    Float(Vec<f32>),
    Int64(Vec<i64>),
}

/// An ONNX graph under construction. Names produced by [`Graph::fresh`] are unique.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    pub name: String,
    pub nodes: Vec<Node>,
    pub initializers: Vec<(String, Vec<i64>, TensorData)>,
    pub inputs: Vec<(String, Elem, Vec<Dim>)>,
    pub outputs: Vec<(String, Elem, Vec<Dim>)>,
    counter: usize,
}

impl Graph {
    pub fn new(name: &str) -> Self {
        Graph {
            name: name.into(),
            ..Default::default()
        }
    }
    /// A fresh tensor name with the given prefix.
    pub fn fresh(&mut self, prefix: &str) -> String {
        self.counter += 1;
        format!("{prefix}_{}", self.counter)
    }
    /// Add a float constant and return its name.
    pub fn constant_f32(&mut self, prefix: &str, dims: &[i64], data: Vec<f32>) -> String {
        let n = self.fresh(prefix);
        self.initializers
            .push((n.clone(), dims.to_vec(), TensorData::Float(data)));
        n
    }
    /// Add an int64 constant and return its name.
    pub fn constant_i64(&mut self, prefix: &str, dims: &[i64], data: Vec<i64>) -> String {
        let n = self.fresh(prefix);
        self.initializers
            .push((n.clone(), dims.to_vec(), TensorData::Int64(data)));
        n
    }
    /// Append a standard-domain node with one output; returns the output name.
    pub fn op(&mut self, op_type: &str, inputs: &[&str], attrs: Vec<(&str, Attr)>) -> String {
        self.op_in(op_type, "", inputs, attrs)
    }
    /// Append a node in a given domain (for example `ai.onnx.ml`) with one output.
    pub fn op_in(
        &mut self,
        op_type: &str,
        domain: &str,
        inputs: &[&str],
        attrs: Vec<(&str, Attr)>,
    ) -> String {
        let out = self.fresh(&op_type.to_lowercase());
        self.nodes.push(Node {
            op_type: op_type.into(),
            domain: domain.into(),
            inputs: inputs.iter().map(|s| s.to_string()).collect(),
            outputs: vec![out.clone()],
            attrs: attrs.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        });
        out
    }
    /// Append a node with explicit output names.
    pub fn op_multi(
        &mut self,
        op_type: &str,
        domain: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: Vec<(&str, Attr)>,
    ) {
        self.nodes.push(Node {
            op_type: op_type.into(),
            domain: domain.into(),
            inputs: inputs.iter().map(|s| s.to_string()).collect(),
            outputs: outputs.iter().map(|s| s.to_string()).collect(),
            attrs: attrs.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        });
    }
    /// Rename the output of the most recent node that produced `from`.
    pub fn rename_output(&mut self, from: &str, to: &str) {
        for n in self.nodes.iter_mut().rev() {
            for o in n.outputs.iter_mut() {
                if o == from {
                    *o = to.to_string();
                    return;
                }
            }
        }
    }
}

fn value_info(name: &str, elem: Elem, dims: &[Dim]) -> Vec<u8> {
    let mut shape = vec![];
    for d in dims {
        let mut dim = vec![];
        match d {
            Dim::Fixed(v) => put_int(&mut dim, 1, *v),
            Dim::Sym(s) => put_str(&mut dim, 2, s),
        }
        put_bytes(&mut shape, 1, &dim);
    }
    let mut tensor_type = vec![];
    put_int(&mut tensor_type, 1, elem as i64);
    put_bytes(&mut tensor_type, 2, &shape);
    let mut type_proto = vec![];
    put_bytes(&mut type_proto, 1, &tensor_type);
    let mut vi = vec![];
    put_str(&mut vi, 1, name);
    put_bytes(&mut vi, 2, &type_proto);
    vi
}

fn tensor_proto(name: &str, dims: &[i64], data: &TensorData) -> Vec<u8> {
    let mut t = vec![];
    for &d in dims {
        put_int(&mut t, 1, d);
    }
    let (elem, raw): (Elem, Vec<u8>) = match data {
        TensorData::Float(v) => (
            Elem::Float,
            v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ),
        TensorData::Int64(v) => (
            Elem::Int64,
            v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ),
    };
    put_int(&mut t, 2, elem as i64);
    put_str(&mut t, 8, name);
    put_bytes(&mut t, 9, &raw);
    t
}

fn attribute(name: &str, a: &Attr) -> Vec<u8> {
    let mut o = vec![];
    put_str(&mut o, 1, name);
    match a {
        Attr::Float(v) => {
            put_f32(&mut o, 2, *v);
            put_int(&mut o, 20, 1);
        }
        Attr::Int(v) => {
            put_int(&mut o, 3, *v);
            put_int(&mut o, 20, 2);
        }
        Attr::Str(s) => {
            put_str(&mut o, 4, s);
            put_int(&mut o, 20, 3);
        }
        Attr::Floats(v) => {
            let packed: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            put_bytes(&mut o, 7, &packed);
            put_int(&mut o, 20, 6);
        }
        Attr::Ints(v) => {
            let mut packed = vec![];
            for &x in v {
                varint(&mut packed, x as u64);
            }
            put_bytes(&mut o, 8, &packed);
            put_int(&mut o, 20, 7);
        }
        Attr::Strs(v) => {
            for s in v {
                put_str(&mut o, 9, s);
            }
            put_int(&mut o, 20, 8);
        }
    }
    o
}

/// Serialise a graph as an ONNX `ModelProto`.
///
/// `opsets` lists (domain, version) pairs, for example `[("", 17), ("ai.onnx.ml", 3)]`.
pub fn model_bytes(
    g: &Graph,
    opsets: &[(&str, i64)],
    producer_version: &str,
    doc: &str,
) -> Vec<u8> {
    let mut graph = vec![];
    for n in &g.nodes {
        let mut node = vec![];
        for i in &n.inputs {
            put_str(&mut node, 1, i);
        }
        for o in &n.outputs {
            put_str(&mut node, 2, o);
        }
        put_str(&mut node, 4, &n.op_type);
        for (k, v) in &n.attrs {
            put_bytes(&mut node, 5, &attribute(k, v));
        }
        if !n.domain.is_empty() {
            put_str(&mut node, 7, &n.domain);
        }
        put_bytes(&mut graph, 1, &node);
    }
    put_str(&mut graph, 2, &g.name);
    for (name, dims, data) in &g.initializers {
        put_bytes(&mut graph, 5, &tensor_proto(name, dims, data));
    }
    for (name, e, dims) in &g.inputs {
        put_bytes(&mut graph, 11, &value_info(name, *e, dims));
    }
    for (name, e, dims) in &g.outputs {
        put_bytes(&mut graph, 12, &value_info(name, *e, dims));
    }
    let mut m = vec![];
    put_int(&mut m, 1, 8); // IR version 8 (ONNX 1.10+)
    put_str(&mut m, 2, "dsml");
    put_str(&mut m, 3, producer_version);
    if !doc.is_empty() {
        put_str(&mut m, 6, doc);
    }
    put_bytes(&mut m, 7, &graph);
    for (domain, v) in opsets {
        let mut os = vec![];
        if !domain.is_empty() {
            put_str(&mut os, 1, domain);
        }
        put_int(&mut os, 2, *v);
        put_bytes(&mut m, 8, &os);
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_decodable_model_proto() {
        let mut g = Graph::new("g");
        g.inputs.push((
            "X".into(),
            Elem::Float,
            vec![Dim::Sym("N".into()), Dim::Fixed(2)],
        ));
        let w = g.constant_f32("W", &[2, 1], vec![1.5, -2.0]);
        let y = g.op("MatMul", &["X", &w], vec![]);
        g.rename_output(&y, "Y");
        g.outputs.push((
            "Y".into(),
            Elem::Float,
            vec![Dim::Sym("N".into()), Dim::Fixed(1)],
        ));
        let bytes = model_bytes(&g, &[("", 17)], "0.1", "");
        let top = decode_fields(&bytes).unwrap();
        assert_eq!(top[0], (1, PbValue::Varint(8)));
        let graph = top.iter().find(|(f, _)| *f == 7).unwrap();
        let PbValue::Bytes(gb) = &graph.1 else {
            panic!()
        };
        let gf = decode_fields(gb).unwrap();
        assert_eq!(gf.iter().filter(|(f, _)| *f == 1).count(), 1); // one node
        assert_eq!(gf.iter().filter(|(f, _)| *f == 5).count(), 1); // one initializer
        let PbValue::Bytes(nb) = &gf.iter().find(|(f, _)| *f == 1).unwrap().1 else {
            panic!()
        };
        let nf = decode_fields(nb).unwrap();
        assert!(nf.contains(&(4, PbValue::Bytes(b"MatMul".to_vec()))));
        assert!(nf.contains(&(2, PbValue::Bytes(b"Y".to_vec()))));
    }

    #[test]
    fn decoder_rejects_truncation() {
        assert!(decode_fields(&[0x0A, 0x05, 1, 2]).is_err());
    }
}
