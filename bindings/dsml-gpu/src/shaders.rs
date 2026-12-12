//! WGSL compute kernels.

/// Tiled `C[m×n] = A[m×k] · B[k×n]`, 16×16 tiles in workgroup memory.
pub const MATMUL: &str = r#"
struct Dims { m: u32, k: u32, n: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> d: Dims;
var<workgroup> ta: array<array<f32, 16>, 16>;
var<workgroup> tb: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let row = wg.y * 16u + l.y;
    let col = wg.x * 16u + l.x;
    var acc = 0.0;
    let tiles = (d.k + 15u) / 16u;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let ak = t * 16u + l.x;
        let bk = t * 16u + l.y;
        var av = 0.0;
        if (row < d.m && ak < d.k) { av = a[row * d.k + ak]; }
        var bv = 0.0;
        if (bk < d.k && col < d.n) { bv = b[bk * d.n + col]; }
        ta[l.y][l.x] = av;
        tb[l.y][l.x] = bv;
        workgroupBarrier();
        for (var i = 0u; i < 16u; i = i + 1u) {
            acc = acc + ta[l.y][i] * tb[i][l.x];
        }
        workgroupBarrier();
    }
    if (row < d.m && col < d.n) { c[row * d.n + col] = acc; }
}
"#;

/// Element-wise unary op selected by `p.op`: 0 relu, 1 sigmoid, 2 tanh, 3 exp, 4 neg.
pub const UNARY: &str = r#"
struct P { len: u32, op: u32, stride: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: P;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.y * p.stride + g.x;
    if (i >= p.len) { return; }
    let v = x[i];
    var r = v;
    switch p.op {
        case 0u: { r = max(v, 0.0); }
        case 1u: { r = 1.0 / (1.0 + exp(-v)); }
        case 2u: { r = tanh(v); }
        case 3u: { r = exp(v); }
        default: { r = -v; }
    }
    y[i] = r;
}
"#;

/// Element-wise binary op on equal-length buffers: 0 add, 1 sub, 2 mul, 3 div.
pub const BINARY: &str = r#"
struct P { len: u32, op: u32, stride: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: P;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.y * p.stride + g.x;
    if (i >= p.len) { return; }
    let u = a[i];
    let v = b[i];
    var r = u + v;
    switch p.op {
        case 1u: { r = u - v; }
        case 2u: { r = u * v; }
        case 3u: { r = u / v; }
        default: {}
    }
    y[i] = r;
}
"#;

/// Numerically stable softmax over each row of a `rows×cols` matrix, one thread per row.
pub const SOFTMAX_ROWS: &str = r#"
struct P { rows: u32, cols: u32, stride: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: P;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let r = g.y * p.stride + g.x;
    if (r >= p.rows) { return; }
    let base = r * p.cols;
    var m = x[base];
    for (var j = 1u; j < p.cols; j = j + 1u) { m = max(m, x[base + j]); }
    var s = 0.0;
    for (var j = 0u; j < p.cols; j = j + 1u) {
        let e = exp(x[base + j] - m);
        y[base + j] = e;
        s = s + e;
    }
    for (var j = 0u; j < p.cols; j = j + 1u) { y[base + j] = y[base + j] / s; }
}
"#;

/// Fused scaled-dot-product attention in the FlashAttention style: each workgroup handles 16
/// query rows of one head, streams K and V through workgroup memory in tiles of 16 keys, and
/// keeps a running max / sum / output per row (online softmax), so the `T × S` score matrix is
/// never stored. Head dimension up to 128. With `causal`, query `i` sees keys
/// `0 ..= i + (S − T)` (the usual alignment when K/V include a cache of earlier tokens).
pub const ATTENTION: &str = r#"
struct P { t: u32, s: u32, d: u32, causal: u32, scale: f32, pad0: u32, pad1: u32, pad2: u32 }
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> o: array<f32>;
@group(0) @binding(4) var<uniform> p: P;

const TILE: u32 = 16u;
const MAXD: u32 = 128u;
var<workgroup> ks: array<f32, 2048>;
var<workgroup> vs: array<f32, 2048>;

@compute @workgroup_size(16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let head = wg.y;
    let row = wg.x * TILE + l.x;
    let valid = row < p.t;
    var qv: array<f32, 128>;
    var acc: array<f32, 128>;
    if (valid) {
        for (var i = 0u; i < p.d; i = i + 1u) {
            qv[i] = q[(head * p.t + row) * p.d + i] * p.scale;
            acc[i] = 0.0;
        }
    }
    var m = -3.0e38;
    var lsum = 0.0;
    let ntiles = (p.s + TILE - 1u) / TILE;
    // last key this row may attend to (causal)
    var last = p.s;
    if (p.causal == 1u) { last = min(p.s, row + (p.s - p.t) + 1u); }
    for (var tile = 0u; tile < ntiles; tile = tile + 1u) {
        let kbase = tile * TILE;
        let kr = kbase + l.x;
        if (kr < p.s) {
            for (var i = 0u; i < p.d; i = i + 1u) {
                ks[l.x * MAXD + i] = k[(head * p.s + kr) * p.d + i];
                vs[l.x * MAXD + i] = v[(head * p.s + kr) * p.d + i];
            }
        }
        workgroupBarrier();
        if (valid) {
            for (var j = 0u; j < TILE; j = j + 1u) {
                let kj = kbase + j;
                if (kj >= last) { break; }
                var sc = 0.0;
                for (var i = 0u; i < p.d; i = i + 1u) { sc = sc + qv[i] * ks[j * MAXD + i]; }
                let mn = max(m, sc);
                let corr = exp(m - mn);
                let e = exp(sc - mn);
                lsum = lsum * corr + e;
                for (var i = 0u; i < p.d; i = i + 1u) {
                    acc[i] = acc[i] * corr + e * vs[j * MAXD + i];
                }
                m = mn;
            }
        }
        workgroupBarrier();
    }
    if (valid) {
        for (var i = 0u; i < p.d; i = i + 1u) {
            var r = 0.0;
            if (lsum > 0.0) { r = acc[i] / lsum; }
            o[(head * p.t + row) * p.d + i] = r;
        }
    }
}
"#;
