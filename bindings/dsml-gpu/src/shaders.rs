//! WGSL compute kernels.

/// Rows and columns of `C` that one workgroup of [`MATMUL`] computes.
pub const MATMUL_TILE: usize = 32;

/// Tiled `C[m×n] = A[m×k] · B[k×n]`: 32×32 tiles in workgroup memory, of which each of the 8×8
/// invocations computes a 4×4 block. Bit 0 of `flags`: `A` is stored transposed (`[k×m]`); bit 1:
/// `B` is (`[n×k]`).
pub const MATMUL: &str = r#"
struct Dims { m: u32, k: u32, n: u32, flags: u32 }
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> d: Dims;
// ta[row][k / 4] and tb[column][k / 4]
var<workgroup> ta: array<array<vec4<f32>, 8>, 32>;
var<workgroup> tb: array<array<vec4<f32>, 8>, 32>;

fn load_a(row: u32, k: u32) -> f32 {
    if (row >= d.m || k >= d.k) { return 0.0; }
    if ((d.flags & 1u) != 0u) { return a[k * d.m + row]; }
    return a[row * d.k + k];
}
fn load_b(col: u32, k: u32) -> f32 {
    if (col >= d.n || k >= d.k) { return 0.0; }
    if ((d.flags & 2u) != 0u) { return b[col * d.k + k]; }
    return b[k * d.n + col];
}

@compute @workgroup_size(8, 8)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
    let row = wg.y * 32u;
    let col = wg.x * 32u;
    let lr = l.y * 4u;
    let lc = l.x * 4u;
    var acc: array<vec4<f32>, 4>;
    let tiles = (d.k + 31u) / 32u;
    for (var t = 0u; t < tiles; t = t + 1u) {
        let k = t * 32u + l.x * 4u;
        for (var i = lr; i < lr + 4u; i = i + 1u) {
            ta[i][l.x] = vec4(load_a(row + i, k), load_a(row + i, k + 1u),
                              load_a(row + i, k + 2u), load_a(row + i, k + 3u));
            tb[i][l.x] = vec4(load_b(col + i, k), load_b(col + i, k + 1u),
                              load_b(col + i, k + 2u), load_b(col + i, k + 3u));
        }
        workgroupBarrier();
        for (var q = 0u; q < 8u; q = q + 1u) {
            let b0 = tb[lc][q];
            let b1 = tb[lc + 1u][q];
            let b2 = tb[lc + 2u][q];
            let b3 = tb[lc + 3u][q];
            for (var i = 0u; i < 4u; i = i + 1u) {
                let v = ta[lr + i][q];
                acc[i] = acc[i] + vec4(dot(v, b0), dot(v, b1), dot(v, b2), dot(v, b3));
            }
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4u; i = i + 1u) {
        for (var j = 0u; j < 4u; j = j + 1u) {
            let r = row + lr + i;
            let s = col + lc + j;
            if (r < d.m && s < d.n) { c[r * d.n + s] = acc[i][j]; }
        }
    }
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

// Training kernels (see `train.rs`). `Step` changes with every mini-batch: where the batch starts
// in the epoch's row order, and Adam's bias corrections.

/// Copy the rows of a mini-batch: `y[r] = x[order[offset + r]]`.
pub const GATHER: &str = r#"
struct P { rows: u32, cols: u32, stride: u32, pad: u32 }
struct Step { offset: u32, c1: f32, c2: f32, pad: u32 }
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> order: array<u32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
@group(0) @binding(4) var<uniform> s: Step;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.y * p.stride + g.x;
    if (i >= p.rows * p.cols) { return; }
    y[i] = x[order[s.offset + i / p.cols] * p.cols + i % p.cols];
}
"#;

/// `z += b` for every row, then ReLU if `relu` is 1.
pub const BIAS: &str = r#"
struct P { rows: u32, cols: u32, stride: u32, relu: u32 }
@group(0) @binding(0) var<storage, read_write> z: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<uniform> p: P;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.y * p.stride + g.x;
    if (i >= p.rows * p.cols) { return; }
    let v = z[i] + b[i % p.cols];
    z[i] = select(v, max(v, 0.0), p.relu == 1u);
}
"#;

/// Turn the network output `z` into the gradient of the mean loss with respect to it, and store
/// the loss of every row. `kind` 0: softmax and cross-entropy; 1: squared error.
pub const LOSS: &str = r#"
struct P { rows: u32, cols: u32, stride: u32, kind: u32 }
struct Step { offset: u32, c1: f32, c2: f32, pad: u32 }
@group(0) @binding(0) var<storage, read_write> z: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read> order: array<u32>;
@group(0) @binding(3) var<storage, read_write> loss: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@group(0) @binding(5) var<uniform> s: Step;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let r = g.y * p.stride + g.x;
    if (r >= p.rows) { return; }
    let base = r * p.cols;
    let target_value = y[order[s.offset + r]];
    let rows = f32(p.rows);
    if (p.kind == 1u) {
        let e = z[base] - target_value;
        loss[s.offset + r] = e * e;
        z[base] = 2.0 * e / rows;
        return;
    }
    var m = z[base];
    for (var j = 1u; j < p.cols; j = j + 1u) { m = max(m, z[base + j]); }
    var sum = 0.0;
    for (var j = 0u; j < p.cols; j = j + 1u) {
        let e = exp(z[base + j] - m);
        z[base + j] = e;
        sum = sum + e;
    }
    let c = u32(target_value);
    loss[s.offset + r] = -log(max(z[base + c] / sum, 1e-12));
    for (var j = 0u; j < p.cols; j = j + 1u) {
        z[base + j] = (z[base + j] / sum - select(0.0, 1.0, j == c)) / rows;
    }
}
"#;

/// Derivative of ReLU: `d = 0` where the activation `a` is not positive.
pub const RELU_GRAD: &str = r#"
struct P { len: u32, stride: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<storage, read_write> d: array<f32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<uniform> p: P;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.y * p.stride + g.x;
    if (i >= p.len) { return; }
    if (a[i] <= 0.0) { d[i] = 0.0; }
}
"#;

/// Column sums (the gradient of the bias).
pub const COLUMN_SUMS: &str = r#"
struct P { rows: u32, cols: u32, stride: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> d: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<uniform> p: P;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let j = g.y * p.stride + g.x;
    if (j >= p.cols) { return; }
    var s = 0.0;
    for (var r = 0u; r < p.rows; r = r + 1u) { s = s + d[r * p.cols + j]; }
    y[j] = s;
}
"#;

/// One Adam step on `w` with gradient `g`.
pub const ADAM: &str = r#"
struct P { len: u32, stride: u32, lr: f32, decay: f32 }
struct Step { offset: u32, c1: f32, c2: f32, pad: u32 }
@group(0) @binding(0) var<storage, read_write> w: array<f32>;
@group(0) @binding(1) var<storage, read> gr: array<f32>;
@group(0) @binding(2) var<storage, read_write> m: array<f32>;
@group(0) @binding(3) var<storage, read_write> v: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
@group(0) @binding(5) var<uniform> s: Step;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.y * p.stride + g.x;
    if (i >= p.len) { return; }
    let gi = gr[i] + p.decay * w[i];
    m[i] = 0.9 * m[i] + (1.0 - 0.9) * gi;
    v[i] = 0.999 * v[i] + (1.0 - 0.999) * gi * gi;
    w[i] = w[i] - p.lr * (m[i] / s.c1) / (sqrt(v[i] / s.c2) + 1e-8);
}
"#;
