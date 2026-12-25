//! Tiled ("flash-style") attention for inference.
//!
//! Keys and values are visited in blocks of `block` positions with the online-softmax
//! recurrence (Milakov & Gimelshein 2018; Dao et al. 2022): a running maximum `m`, a running
//! normaliser `l` and an unnormalised accumulator are rescaled by `exp(m_old − m_new)` when
//! a block raises the maximum. The full score row is never materialised, so the extra memory
//! per query is `O(block + head_dim)` instead of `O(sequence length)`, and the result is
//! the same as softmax attention up to rounding.
//!
//! This is a CPU implementation of the algorithm. It does not include the GPU-specific
//! parts of FlashAttention (shared-memory tiling and kernel fusion).

/// Default number of key positions per tile.
pub const DEFAULT_BLOCK: usize = 64;

/// Strided view of one head inside row-major `[positions, row_stride]` buffers.
#[derive(Clone, Copy, Debug)]
pub struct HeadLayout {
    /// Floats between consecutive positions.
    pub row_stride: usize,
    /// Offset of this head inside a row.
    pub offset: usize,
    /// Head dimension.
    pub dim: usize,
}

/// Attention for one head with tiled online softmax.
///
/// * `q` holds `nq` query rows; query `r` sits at absolute position `q_start + r`.
/// * `k`, `v` hold `nk` key/value rows.
/// * With `causal`, query position `p` sees keys `0..=p`; otherwise all `nk` keys.
/// * The result for query `r` is written into `out` with the same layout as `q`.
#[allow(clippy::too_many_arguments)]
pub fn tiled_attention_head(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    lay: HeadLayout,
    nq: usize,
    nk: usize,
    q_start: usize,
    causal: bool,
    block: usize,
    out: &mut [f32],
) {
    let HeadLayout {
        row_stride: rs,
        offset: off,
        dim: dh,
    } = lay;
    let block = block.max(1);
    let scale = 1.0 / (dh as f32).sqrt();
    let mut acc = vec![0.0f32; dh];
    let mut s = vec![0.0f32; block];
    for r in 0..nq {
        let qv = &q[r * rs + off..r * rs + off + dh];
        let visible = if causal {
            (q_start + r + 1).min(nk)
        } else {
            nk
        };
        let (mut m, mut l) = (f32::NEG_INFINITY, 0.0f32);
        acc.iter_mut().for_each(|a| *a = 0.0);
        let mut j0 = 0;
        while j0 < visible {
            let j1 = (j0 + block).min(visible);
            let mut bm = f32::NEG_INFINITY;
            for (t, j) in (j0..j1).enumerate() {
                let kv = &k[j * rs + off..j * rs + off + dh];
                let d = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                s[t] = d;
                bm = bm.max(d);
            }
            let m_new = m.max(bm);
            let corr = (m - m_new).exp(); // 0 on the first block (m = −∞)
            l *= corr;
            acc.iter_mut().for_each(|a| *a *= corr);
            for (t, j) in (j0..j1).enumerate() {
                let p = (s[t] - m_new).exp();
                l += p;
                let vv = &v[j * rs + off..j * rs + off + dh];
                acc.iter_mut().zip(vv).for_each(|(a, b)| *a += p * b);
            }
            m = m_new;
            j0 = j1;
        }
        let o = &mut out[r * rs + off..r * rs + off + dh];
        if l > 0.0 {
            o.iter_mut().zip(&acc).for_each(|(a, b)| *a = b / l);
        } else {
            o.iter_mut().for_each(|a| *a = 0.0);
        }
    }
}

/// Multi-head attention over contiguous `[n, heads·dim]` buffers; returns `[nq, heads·dim]`.
#[allow(clippy::too_many_arguments)]
pub fn flash_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    nq: usize,
    nk: usize,
    heads: usize,
    dim: usize,
    causal: bool,
    block: usize,
) -> Vec<f32> {
    let rs = heads * dim;
    assert!(q.len() >= nq * rs && k.len() >= nk * rs && v.len() >= nk * rs);
    let mut out = vec![0.0; nq * rs];
    if rs == 0 {
        return out;
    }
    // queries are the last nq positions of the key sequence
    let q_start = nk.saturating_sub(nq);
    // every output row is independent: blocks of query rows run in parallel when the
    // problem is large enough to pay for the threads
    let rows = if nq * nk * heads >= 1 << 16 {
        16
    } else {
        nq.max(1)
    };
    dsml_core::parallel::par_chunks_mut(&mut out, rows * rs, |ci, chunk| {
        let r0 = ci * rows;
        let nr = chunk.len() / rs;
        for h in 0..heads {
            let lay = HeadLayout {
                row_stride: rs,
                offset: h * dim,
                dim,
            };
            tiled_attention_head(
                &q[r0 * rs..],
                k,
                v,
                lay,
                nr,
                nk,
                q_start + r0,
                causal,
                block,
                chunk,
            );
        }
    });
    out
}

/// Reference attention that materialises every score row (for testing).
pub fn naive_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    nq: usize,
    nk: usize,
    heads: usize,
    dim: usize,
    causal: bool,
) -> Vec<f32> {
    let rs = heads * dim;
    let q_start = nk.saturating_sub(nq);
    let mut out = vec![0.0; nq * rs];
    for h in 0..heads {
        for r in 0..nq {
            let vis = if causal {
                (q_start + r + 1).min(nk)
            } else {
                nk
            };
            let qv = &q[r * rs + h * dim..r * rs + (h + 1) * dim];
            let sc: Vec<f32> = (0..vis)
                .map(|j| {
                    let kv = &k[j * rs + h * dim..j * rs + (h + 1) * dim];
                    qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() / (dim as f32).sqrt()
                })
                .collect();
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
            let z: f32 = e.iter().sum();
            for (j, w) in e.iter().enumerate() {
                for t in 0..dim {
                    out[r * rs + h * dim + t] += w / z * v[j * rs + h * dim + t];
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsml_core::Rng;

    fn rand(n: usize, rng: &mut Rng) -> Vec<f32> {
        (0..n).map(|_| rng.normal() as f32 * 2.0).collect()
    }

    #[test]
    fn matches_naive_for_all_block_sizes() {
        let mut rng = Rng::new(3);
        let (heads, dim) = (3, 8);
        for &(nq, nk) in &[(1, 1), (1, 37), (5, 37), (37, 37), (4, 130)] {
            let q = rand(nq * heads * dim, &mut rng);
            let k = rand(nk * heads * dim, &mut rng);
            let v = rand(nk * heads * dim, &mut rng);
            for causal in [true, false] {
                let want = naive_attention(&q, &k, &v, nq, nk, heads, dim, causal);
                for block in [1, 3, 16, 64, 1000] {
                    let got = flash_attention(&q, &k, &v, nq, nk, heads, dim, causal, block);
                    let err = want
                        .iter()
                        .zip(&got)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f32::max);
                    assert!(err < 1e-4, "nq={nq} nk={nk} block={block} err={err}");
                }
            }
        }
    }

    #[test]
    fn stable_with_huge_scores() {
        // naive exp() without max-subtraction would overflow here
        let (q, k) = (vec![300.0f32; 4], vec![300.0f32; 8]);
        let v = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let out = flash_attention(&q, &k, &v, 1, 2, 1, 4, false, 1);
        assert!(out.iter().all(|x| x.is_finite()));
        assert!((out[0] - 3.0).abs() < 1e-4);
    }
}
