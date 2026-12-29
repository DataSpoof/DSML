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

use dsml_core::matrix::{sgemm_view, View};
use dsml_core::simd::vectorize;
use dsml_core::vmath::{self, dot_f32, sum_slice};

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
    /// Queries handled together, so that scores and results are matrix products.
    const ROWS: usize = 16;
    let block = block.max(1);
    let scale = 1.0 / (dh as f32).sqrt();
    let mut acc = vec![0.0f32; ROWS * dh];
    let mut scores = vec![0.0f32; ROWS * block];
    if dh == 0 {
        return;
    }
    for r0 in (0..nq).step_by(ROWS) {
        let rows = ROWS.min(nq - r0);
        let visible = |r: usize| match causal {
            true => (q_start + r0 + r + 1).min(nk),
            false => nk,
        };
        let (mut m, mut l) = ([f32::NEG_INFINITY; ROWS], [0.0f32; ROWS]);
        acc.fill(0.0);
        // the last query of the group sees the most keys
        for j0 in (0..visible(rows - 1)).step_by(block) {
            let len = block.min(visible(rows - 1) - j0);
            let (kb, vb) = (&k[j0 * rs + off..], &v[j0 * rs + off..]);
            let s = &mut scores[..rows * len];
            if rows < 4 {
                // decoding one token at a time: not worth packing the keys
                vectorize(|| {
                    for (r, s) in s.chunks_mut(len).enumerate() {
                        let qv = &q[(r0 + r) * rs + off..][..dh];
                        for (j, s) in s.iter_mut().enumerate() {
                            *s = dot_f32(qv, &kb[j * rs..j * rs + dh]);
                        }
                    }
                });
            } else {
                s.fill(0.0);
                let qv = View::rows(&q[r0 * rs + off..], rs);
                sgemm_view(qv, View::transposed(kb, rs), s, len, (rows, dh, len));
            }
            vectorize(|| {
                for (r, s) in s.chunks_mut(len).enumerate() {
                    let (seen, hidden) = s.split_at_mut(visible(r).saturating_sub(j0).min(len));
                    hidden.fill(0.0);
                    if seen.is_empty() {
                        continue;
                    }
                    seen.iter_mut().for_each(|v| *v *= scale);
                    let m_new = seen.iter().fold(m[r], |a, v| a.max(*v));
                    let corr = vmath::exp(m[r] - m_new); // 0 on the first block (m = −∞)
                    let acc = &mut acc[r * dh..(r + 1) * dh];
                    acc.iter_mut().for_each(|a| *a *= corr);
                    seen.iter_mut().for_each(|v| *v = vmath::exp(*v - m_new));
                    l[r] = l[r] * corr + sum_slice(seen);
                    m[r] = m_new;
                    if rows < 4 {
                        for (j, w) in seen.iter().enumerate() {
                            let vv = &vb[j * rs..j * rs + dh];
                            acc.iter_mut().zip(vv).for_each(|(a, b)| *a += w * b);
                        }
                    }
                }
            });
            if rows >= 4 {
                let s = View::rows(s, len);
                sgemm_view(s, View::rows(vb, rs), &mut acc, dh, (rows, len, dh));
            }
        }
        for r in 0..rows {
            let o = &mut out[(r0 + r) * rs + off..][..dh];
            if l[r] > 0.0 {
                let acc = &acc[r * dh..(r + 1) * dh];
                o.iter_mut().zip(acc).for_each(|(a, b)| *a = b / l[r]);
            } else {
                o.fill(0.0);
            }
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
