//! Runtime-dispatched SIMD kernels.
//!
//! On x86_64 with AVX2+FMA the hot kernels use 256-bit vector instructions (with the `avx512`
//! crate feature, which needs Rust 1.89, 512-bit ones where the processor has AVX-512F); on
//! aarch64 the matrix-multiply kernel uses NEON (always present there); everywhere
//! else a portable scalar implementation with 4-way unrolling is used (LLVM
//! auto-vectorises it). This is the only module in
//! DSML that contains `unsafe` code; each block is small and documented.

/// Hint the CPU to start loading the cache line holding `x` into L1, so a later read
/// does not stall. Used for gathers whose addresses are known ahead of time (e.g. the
/// rows of a tree leaf). A no-op on targets without a stable prefetch intrinsic.
#[inline(always)]
pub fn prefetch<T>(x: &T) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
        #[allow(unsafe_code)]
        // SAFETY: SSE is part of the x86_64 baseline, and a prefetch never faults or
        // changes memory; `x` is a valid reference in any case.
        unsafe {
            _mm_prefetch::<_MM_HINT_T0>((x as *const T).cast::<i8>())
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = x;
}

/// Dot product.
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "avx512")]
        if n >= 32 && avx512_available() {
            #[allow(unsafe_code)]
            // SAFETY: AVX-512F support was verified at runtime just above and both slices
            // are `n` long.
            return unsafe { avx512::dot(&a[..n], &b[..n]) };
        }
        if n >= 16 && avx2_available() {
            #[allow(unsafe_code)]
            // SAFETY: AVX2 and FMA support were verified at runtime just above and
            // both slices are at least `n` long.
            return unsafe { x86::dot_avx2(&a[..n], &b[..n]) };
        }
    }
    dot_scalar(&a[..n], &b[..n])
}

/// Squared Euclidean distance `Σ (a_i − b_i)²`.
#[inline]
pub fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "avx512")]
        if n >= 16 && avx512_available() {
            #[allow(unsafe_code)]
            // SAFETY: AVX-512F support was verified at runtime just above and both slices
            // are `n` long.
            return unsafe { avx512::sq_dist(&a[..n], &b[..n]) };
        }
        if n >= 8 && avx2_available() {
            #[allow(unsafe_code)]
            // SAFETY: AVX2 and FMA support were verified at runtime just above and
            // both slices are at least `n` long.
            return unsafe { x86::sq_dist_avx2(&a[..n], &b[..n]) };
        }
    }
    sq_dist_scalar(&a[..n], &b[..n])
}

fn sq_dist_scalar(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0f64; 4];
    let ca = a.chunks_exact(4);
    let cb = b.chunks_exact(4);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        for j in 0..4 {
            let d = x[j] - y[j];
            acc[j] += d * d;
        }
    }
    acc.iter().sum::<f64>()
        + ra.iter()
            .zip(rb)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
}

/// `y += alpha * x`.
#[inline]
pub fn axpy(alpha: f64, x: &[f64], y: &mut [f64]) {
    let n = x.len().min(y.len());
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 16 && avx2_available() {
            #[allow(unsafe_code)]
            // SAFETY: AVX2/FMA verified at runtime; slices bounded to `n`.
            unsafe {
                x86::axpy_avx2(alpha, &x[..n], &mut y[..n])
            };
            return;
        }
    }
    for (yi, xi) in y[..n].iter_mut().zip(&x[..n]) {
        *yi += alpha * xi;
    }
}

/// Register-blocked 4×8 matrix-multiply kernel on packed panels:
/// `c[r * ldc + j] += Σ_{p < kc} a[p * 4 + r] * b[p * 8 + j]` for `r < 4`, `j < 8`.
///
/// `a` is a 4-row panel of A packed column by column, and `b` is an 8-column panel of B packed
/// row by row (see `Matrix::matmul`). The 32 partial sums stay in registers for the whole
/// `kc` loop, which is what makes this much faster than repeated `axpy`.
///
/// # Panics
/// If a slice is shorter than the kernel reads or writes.
#[inline]
pub fn kernel_4x8(kc: usize, a: &[f64], b: &[f64], c: &mut [f64], ldc: usize) {
    assert!(
        a.len() >= kc * 4 && b.len() >= kc * 8,
        "kernel_4x8: panel too short"
    );
    assert!(
        ldc >= 8 && c.len() >= 3 * ldc + 8,
        "kernel_4x8: output too short"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            #[allow(unsafe_code)]
            // SAFETY: AVX2/FMA verified at runtime; the asserts above guarantee every load
            // (a[..4kc], b[..8kc]) and every load/store of c (rows 0..4 at stride ldc, 8
            // columns each) is in bounds.
            unsafe {
                x86::kernel_4x8_avx2(kc, a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), ldc)
            };
            return;
        }
    }
    let mut acc = [[0.0f64; 8]; 4];
    for p in 0..kc {
        let bp = &b[p * 8..p * 8 + 8];
        for (r, row) in acc.iter_mut().enumerate() {
            let av = a[p * 4 + r];
            for (x, bv) in row.iter_mut().zip(bp) {
                *x += av * bv;
            }
        }
    }
    for (r, row) in acc.iter().enumerate() {
        for (x, v) in c[r * ldc..r * ldc + 8].iter_mut().zip(row) {
            *x += v;
        }
    }
}

/// Rows of the [`kernel_6x8`] micro-tile.
pub const MR: usize = 6;
/// Columns of the [`kernel_6x8`] micro-tile.
pub const NR: usize = 8;

/// Register-blocked 6×8 matrix-multiply kernel on packed panels:
/// `c[r * ldc + j] += Σ_{p < kc} a[p * 6 + r] * b[p * 8 + j]` for `r < 6`, `j < 8`.
///
/// The 48 partial sums occupy 12 of the 16 AVX2 registers (24 of the 32 NEON
/// registers) for the whole `kc` loop: 1.5× the multiply-adds per load of the 4×8
/// kernel. `a` is a 6-row panel of A packed column by column and `b` an 8-column
/// panel of B packed row by row (see `Matrix::matmul`).
///
/// # Panics
/// If a slice is shorter than the kernel reads or writes.
#[inline]
pub fn kernel_6x8(kc: usize, a: &[f64], b: &[f64], c: &mut [f64], ldc: usize) {
    assert!(
        a.len() >= kc * MR && b.len() >= kc * NR,
        "kernel_6x8: panel too short"
    );
    assert!(
        ldc >= NR && c.len() >= (MR - 1) * ldc + NR,
        "kernel_6x8: output too short"
    );
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "avx512")]
        if avx512_available() {
            #[allow(unsafe_code)]
            // SAFETY: AVX-512F verified at runtime; the asserts above guarantee every load and
            // store is in bounds, as for the AVX2 kernel.
            unsafe {
                avx512::kernel_6x8(kc, a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), ldc)
            };
            return;
        }
        if avx2_available() {
            #[allow(unsafe_code)]
            // SAFETY: AVX2/FMA verified at runtime; the asserts above guarantee every load
            // (a[..6kc], b[..8kc]) and every load/store of c (rows 0..6 at stride ldc, 8
            // columns each) is in bounds.
            unsafe {
                x86::kernel_6x8_avx2(kc, a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), ldc)
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[allow(unsafe_code)]
        // SAFETY: NEON is part of the aarch64 baseline; the asserts above guarantee every
        // load (a[..6kc], b[..8kc]) and every load/store of c (rows 0..6 at stride ldc,
        // 8 columns each) is in bounds.
        unsafe {
            neon::kernel_6x8_neon(kc, a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), ldc)
        };
    }
    #[cfg(not(target_arch = "aarch64"))]
    kernel_6x8_scalar(kc, a, b, c, ldc);
}

#[cfg(not(target_arch = "aarch64"))]
fn kernel_6x8_scalar(kc: usize, a: &[f64], b: &[f64], c: &mut [f64], ldc: usize) {
    let mut acc = [[0.0f64; NR]; MR];
    for p in 0..kc {
        let bp = &b[p * NR..p * NR + NR];
        for (r, row) in acc.iter_mut().enumerate() {
            let av = a[p * MR + r];
            for (x, bv) in row.iter_mut().zip(bp) {
                *x += av * bv;
            }
        }
    }
    for (r, row) in acc.iter().enumerate() {
        for (x, v) in c[r * ldc..r * ldc + NR].iter_mut().zip(row) {
            *x += v;
        }
    }
}

/// Columns of the [`kernel_6x16_f32`] micro-tile (rows are [`MR`]).
pub const NR_F32: usize = 16;

/// Single-precision twin of [`kernel_6x8`]: a 6×16 tile,
/// `c[r * ldc + j] += Σ_{p < kc} a[p * 6 + r] * b[p * 16 + j]`. Same register budget
/// (one AVX2 register holds 8 floats), so twice the multiply-adds per instruction.
///
/// # Panics
/// If a slice is shorter than the kernel reads or writes.
#[inline]
pub fn kernel_6x16_f32(kc: usize, a: &[f32], b: &[f32], c: &mut [f32], ldc: usize) {
    assert!(
        a.len() >= kc * MR && b.len() >= kc * NR_F32,
        "kernel_6x16_f32: panel too short"
    );
    assert!(
        ldc >= NR_F32 && c.len() >= (MR - 1) * ldc + NR_F32,
        "kernel_6x16_f32: output too short"
    );
    #[cfg(target_arch = "x86_64")]
    {
        #[cfg(feature = "avx512")]
        if avx512_available() {
            #[allow(unsafe_code)]
            // SAFETY: AVX-512F verified at runtime; the asserts above guarantee every load and
            // store is in bounds, as for the AVX2 kernel.
            unsafe {
                avx512::kernel_6x16_f32(kc, a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), ldc)
            };
            return;
        }
        if avx2_available() {
            #[allow(unsafe_code)]
            // SAFETY: AVX2/FMA verified at runtime; the asserts above guarantee every load
            // (a[..6kc], b[..16kc]) and every load/store of c (rows 0..6 at stride ldc, 16
            // columns each) is in bounds.
            unsafe {
                x86::kernel_6x16_f32_avx2(kc, a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), ldc)
            };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[allow(unsafe_code)]
        // SAFETY: NEON is part of the aarch64 baseline; the asserts above guarantee every
        // load (a[..6kc], b[..16kc]) and every load/store of c (rows 0..6 at stride
        // ldc, 16 columns each) is in bounds.
        unsafe {
            neon::kernel_6x16_f32_neon(kc, a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), ldc)
        };
    }
    #[cfg(not(target_arch = "aarch64"))]
    kernel_6x16_f32_scalar(kc, a, b, c, ldc);
}

#[cfg(not(target_arch = "aarch64"))]
fn kernel_6x16_f32_scalar(kc: usize, a: &[f32], b: &[f32], c: &mut [f32], ldc: usize) {
    let mut acc = [[0.0f32; NR_F32]; MR];
    for p in 0..kc {
        let bp = &b[p * NR_F32..p * NR_F32 + NR_F32];
        for (r, row) in acc.iter_mut().enumerate() {
            let av = a[p * MR + r];
            for (x, bv) in row.iter_mut().zip(bp) {
                *x += av * bv;
            }
        }
    }
    for (r, row) in acc.iter().enumerate() {
        for (x, v) in c[r * ldc..r * ldc + NR_F32].iter_mut().zip(row) {
            *x += v;
        }
    }
}

/// Run `f` compiled for AVX2 where the processor has it.
///
/// The program is built for any x86-64 processor, so ordinary loops use 128-bit registers. A loop
/// inside `f` (and the `#[inline(always)]` functions it calls) is compiled a second time for 256-bit
/// ones. The arithmetic is the same operation by operation, so the results are bit-identical.
#[inline(always)]
pub fn vectorize<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            #[allow(unsafe_code)]
            // SAFETY: AVX2 and FMA were detected at runtime.
            return unsafe { x86::with_avx2(f) };
        }
    }
    f()
}

/// A plane rotation of rows `row` and `row + 1`: `(x, y) → (c x − s y, s x + c y)`.
#[derive(Clone, Copy, Debug)]
pub struct Rotation {
    pub row: u32,
    pub c: f64,
    pub s: f64,
}

/// Apply rotations in order to a row-major buffer with rows of `width` values.
pub fn rotate_rows(buf: &mut [f64], width: usize, rotations: &[Rotation]) {
    vectorize(|| {
        for r in rotations {
            let at = r.row as usize * width;
            let (a, b) = buf[at..at + 2 * width].split_at_mut(width);
            for (x, y) in a.iter_mut().zip(b) {
                let (p, q) = (*x, *y);
                *x = r.c * p - r.s * q;
                *y = r.s * p + r.c * q;
            }
        }
    });
}

/// Rotate two equally long vectors: `(x, y) → (c x − s y, s x + c y)`.
#[inline]
pub fn rotate_pair(x: &mut [f64], y: &mut [f64], c: f64, s: f64) {
    vectorize(|| {
        for (x, y) in x.iter_mut().zip(y) {
            let (p, q) = (*x, *y);
            *x = c * p - s * q;
            *y = s * p + c * q;
        }
    });
}

/// Sum of elements.
#[inline]
pub fn sum(a: &[f64]) -> f64 {
    let mut acc = [0.0f64; 4];
    let chunks = a.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        acc[0] += c[0];
        acc[1] += c[1];
        acc[2] += c[2];
        acc[3] += c[3];
    }
    acc.iter().sum::<f64>() + rem.iter().sum::<f64>()
}

#[inline]
fn dot_scalar(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = [0.0f64; 4];
    let ca = a.chunks_exact(4);
    let cb = b.chunks_exact(4);
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        acc[0] += x[0] * y[0];
        acc[1] += x[1] * y[1];
        acc[2] += x[2] * y[2];
        acc[3] += x[3] * y[3];
    }
    acc.iter().sum::<f64>() + ra.iter().zip(rb).map(|(x, y)| x * y).sum::<f64>()
}

/// Whether the AVX2+FMA fast path is in use on this machine.
pub fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::OnceLock;
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE
            .get_or_init(|| is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether the AVX-512 kernels are in use on this machine: only when built with the `avx512`
/// feature.
pub fn avx512_available() -> bool {
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    {
        use std::sync::OnceLock;
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| is_x86_feature_detected!("avx512f"))
    }
    #[cfg(not(all(target_arch = "x86_64", feature = "avx512")))]
    {
        false
    }
}

/// 512-bit versions of the kernels in `x86`, with the same contracts.
#[cfg(all(target_arch = "x86_64", feature = "avx512"))]
#[allow(unsafe_code)]
#[allow(clippy::incompatible_msrv)] // the feature needs a newer compiler
mod avx512 {
    use std::arch::x86_64::*;

    /// Caller guarantees AVX-512F and `a.len() == b.len()`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn dot(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len();
        let mut acc = [_mm512_setzero_pd(); 4];
        let mut i = 0;
        // SAFETY: the loads below never read past index n - 1 of either slice.
        unsafe {
            while i + 32 <= n {
                for (k, acc) in acc.iter_mut().enumerate() {
                    let x = _mm512_loadu_pd(a.as_ptr().add(i + 8 * k));
                    let y = _mm512_loadu_pd(b.as_ptr().add(i + 8 * k));
                    *acc = _mm512_fmadd_pd(x, y, *acc);
                }
                i += 32;
            }
        }
        total(acc) + super::dot_scalar(&a[i..], &b[i..])
    }

    /// Caller guarantees AVX-512F and `a.len() == b.len()`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len();
        let mut acc = [_mm512_setzero_pd(); 4];
        let mut i = 0;
        // SAFETY: the loads below never read past index n - 1 of either slice.
        unsafe {
            while i + 8 <= n {
                let x = _mm512_loadu_pd(a.as_ptr().add(i));
                let y = _mm512_loadu_pd(b.as_ptr().add(i));
                let d = _mm512_sub_pd(x, y);
                let k = i / 8 % 4;
                acc[k] = _mm512_fmadd_pd(d, d, acc[k]);
                i += 8;
            }
        }
        total(acc) + super::sq_dist_scalar(&a[i..], &b[i..])
    }

    #[target_feature(enable = "avx512f")]
    fn total(acc: [__m512d; 4]) -> f64 {
        let sum = _mm512_add_pd(_mm512_add_pd(acc[0], acc[1]), _mm512_add_pd(acc[2], acc[3]));
        let mut buf = [0.0f64; 8];
        // SAFETY: `buf` holds the eight values of a register.
        unsafe { _mm512_storeu_pd(buf.as_mut_ptr(), sum) };
        buf.iter().sum()
    }

    /// See `super::kernel_6x8`. Caller guarantees AVX-512F, `6 * kc` readable values at `a`,
    /// `8 * kc` at `b`, and rows 0..6 of 8 values at stride `ldc` at `c`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn kernel_6x8(kc: usize, a: *const f64, b: *const f64, c: *mut f64, ldc: usize) {
        // SAFETY (whole fn): bounds are guaranteed by the caller as documented above.
        unsafe {
            let mut acc = [_mm512_setzero_pd(); 6];
            for p in 0..kc {
                let bv = _mm512_loadu_pd(b.add(p * 8));
                for (r, acc) in acc.iter_mut().enumerate() {
                    *acc = _mm512_fmadd_pd(_mm512_set1_pd(*a.add(p * 6 + r)), bv, *acc);
                }
            }
            for (r, acc) in acc.into_iter().enumerate() {
                let row = c.add(r * ldc);
                _mm512_storeu_pd(row, _mm512_add_pd(_mm512_loadu_pd(row), acc));
            }
        }
    }

    /// See `super::kernel_6x16_f32`. Caller guarantees AVX-512F, `6 * kc` readable values at
    /// `a`, `16 * kc` at `b`, and rows 0..6 of 16 values at stride `ldc` at `c`.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn kernel_6x16_f32(
        kc: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
    ) {
        // SAFETY (whole fn): bounds are guaranteed by the caller as documented above.
        unsafe {
            let mut acc = [_mm512_setzero_ps(); 6];
            for p in 0..kc {
                let bv = _mm512_loadu_ps(b.add(p * 16));
                for (r, acc) in acc.iter_mut().enumerate() {
                    *acc = _mm512_fmadd_ps(_mm512_set1_ps(*a.add(p * 6 + r)), bv, *acc);
                }
            }
            for (r, acc) in acc.into_iter().enumerate() {
                let row = c.add(r * ldc);
                _mm512_storeu_ps(row, _mm512_add_ps(_mm512_loadu_ps(row), acc));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {

    use std::arch::x86_64::*;

    /// See `super::vectorize`. Caller guarantees that the processor has AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn with_avx2<R>(f: impl FnOnce() -> R) -> R {
        f()
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_avx2(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len();
        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut i = 0;
        // SAFETY (whole fn): callers guarantee a.len() == b.len() == n and the
        // loads below never read past index n - 1.
        unsafe {
            while i + 8 <= n {
                let x0 = _mm256_loadu_pd(a.as_ptr().add(i));
                let y0 = _mm256_loadu_pd(b.as_ptr().add(i));
                let x1 = _mm256_loadu_pd(a.as_ptr().add(i + 4));
                let y1 = _mm256_loadu_pd(b.as_ptr().add(i + 4));
                acc0 = _mm256_fmadd_pd(x0, y0, acc0);
                acc1 = _mm256_fmadd_pd(x1, y1, acc1);
                i += 8;
            }
            let acc = _mm256_add_pd(acc0, acc1);
            let mut buf = [0.0f64; 4];
            _mm256_storeu_pd(buf.as_mut_ptr(), acc);
            let mut s = buf.iter().sum::<f64>();
            while i < n {
                s += a[i] * b[i];
                i += 1;
            }
            s
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn sq_dist_avx2(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len();
        let mut acc = _mm256_setzero_pd();
        let mut i = 0;
        // SAFETY (whole fn): callers guarantee a.len() == b.len() == n and the
        // loads below never read past index n - 1.
        unsafe {
            while i + 4 <= n {
                let d = _mm256_sub_pd(
                    _mm256_loadu_pd(a.as_ptr().add(i)),
                    _mm256_loadu_pd(b.as_ptr().add(i)),
                );
                acc = _mm256_fmadd_pd(d, d, acc);
                i += 4;
            }
            let mut buf = [0.0f64; 4];
            _mm256_storeu_pd(buf.as_mut_ptr(), acc);
            let mut s = buf.iter().sum::<f64>();
            while i < n {
                let d = a[i] - b[i];
                s += d * d;
                i += 1;
            }
            s
        }
    }

    /// See `super::kernel_4x8`. Caller guarantees `a` has `4 * kc` readable values, `b` has
    /// `8 * kc`, and `c` has rows 0..4 of 8 values at stride `ldc`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn kernel_4x8_avx2(
        kc: usize,
        a: *const f64,
        b: *const f64,
        c: *mut f64,
        ldc: usize,
    ) {
        // SAFETY (whole fn): bounds are guaranteed by the caller as documented above.
        unsafe {
            let mut c00 = _mm256_setzero_pd();
            let mut c01 = _mm256_setzero_pd();
            let mut c10 = _mm256_setzero_pd();
            let mut c11 = _mm256_setzero_pd();
            let mut c20 = _mm256_setzero_pd();
            let mut c21 = _mm256_setzero_pd();
            let mut c30 = _mm256_setzero_pd();
            let mut c31 = _mm256_setzero_pd();
            for p in 0..kc {
                let b0 = _mm256_loadu_pd(b.add(p * 8));
                let b1 = _mm256_loadu_pd(b.add(p * 8 + 4));
                let a0 = _mm256_broadcast_sd(&*a.add(p * 4));
                c00 = _mm256_fmadd_pd(a0, b0, c00);
                c01 = _mm256_fmadd_pd(a0, b1, c01);
                let a1 = _mm256_broadcast_sd(&*a.add(p * 4 + 1));
                c10 = _mm256_fmadd_pd(a1, b0, c10);
                c11 = _mm256_fmadd_pd(a1, b1, c11);
                let a2 = _mm256_broadcast_sd(&*a.add(p * 4 + 2));
                c20 = _mm256_fmadd_pd(a2, b0, c20);
                c21 = _mm256_fmadd_pd(a2, b1, c21);
                let a3 = _mm256_broadcast_sd(&*a.add(p * 4 + 3));
                c30 = _mm256_fmadd_pd(a3, b0, c30);
                c31 = _mm256_fmadd_pd(a3, b1, c31);
            }
            for (r, (lo, hi)) in [(c00, c01), (c10, c11), (c20, c21), (c30, c31)]
                .into_iter()
                .enumerate()
            {
                let row = c.add(r * ldc);
                _mm256_storeu_pd(row, _mm256_add_pd(_mm256_loadu_pd(row), lo));
                _mm256_storeu_pd(row.add(4), _mm256_add_pd(_mm256_loadu_pd(row.add(4)), hi));
            }
        }
    }

    /// See `super::kernel_6x8`. Caller guarantees `a` has `6 * kc` readable values, `b` has
    /// `8 * kc`, and `c` has rows 0..6 of 8 values at stride `ldc`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn kernel_6x8_avx2(
        kc: usize,
        a: *const f64,
        b: *const f64,
        c: *mut f64,
        ldc: usize,
    ) {
        // SAFETY (whole fn): bounds are guaranteed by the caller as documented above.
        unsafe {
            let mut acc = [_mm256_setzero_pd(); 12];
            for p in 0..kc {
                let b0 = _mm256_loadu_pd(b.add(p * 8));
                let b1 = _mm256_loadu_pd(b.add(p * 8 + 4));
                let ap = a.add(p * 6);
                let a0 = _mm256_broadcast_sd(&*ap);
                acc[0] = _mm256_fmadd_pd(a0, b0, acc[0]);
                acc[1] = _mm256_fmadd_pd(a0, b1, acc[1]);
                let a1 = _mm256_broadcast_sd(&*ap.add(1));
                acc[2] = _mm256_fmadd_pd(a1, b0, acc[2]);
                acc[3] = _mm256_fmadd_pd(a1, b1, acc[3]);
                let a2 = _mm256_broadcast_sd(&*ap.add(2));
                acc[4] = _mm256_fmadd_pd(a2, b0, acc[4]);
                acc[5] = _mm256_fmadd_pd(a2, b1, acc[5]);
                let a3 = _mm256_broadcast_sd(&*ap.add(3));
                acc[6] = _mm256_fmadd_pd(a3, b0, acc[6]);
                acc[7] = _mm256_fmadd_pd(a3, b1, acc[7]);
                let a4 = _mm256_broadcast_sd(&*ap.add(4));
                acc[8] = _mm256_fmadd_pd(a4, b0, acc[8]);
                acc[9] = _mm256_fmadd_pd(a4, b1, acc[9]);
                let a5 = _mm256_broadcast_sd(&*ap.add(5));
                acc[10] = _mm256_fmadd_pd(a5, b0, acc[10]);
                acc[11] = _mm256_fmadd_pd(a5, b1, acc[11]);
            }
            for r in 0..6 {
                let row = c.add(r * ldc);
                _mm256_storeu_pd(row, _mm256_add_pd(_mm256_loadu_pd(row), acc[2 * r]));
                _mm256_storeu_pd(
                    row.add(4),
                    _mm256_add_pd(_mm256_loadu_pd(row.add(4)), acc[2 * r + 1]),
                );
            }
        }
    }

    /// See `super::kernel_6x16_f32`. Caller guarantees `a` has `6 * kc` readable values,
    /// `b` has `16 * kc`, and `c` has rows 0..6 of 16 values at stride `ldc`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn kernel_6x16_f32_avx2(
        kc: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
    ) {
        // SAFETY (whole fn): bounds are guaranteed by the caller as documented above.
        unsafe {
            let mut acc = [_mm256_setzero_ps(); 12];
            for p in 0..kc {
                let b0 = _mm256_loadu_ps(b.add(p * 16));
                let b1 = _mm256_loadu_ps(b.add(p * 16 + 8));
                let ap = a.add(p * 6);
                for r in 0..6 {
                    let av = _mm256_broadcast_ss(&*ap.add(r));
                    acc[2 * r] = _mm256_fmadd_ps(av, b0, acc[2 * r]);
                    acc[2 * r + 1] = _mm256_fmadd_ps(av, b1, acc[2 * r + 1]);
                }
            }
            for r in 0..6 {
                let row = c.add(r * ldc);
                _mm256_storeu_ps(row, _mm256_add_ps(_mm256_loadu_ps(row), acc[2 * r]));
                _mm256_storeu_ps(
                    row.add(8),
                    _mm256_add_ps(_mm256_loadu_ps(row.add(8)), acc[2 * r + 1]),
                );
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy_avx2(alpha: f64, x: &[f64], y: &mut [f64]) {
        let n = x.len();
        let va = _mm256_set1_pd(alpha);
        let mut i = 0;
        // SAFETY: x.len() == y.len() == n; loads/stores stay below n.
        unsafe {
            while i + 4 <= n {
                let xv = _mm256_loadu_pd(x.as_ptr().add(i));
                let yv = _mm256_loadu_pd(y.as_ptr().add(i));
                _mm256_storeu_pd(y.as_mut_ptr().add(i), _mm256_fmadd_pd(va, xv, yv));
                i += 4;
            }
        }
        while i < n {
            y[i] += alpha * x[i];
            i += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
mod neon {
    use std::arch::aarch64::*;

    /// See `super::kernel_6x8`. Caller guarantees `a` has `6 * kc` readable values, `b` has
    /// `8 * kc`, and `c` has rows 0..6 of 8 values at stride `ldc`.
    pub unsafe fn kernel_6x8_neon(
        kc: usize,
        a: *const f64,
        b: *const f64,
        c: *mut f64,
        ldc: usize,
    ) {
        // SAFETY (whole fn): bounds are guaranteed by the caller as documented above.
        unsafe {
            let mut acc = [vdupq_n_f64(0.0); 24];
            for p in 0..kc {
                let bp = b.add(p * 8);
                let bv = [
                    vld1q_f64(bp),
                    vld1q_f64(bp.add(2)),
                    vld1q_f64(bp.add(4)),
                    vld1q_f64(bp.add(6)),
                ];
                let ap = a.add(p * 6);
                for r in 0..6 {
                    let av = vdupq_n_f64(*ap.add(r));
                    for (j, bj) in bv.iter().enumerate() {
                        acc[r * 4 + j] = vfmaq_f64(acc[r * 4 + j], av, *bj);
                    }
                }
            }
            for r in 0..6 {
                let row = c.add(r * ldc);
                for j in 0..4 {
                    let dst = row.add(j * 2);
                    vst1q_f64(dst, vaddq_f64(vld1q_f64(dst), acc[r * 4 + j]));
                }
            }
        }
    }

    /// See `super::kernel_6x16_f32`. Caller guarantees `a` has `6 * kc` readable values,
    /// `b` has `16 * kc`, and `c` has rows 0..6 of 16 values at stride `ldc`.
    pub unsafe fn kernel_6x16_f32_neon(
        kc: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
    ) {
        // SAFETY (whole fn): bounds are guaranteed by the caller as documented above.
        unsafe {
            let mut acc = [vdupq_n_f32(0.0); 24];
            for p in 0..kc {
                let bp = b.add(p * 16);
                let bv = [
                    vld1q_f32(bp),
                    vld1q_f32(bp.add(4)),
                    vld1q_f32(bp.add(8)),
                    vld1q_f32(bp.add(12)),
                ];
                let ap = a.add(p * 6);
                for r in 0..6 {
                    let av = vdupq_n_f32(*ap.add(r));
                    for (j, bj) in bv.iter().enumerate() {
                        acc[r * 4 + j] = vfmaq_f32(acc[r * 4 + j], av, *bj);
                    }
                }
            }
            for r in 0..6 {
                let row = c.add(r * ldc);
                for j in 0..4 {
                    let dst = row.add(j * 4);
                    vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), acc[r * 4 + j]));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn simd_matches_scalar() {
        let a: Vec<f64> = (0..103).map(|i| i as f64 * 0.5).collect();
        let b: Vec<f64> = (0..103).map(|i| (i % 7) as f64 - 3.0).collect();
        assert!((dot(&a, &b) - dot_scalar(&a, &b)).abs() < 1e-9);
        let mut y = vec![1.0; 103];
        axpy(2.0, &a, &mut y);
        assert!((y[10] - (1.0 + 2.0 * 5.0)).abs() < 1e-12);
        assert!((sum(&a) - a.iter().sum::<f64>()).abs() < 1e-9);
        for n in [3, 8, 103] {
            let e: f64 = a[..n]
                .iter()
                .zip(&b[..n])
                .map(|(x, y)| (x - y) * (x - y))
                .sum();
            assert!((sq_dist(&a[..n], &b[..n]) - e).abs() < 1e-9 * (1.0 + e));
            assert!((sq_dist_scalar(&a[..n], &b[..n]) - e).abs() < 1e-9 * (1.0 + e));
        }
    }

    /// Set `DSML_REQUIRE_AVX512` to make sure the tests here exercise the 512-bit kernels.
    #[test]
    fn avx512_is_used_when_required() {
        if std::env::var_os("DSML_REQUIRE_AVX512").is_some() {
            assert!(avx512_available());
        }
    }

    #[test]
    fn kernel_6x8_matches_scalar() {
        for kc in [1, 37, 300] {
            let a: Vec<f64> = (0..kc * MR).map(|i| (i % 9) as f64 - 4.0).collect();
            let b: Vec<f64> = (0..kc * NR).map(|i| (i % 5) as f64 * 0.5).collect();
            let ldc = 11;
            let mut c = vec![1.0; MR * ldc];
            kernel_6x8(kc, &a, &b, &mut c, ldc);
            for r in 0..MR {
                for j in 0..NR {
                    let e: f64 = 1.0 + (0..kc).map(|p| a[p * MR + r] * b[p * NR + j]).sum::<f64>();
                    assert!((c[r * ldc + j] - e).abs() < 1e-9, "kc{kc} r{r} j{j}");
                }
                for j in NR..ldc {
                    assert_eq!(c[r * ldc + j], 1.0, "columns past 8 are untouched");
                }
            }
        }
    }

    #[test]
    fn kernel_6x16_f32_matches_scalar() {
        for kc in [1, 37, 300] {
            let a: Vec<f32> = (0..kc * MR).map(|i| (i % 9) as f32 - 4.0).collect();
            let b: Vec<f32> = (0..kc * NR_F32).map(|i| (i % 5) as f32 * 0.5).collect();
            let ldc = 19;
            let mut c = vec![1.0f32; MR * ldc];
            kernel_6x16_f32(kc, &a, &b, &mut c, ldc);
            for r in 0..MR {
                for j in 0..NR_F32 {
                    let e: f32 = 1.0
                        + (0..kc)
                            .map(|p| a[p * MR + r] * b[p * NR_F32 + j])
                            .sum::<f32>();
                    assert!(
                        (c[r * ldc + j] - e).abs() <= 1e-3 * (1.0 + e.abs()),
                        "kc{kc} r{r} j{j}"
                    );
                }
                for j in NR_F32..ldc {
                    assert_eq!(c[r * ldc + j], 1.0, "columns past 16 are untouched");
                }
            }
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    #[test]
    fn scalar_kernels_match_dispatched() {
        let kc = 23;
        let a: Vec<f64> = (0..kc * MR).map(|i| (i % 7) as f64 - 3.0).collect();
        let b: Vec<f64> = (0..kc * NR).map(|i| (i % 4) as f64).collect();
        let (mut c1, mut c2) = (vec![0.0; MR * NR], vec![0.0; MR * NR]);
        kernel_6x8(kc, &a, &b, &mut c1, NR);
        kernel_6x8_scalar(kc, &a, &b, &mut c2, NR);
        assert_eq!(c1, c2);
        let af: Vec<f32> = (0..kc * MR).map(|i| (i % 7) as f32 - 3.0).collect();
        let bf: Vec<f32> = (0..kc * NR_F32).map(|i| (i % 4) as f32).collect();
        let (mut d1, mut d2) = (vec![0.0f32; MR * NR_F32], vec![0.0f32; MR * NR_F32]);
        kernel_6x16_f32(kc, &af, &bf, &mut d1, NR_F32);
        kernel_6x16_f32_scalar(kc, &af, &bf, &mut d2, NR_F32);
        assert_eq!(d1, d2);
    }

    #[test]
    fn kernel_4x8_matches_scalar() {
        let kc = 37;
        let a: Vec<f64> = (0..kc * 4).map(|i| (i % 9) as f64 - 4.0).collect();
        let b: Vec<f64> = (0..kc * 8).map(|i| (i % 5) as f64 * 0.5).collect();
        let ldc = 11;
        let mut c = vec![1.0; 4 * ldc];
        kernel_4x8(kc, &a, &b, &mut c, ldc);
        for r in 0..4 {
            for j in 0..8 {
                let e: f64 = 1.0 + (0..kc).map(|p| a[p * 4 + r] * b[p * 8 + j]).sum::<f64>();
                assert!((c[r * ldc + j] - e).abs() < 1e-9, "r{r} j{j}");
            }
            for j in 8..ldc {
                assert_eq!(c[r * ldc + j], 1.0, "columns past 8 are untouched");
            }
        }
    }
}
