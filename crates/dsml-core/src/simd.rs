//! Runtime-dispatched SIMD kernels.
//!
//! On x86_64 with AVX2+FMA the hot kernels use 256-bit vector instructions;
//! everywhere else (including ARM, where LLVM auto-vectorises to NEON) a portable
//! scalar implementation with 4-way unrolling is used. This is the only module in
//! DSML that contains `unsafe` code; each block is small and documented.

/// Dot product.
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if n >= 16 && avx2_available() {
            #[allow(unsafe_code)]
            // SAFETY: AVX2 and FMA support were verified at runtime just above and
            // both slices are at least `n` long.
            return unsafe { x86::dot_avx2(&a[..n], &b[..n]) };
        }
    }
    dot_scalar(&a[..n], &b[..n])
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

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    use std::arch::x86_64::*;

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
    }
}
