//! Fast Fourier transforms of power-of-two length on separate arrays of real and imaginary parts:
//! radix-4 Stockham passes with tabulated twiddle factors. Long transforms are split into
//! many short ones that fit the cache and run on all cores.

use crate::parallel::{default_threads, in_worker, par_chunks_mut};
use crate::simd::vectorize;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

/// Transforms of at least this length are split.
const SPLIT: usize = 1 << 16;
/// Columns of a split transform that are copied together, to use whole cache lines.
const COLUMNS: usize = 16;

/// Twiddle factors `w^p, w^2p, w^3p` of one radix-4 pass, `w = exp(−2πi / length)`.
struct Pass {
    w: [Vec<f64>; 6],
}

/// Tables for the transforms of one length.
pub struct Fft {
    n: usize,
    passes: Vec<Pass>,
}

/// `exp(−2πi k / n)`.
fn root(k: usize, n: usize) -> (f64, f64) {
    let angle = -2.0 * PI * (k % n) as f64 / n as f64;
    (angle.cos(), angle.sin())
}

impl Fft {
    /// The tables for length `n`, computed once per process.
    ///
    /// # Panics
    /// If `n` is not a power of two.
    pub fn new(n: usize) -> Arc<Fft> {
        assert!(n.is_power_of_two(), "FFT length must be a power of two");
        static PLANS: OnceLock<Mutex<Vec<Option<Arc<Fft>>>>> = OnceLock::new();
        // split transforms only need the tables of their parts
        let build = || {
            let mut passes = Vec::new();
            let mut len = n;
            while len >= 4 && n < SPLIT {
                let mut w: [Vec<f64>; 6] = Default::default();
                for p in 0..len / 4 {
                    for k in 0..3 {
                        let (re, im) = root((k + 1) * p, len);
                        w[2 * k].push(re);
                        w[2 * k + 1].push(im);
                    }
                }
                passes.push(Pass { w });
                len /= 4;
            }
            Arc::new(Fft { n, passes })
        };
        let mut plans = PLANS
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let at = n.trailing_zeros() as usize;
        if plans.len() <= at {
            plans.resize(at + 1, None);
        }
        Arc::clone(plans[at].get_or_insert_with(build))
    }

    /// Forward transform `X[k] = Σ x[j] exp(−2πi jk / n)` in place. Swapping the two arguments gives
    /// the inverse transform without the factor `1/n`.
    ///
    /// # Panics
    /// If a slice does not have the length of the transform.
    pub fn forward(&self, re: &mut [f64], im: &mut [f64]) {
        assert!(re.len() == self.n && im.len() == self.n, "FFT length");
        if self.n >= SPLIT {
            return self.split(re, im);
        }
        let mut scratch = vec![0.0; 2 * self.n];
        self.forward_with(re, im, &mut scratch);
    }

    /// [`Fft::forward`] with scratch space of twice the length, for many short transforms.
    pub fn forward_with(&self, re: &mut [f64], im: &mut [f64], scratch: &mut [f64]) {
        let n = self.n;
        assert!(re.len() == n && im.len() == n, "FFT length");
        if n >= SPLIT {
            return self.split(re, im);
        }
        let (sre, sim) = scratch[..2 * n].split_at_mut(n);
        vectorize(|| {
            let mut from = (&mut *re, &mut *im);
            let mut to = (&mut *sre, &mut *sim);
            let mut stride = 1;
            for pass in &self.passes {
                if stride == 1 {
                    first_pass(pass, (from.0, from.1), (to.0, to.1));
                } else {
                    radix4(pass, stride, (from.0, from.1), (to.0, to.1));
                }
                std::mem::swap(&mut from, &mut to);
                stride *= 4;
            }
            if stride < n {
                // one radix-2 pass is left
                for (x, y) in [(&*from.0, &mut *to.0), (&*from.1, &mut *to.1)] {
                    let (a, b) = x.split_at(stride);
                    let (sum, diff) = y.split_at_mut(stride);
                    for i in 0..stride {
                        sum[i] = a[i] + b[i];
                        diff[i] = a[i] - b[i];
                    }
                }
                std::mem::swap(&mut from, &mut to);
            }
        });
        let passes = self.passes.len() + usize::from(n.trailing_zeros() % 2 == 1);
        if passes % 2 == 1 {
            re.copy_from_slice(sre);
            im.copy_from_slice(sim);
        }
    }

    /// Transform a long signal, seen as an `n1 × n2` matrix: its columns, a multiplication by
    /// twiddle factors, then its rows.
    fn split(&self, re: &mut [f64], im: &mut [f64]) {
        let n = self.n;
        let n1 = 1usize << (n.trailing_zeros() / 2);
        let n2 = n / n1;
        // exp(−2πi k / n) = coarse[k / FINE] · fine[k % FINE]
        const FINE: usize = 1 << 10;
        let fine: Vec<_> = (0..FINE).map(|k| root(k, n)).collect();
        let coarse: Vec<_> = (0..n / FINE).map(|k| root(k * FINE, n)).collect();
        let columns = Fft::new(n1);
        let rows = Fft::new(n2);
        // interleaved, so that each part of the work owns one slice: a[j2][k1] as (re, im)
        let mut a = vec![[0.0f64; 2]; n];
        let (xr, xi) = (&*re, &*im);
        transforms(
            &columns,
            &mut a,
            n2,
            |j1, j2| [xr[j1 * n2 + j2], xi[j1 * n2 + j2]],
            |k1, j2, v| {
                let k = k1 * j2 % n;
                let ((a, b), (c, d)) = (coarse[k / FINE], fine[k % FINE]);
                let (wr, wi) = (a * c - b * d, a * d + b * c);
                [v[0] * wr - v[1] * wi, v[0] * wi + v[1] * wr]
            },
        );
        // b[k1][k2]
        let mut b = vec![[0.0f64; 2]; n];
        transforms(&rows, &mut b, n1, |j2, k1| a[j2 * n1 + k1], |_, _, v| v);
        // X[k1 + n1 k2]
        drop(a);
        for (out, part) in [(re, 0), (im, 1)] {
            let block = n1 * COLUMNS;
            chunks(out, block, |c, out| {
                for k1 in 0..n1 {
                    for (r, row) in out.chunks_exact_mut(n1).enumerate() {
                        row[k1] = b[k1 * n2 + c * COLUMNS + r][part];
                    }
                }
            });
        }
    }
}

/// [`par_chunks_mut`], or a plain loop on a worker thread.
fn chunks<T: Send>(data: &mut [T], len: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    if in_worker() || default_threads() == 1 {
        data.chunks_mut(len).enumerate().for_each(|(i, c)| f(i, c));
    } else {
        par_chunks_mut(data, len, f);
    }
}

/// `count` transforms. Number `c` reads `input(j, c)`; `out[c][k]` becomes `finish(k, c, X[k])`.
fn transforms(
    fft: &Fft,
    out: &mut [[f64; 2]],
    count: usize,
    input: impl Fn(usize, usize) -> [f64; 2] + Sync,
    finish: impl Fn(usize, usize, [f64; 2]) -> [f64; 2] + Sync,
) {
    let n = fft.n;
    debug_assert_eq!(out.len(), n * count);
    chunks(out, n * COLUMNS, |block, out| {
        let (mut re, mut im) = (vec![0.0; n * COLUMNS], vec![0.0; n * COLUMNS]);
        let mut scratch = vec![0.0; 2 * n];
        let first = block * COLUMNS;
        let here = out.len() / n;
        for j in 0..n {
            for c in 0..here {
                [re[c * n + j], im[c * n + j]] = input(j, first + c);
            }
        }
        for (c, out) in out.chunks_exact_mut(n).enumerate() {
            let (re, im) = (&mut re[c * n..(c + 1) * n], &mut im[c * n..(c + 1) * n]);
            fft.forward_with(re, im, &mut scratch);
            for (k, o) in out.iter_mut().enumerate() {
                *o = finish(k, first + c, [re[k], im[k]]);
            }
        }
    });
}

type Input<'a> = (&'a [f64], &'a [f64]);
type Output<'a> = (&'a mut [f64], &'a mut [f64]);

/// The first pass, where the results for one `p` are neighbours: four `p` at a time.
#[inline(always)]
fn first_pass(pass: &Pass, x: Input, y: Output) {
    const L: usize = 4;
    let m = x.0.len() / 4;
    if m < L {
        return radix4(pass, 1, x, y);
    }
    let get = |v: &[f64], i: usize| -> [f64; L] { [v[i], v[i + 1], v[i + 2], v[i + 3]] };
    for p in (0..m).step_by(L) {
        let v = |k: usize| (get(x.0, p + k * m), get(x.1, p + k * m));
        let (a, b, c, d) = (v(0), v(1), v(2), v(3));
        let mut o = [[0.0f64; L]; 8];
        let w = [0, 1, 2, 3, 4, 5].map(|k| get(&pass.w[k], p));
        for l in 0..L {
            let (sr, si) = (a.0[l] + c.0[l], a.1[l] + c.1[l]);
            let (dr, di) = (a.0[l] - c.0[l], a.1[l] - c.1[l]);
            let (tr, ti) = (b.0[l] + d.0[l], b.1[l] + d.1[l]);
            let (ur, ui) = (b.0[l] - d.0[l], b.1[l] - d.1[l]);
            o[0][l] = sr + tr;
            o[1][l] = si + ti;
            let (r, i) = (dr + ui, di - ur);
            o[2][l] = r * w[0][l] - i * w[1][l];
            o[3][l] = r * w[1][l] + i * w[0][l];
            let (r, i) = (sr - tr, si - ti);
            o[4][l] = r * w[2][l] - i * w[3][l];
            o[5][l] = r * w[3][l] + i * w[2][l];
            let (r, i) = (dr - ui, di + ur);
            o[6][l] = r * w[4][l] - i * w[5][l];
            o[7][l] = r * w[5][l] + i * w[4][l];
        }
        let (yr, yi) = (&mut y.0[4 * p..4 * p + 16], &mut y.1[4 * p..4 * p + 16]);
        for l in 0..L {
            for k in 0..4 {
                yr[4 * l + k] = o[2 * k][l];
                yi[4 * l + k] = o[2 * k + 1][l];
            }
        }
    }
}

/// One radix-4 pass over `stride` interleaved transforms.
#[inline(always)]
fn radix4(pass: &Pass, stride: usize, x: Input, y: Output) {
    let s = stride;
    let quarter = x.0.len() / 4;
    for (p, (yr, yi)) in
        y.0.chunks_exact_mut(4 * s)
            .zip(y.1.chunks_exact_mut(4 * s))
            .enumerate()
    {
        let w = [0, 1, 2, 3, 4, 5].map(|k| pass.w[k][p]);
        let at = |k: usize| k * quarter + p * s..k * quarter + (p + 1) * s;
        let (ar, br, cr, dr) = (&x.0[at(0)], &x.0[at(1)], &x.0[at(2)], &x.0[at(3)]);
        let (ai, bi, ci, di) = (&x.1[at(0)], &x.1[at(1)], &x.1[at(2)], &x.1[at(3)]);
        let (y0r, rest) = yr.split_at_mut(s);
        let (y1r, rest) = rest.split_at_mut(s);
        let (y2r, y3r) = rest.split_at_mut(s);
        let (y0i, rest) = yi.split_at_mut(s);
        let (y1i, rest) = rest.split_at_mut(s);
        let (y2i, y3i) = rest.split_at_mut(s);
        for q in 0..s {
            let (sr, si) = (ar[q] + cr[q], ai[q] + ci[q]);
            let (er, ei) = (ar[q] - cr[q], ai[q] - ci[q]);
            let (tr, ti) = (br[q] + dr[q], bi[q] + di[q]);
            let (ur, ui) = (br[q] - dr[q], bi[q] - di[q]);
            y0r[q] = sr + tr;
            y0i[q] = si + ti;
            let (r, i) = (er + ui, ei - ur);
            y1r[q] = r * w[0] - i * w[1];
            y1i[q] = r * w[1] + i * w[0];
            let (r, i) = (sr - tr, si - ti);
            y2r[q] = r * w[2] - i * w[3];
            y2i[q] = r * w[3] + i * w[2];
            let (r, i) = (er - ui, ei + ur);
            y3r[q] = r * w[4] - i * w[5];
            y3i[q] = r * w[5] + i * w[4];
        }
    }
}

/// Transforms of real signals of one even power-of-two length `n`, by a complex transform of
/// length `n / 2`.
pub struct RealFft {
    half: Arc<Fft>,
    /// `exp(−2πi k / n)` for `k ≤ n / 4`.
    w: Vec<(f64, f64)>,
}

impl RealFft {
    /// # Panics
    /// If `n` is not a power of two or is less than 2.
    pub fn new(n: usize) -> RealFft {
        assert!(n >= 2, "real FFT length must be at least 2");
        let w = (0..=n / 4).map(|k| root(k, n)).collect();
        RealFft {
            half: Fft::new(n / 2),
            w,
        }
    }
    /// The first `n / 2 + 1` values of the spectrum of `x`, as (real, imaginary) parts in `re` and
    /// `im`, which must have that length. `scratch` holds at least `n` values.
    pub fn forward(
        &self,
        x: impl Fn(usize) -> f64,
        re: &mut [f64],
        im: &mut [f64],
        scratch: &mut [f64],
    ) {
        let h = self.half.n;
        assert!(re.len() == h + 1 && im.len() == h + 1, "real FFT length");
        for k in 0..h {
            re[k] = x(2 * k);
            im[k] = x(2 * k + 1);
        }
        self.half.forward_with(&mut re[..h], &mut im[..h], scratch);
        (re[h], im[h]) = (re[0] - im[0], 0.0);
        (re[0], im[0]) = (re[0] + im[0], 0.0);
        // the spectra of the even and odd samples, combined for k and h − k together
        for k in 1..=h / 2 {
            let j = h - k;
            let (er, ei) = (0.5 * (re[k] + re[j]), 0.5 * (im[k] - im[j]));
            let (or, oi) = (0.5 * (im[k] + im[j]), 0.5 * (re[j] - re[k]));
            let (wr, wi) = self.w[k];
            let (tr, ti) = (or * wr - oi * wi, or * wi + oi * wr);
            (re[k], im[k]) = (er + tr, ei + ti);
            (re[j], im[j]) = (er - tr, ti - ei);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(n: usize) -> (Vec<f64>, Vec<f64>) {
        let mut rng = crate::Rng::new(n as u64);
        let mut v = || (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect::<Vec<f64>>();
        (v(), v())
    }

    #[test]
    fn matches_the_definition_and_inverts() {
        for log2 in 0..=17 {
            let n = 1usize << log2;
            let (re, im) = signal(n);
            let (mut fr, mut fi) = (re.clone(), im.clone());
            let fft = Fft::new(n);
            fft.forward(&mut fr, &mut fi);
            for k in [0, 1, 2, 3, n / 3, n / 2, n - 1]
                .into_iter()
                .filter(|&k| k < n)
            {
                let (mut a, mut b) = (0.0, 0.0);
                for j in 0..n {
                    let (c, s) = root(j * k % n, n);
                    a += re[j] * c - im[j] * s;
                    b += re[j] * s + im[j] * c;
                }
                let tol = 1e-12 * n as f64;
                assert!(
                    (fr[k] - a).abs() < tol && (fi[k] - b).abs() < tol,
                    "n {n} k {k}"
                );
            }
            fft.forward(&mut fi, &mut fr);
            for j in 0..n {
                assert!((fr[j] / n as f64 - re[j]).abs() < 1e-13);
                assert!((fi[j] / n as f64 - im[j]).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn real_signals_match_complex_ones() {
        for n in [2usize, 4, 8, 32, 512, 1 << 17] {
            let (x, _) = signal(n);
            let (mut fr, mut fi) = (x.clone(), vec![0.0; n]);
            Fft::new(n).forward(&mut fr, &mut fi);
            let (mut re, mut im) = (vec![0.0; n / 2 + 1], vec![0.0; n / 2 + 1]);
            RealFft::new(n).forward(|i| x[i], &mut re, &mut im, &mut vec![0.0; n]);
            for k in 0..=n / 2 {
                assert!((re[k] - fr[k]).abs() < 1e-11 && (im[k] - fi[k]).abs() < 1e-11);
            }
        }
    }
}
