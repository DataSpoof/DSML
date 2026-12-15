//! Filtering, gradients and thresholding.

use crate::image::Image;

/// 2-D correlation of every channel with a k×k kernel (edge replication).
pub fn convolve(img: &Image, kernel: &[f32], k: usize) -> Image {
    let r = (k / 2) as isize;
    Image::from_fn(img.width, img.height, img.channels, |x, y, c| {
        let mut s = 0.0;
        for j in 0..k {
            for i in 0..k {
                s += kernel[j * k + i]
                    * img.get_clamped(x as isize + i as isize - r, y as isize + j as isize - r, c);
            }
        }
        s
    })
}

pub fn gaussian_kernel(sigma: f32) -> (Vec<f32>, usize) {
    let r = (3.0 * sigma).ceil().max(1.0) as usize;
    let k = 2 * r + 1;
    let mut v = vec![0.0; k * k];
    for j in 0..k {
        for i in 0..k {
            let (dx, dy) = (i as f32 - r as f32, j as f32 - r as f32);
            v[j * k + i] = (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
        }
    }
    let s: f32 = v.iter().sum();
    v.iter_mut().for_each(|a| *a /= s);
    (v, k)
}

pub fn gaussian_blur(img: &Image, sigma: f32) -> Image {
    let (k, n) = gaussian_kernel(sigma);
    convolve(img, &k, n)
}

/// Sobel gradients of a grayscale image: (gx, gy, magnitude).
pub fn sobel(gray: &Image) -> (Image, Image, Image) {
    let g = gray.to_grayscale();
    let gx = convolve(&g, &[-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0], 3);
    let gy = convolve(&g, &[-1.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0], 3);
    let mag = Image::from_fn(g.width, g.height, 1, |x, y, _| {
        gx.get(x, y, 0).hypot(gy.get(x, y, 0))
    });
    (gx, gy, mag)
}

/// Otsu's threshold on a grayscale image in `[0, 1]` (256 bins).
pub fn otsu_threshold(gray: &Image) -> f32 {
    let mut hist = [0usize; 256];
    for v in &gray.data {
        hist[(v.clamp(0.0, 1.0) * 255.0) as usize] += 1;
    }
    let total = gray.data.len() as f64;
    let sum_all: f64 = (0..256).map(|i| i as f64 * hist[i] as f64).sum();
    let (mut wb, mut sb, mut best, mut thr) = (0.0, 0.0, -1.0, 0);
    for t in 0..256 {
        wb += hist[t] as f64;
        if wb == 0.0 {
            continue;
        }
        let wf = total - wb;
        if wf == 0.0 {
            break;
        }
        sb += t as f64 * hist[t] as f64;
        let (mb, mf) = (sb / wb, (sum_all - sb) / wf);
        let between = wb * wf * (mb - mf).powi(2);
        if between > best {
            best = between;
            thr = t;
        }
    }
    (thr as f32 + 0.5) / 255.0
}

pub fn threshold(gray: &Image, t: f32) -> Image {
    Image::from_fn(gray.width, gray.height, 1, |x, y, _| {
        if gray.get(x, y, 0) > t {
            1.0
        } else {
            0.0
        }
    })
}

/// Global histogram equalisation of a grayscale image.
pub fn equalize_histogram(gray: &Image) -> Image {
    let mut hist = [0usize; 256];
    for v in &gray.data {
        hist[(v.clamp(0.0, 1.0) * 255.0) as usize] += 1;
    }
    let mut cdf = [0usize; 256];
    let mut acc = 0;
    for i in 0..256 {
        acc += hist[i];
        cdf[i] = acc;
    }
    let cmin = cdf.iter().copied().find(|&c| c > 0).unwrap_or(0);
    let n = gray.data.len();
    let denom = (n - cmin).max(1) as f32;
    Image::from_fn(gray.width, gray.height, 1, |x, y, _| {
        let b = (gray.get(x, y, 0).clamp(0.0, 1.0) * 255.0) as usize;
        (cdf[b] - cmin) as f32 / denom
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn filters() {
        let step = Image::from_fn(10, 10, 1, |x, _, _| if x >= 5 { 1.0 } else { 0.0 });
        let (gx, gy, mag) = sobel(&step);
        assert!(gx.get(5, 5, 0) > 1.0 && gy.get(5, 5, 0).abs() < 1e-6 && mag.get(0, 5, 0) == 0.0);
        let blurred = gaussian_blur(&step, 1.0);
        assert!(blurred.get(4, 5, 0) > 0.1 && blurred.get(4, 5, 0) < 0.5);
        let bimodal = Image::from_fn(20, 1, 1, |x, _, _| if x < 10 { 0.2 } else { 0.8 });
        let t = otsu_threshold(&bimodal);
        assert!(t > 0.2 && t < 0.8);
        assert_eq!(threshold(&bimodal, t).data.iter().sum::<f32>(), 10.0);
        let dark = Image::from_fn(16, 1, 1, |x, _, _| x as f32 / 64.0);
        let eq = equalize_histogram(&dark);
        assert!(eq.data.iter().cloned().fold(0.0, f32::max) > 0.99);
    }
}
