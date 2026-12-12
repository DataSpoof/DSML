//! Hand-crafted image features.

use crate::filter::{gaussian_blur, sobel};
use crate::image::Image;

/// Histogram of oriented gradients (Dalal & Triggs 2005): unsigned orientations,
/// `cell`×`cell` pixel cells, 2×2-cell blocks with L2-Hys normalisation.
pub fn hog(img: &Image, cell: usize, bins: usize) -> Vec<f32> {
    let (gx, gy, _) = sobel(&img.to_grayscale());
    let (cw, ch) = (img.width / cell.max(1), img.height / cell.max(1));
    let mut hist = vec![0.0f32; cw * ch * bins];
    for y in 0..ch * cell {
        for x in 0..cw * cell {
            let (dx, dy) = (gx.get(x, y, 0), gy.get(x, y, 0));
            let mag = dx.hypot(dy);
            let mut ang = dy.atan2(dx).to_degrees();
            if ang < 0.0 {
                ang += 180.0;
            }
            let pos = ang / 180.0 * bins as f32 - 0.5;
            let b0 = pos.floor();
            let f = pos - b0;
            let i0 = (b0 as isize).rem_euclid(bins as isize) as usize;
            let i1 = (i0 + 1) % bins;
            let base = ((y / cell) * cw + x / cell) * bins;
            hist[base + i0] += mag * (1.0 - f);
            hist[base + i1] += mag * f;
        }
    }
    let mut out = vec![];
    for by in 0..ch.saturating_sub(1) {
        for bx in 0..cw.saturating_sub(1) {
            let mut block = vec![];
            for (oy, ox) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let b = ((by + oy) * cw + bx + ox) * bins;
                block.extend_from_slice(&hist[b..b + bins]);
            }
            let l2 = |v: &[f32]| v.iter().map(|a| a * a).sum::<f32>().sqrt() + 1e-6;
            let n = l2(&block);
            block.iter_mut().for_each(|v| *v = (*v / n).min(0.2));
            let n = l2(&block);
            block.iter_mut().for_each(|v| *v /= n);
            out.extend(block);
        }
    }
    out
}

/// Harris corner response; returns corner (x, y, response) after 3×3 non-max suppression above `rel_thresh`·max.
pub fn harris_corners(
    img: &Image,
    k: f32,
    sigma: f32,
    rel_thresh: f32,
) -> Vec<(usize, usize, f32)> {
    let (gx, gy, _) = sobel(&img.to_grayscale());
    let (w, h) = (gx.width, gx.height);
    let prod = |f: &dyn Fn(f32, f32) -> f32| {
        Image::from_fn(w, h, 1, |x, y, _| f(gx.get(x, y, 0), gy.get(x, y, 0)))
    };
    let ixx = gaussian_blur(&prod(&|a, _| a * a), sigma);
    let iyy = gaussian_blur(&prod(&|_, b| b * b), sigma);
    let ixy = gaussian_blur(&prod(&|a, b| a * b), sigma);
    let r = Image::from_fn(w, h, 1, |x, y, _| {
        let (a, b, c) = (ixx.get(x, y, 0), iyy.get(x, y, 0), ixy.get(x, y, 0));
        a * b - c * c - k * (a + b).powi(2)
    });
    let maxr = r.data.iter().cloned().fold(f32::MIN, f32::max);
    let mut out = vec![];
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let v = r.get(x, y, 0);
            if v <= rel_thresh * maxr {
                continue;
            }
            let is_max = (-1..=1).all(|dy: isize| {
                (-1..=1).all(|dx: isize| {
                    (dx == 0 && dy == 0)
                        || r.get((x as isize + dx) as usize, (y as isize + dy) as usize, 0) < v
                })
            });
            if is_max {
                out.push((x, y, v));
            }
        }
    }
    out.sort_by(|a, b| b.2.total_cmp(&a.2));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hog_and_harris() {
        let sq = Image::from_fn(32, 32, 1, |x, y, _| {
            if (8..24).contains(&x) && (8..24).contains(&y) {
                1.0
            } else {
                0.0
            }
        });
        let h = hog(&sq, 8, 9);
        assert_eq!(h.len(), 3 * 3 * 4 * 9);
        assert!(h.iter().all(|v| v.is_finite()));
        let c = harris_corners(&sq, 0.05, 1.0, 0.1);
        assert!(c.len() >= 4, "{c:?}");
        for &(x, y, _) in c.iter().take(4) {
            let near = |a: usize, t: usize| (a as isize - t as isize).abs() <= 2;
            assert!(
                (near(x, 8) || near(x, 23)) && (near(y, 8) || near(y, 23)),
                "({x},{y})"
            );
        }
    }
}
