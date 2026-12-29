//! Detection utilities: boxes, IoU, NMS, connected components.

use crate::image::Image;

/// Axis-aligned box (x1, y1) top-left, (x2, y2) bottom-right, with score and class.
#[derive(Clone, Copy, Debug, PartialEq, dsml_derive::State)]
pub struct BBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32,
    pub class: usize,
}
impl BBox {
    pub fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        BBox {
            x1,
            y1,
            x2,
            y2,
            score: 1.0,
            class: 0,
        }
    }
    pub fn area(&self) -> f32 {
        (self.x2 - self.x1).max(0.0) * (self.y2 - self.y1).max(0.0)
    }
}

pub fn iou(a: &BBox, b: &BBox) -> f32 {
    let iw = (a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0);
    let ih = (a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0);
    let inter = iw * ih;
    let uni = a.area() + b.area() - inter;
    if uni <= 0.0 {
        0.0
    } else {
        inter / uni
    }
}

/// Greedy per-class non-maximum suppression. Returns kept indices sorted by score.
pub fn nms(boxes: &[BBox], iou_thresh: f32) -> Vec<usize> {
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    order.sort_by(|&a, &b| boxes[b].score.total_cmp(&boxes[a].score));
    // the kept boxes of every class, in groups of eight that are compared at once
    let mut kept: std::collections::HashMap<usize, Vec<BoxGroup>> = Default::default();
    order.retain(|&i| {
        let b = &boxes[i];
        let groups = kept.entry(b.class).or_default();
        if dsml_core::simd::vectorize(|| groups.iter().any(|g| g.overlaps(b, iou_thresh))) {
            return false;
        }
        match groups.last_mut() {
            Some(g) if g.len < 8 => g.push(b),
            _ => {
                let mut g = BoxGroup::default();
                g.push(b);
                groups.push(g);
            }
        }
        true
    });
    order
}

/// Up to eight boxes with their coordinates stored together.
#[derive(Default)]
struct BoxGroup {
    len: usize,
    x1: [f32; 8],
    y1: [f32; 8],
    x2: [f32; 8],
    y2: [f32; 8],
    area: [f32; 8],
}
impl BoxGroup {
    fn push(&mut self, b: &BBox) {
        let i = self.len;
        (self.x1[i], self.y1[i], self.x2[i], self.y2[i]) = (b.x1, b.y1, b.x2, b.y2);
        self.area[i] = b.area();
        self.len += 1;
    }
    /// Whether the [`iou`] of `b` with any of the boxes is not at most `threshold`.
    #[inline(always)]
    fn overlaps(&self, b: &BBox, threshold: f32) -> bool {
        let area = b.area();
        let mut hit = [false; 8];
        for (i, hit) in hit.iter_mut().enumerate() {
            let iw = (self.x2[i].min(b.x2) - self.x1[i].max(b.x1)).max(0.0);
            let ih = (self.y2[i].min(b.y2) - self.y1[i].max(b.y1)).max(0.0);
            let inter = iw * ih;
            let union = self.area[i] + area - inter;
            let iou = if union <= 0.0 { 0.0 } else { inter / union };
            *hit = iou > threshold || iou.is_nan();
        }
        hit[..self.len].contains(&true)
    }
}

/// Mean average precision at an IoU threshold over (predictions, ground truths) per image (VOC all-point AP, single class).
pub fn average_precision(preds: &[Vec<BBox>], truths: &[Vec<BBox>], iou_thresh: f32) -> f32 {
    let mut all: Vec<(f32, usize, BBox)> = preds
        .iter()
        .enumerate()
        .flat_map(|(i, p)| p.iter().map(move |b| (b.score, i, *b)))
        .collect();
    all.sort_by(|a, b| b.0.total_cmp(&a.0));
    let n_gt: usize = truths.iter().map(|t| t.len()).sum();
    if n_gt == 0 {
        return 0.0;
    }
    let mut used: Vec<Vec<bool>> = truths.iter().map(|t| vec![false; t.len()]).collect();
    let (mut tp, mut fp) = (0.0f32, 0.0f32);
    let mut pr = vec![];
    for (_, img, b) in all {
        let best = truths[img]
            .iter()
            .enumerate()
            .map(|(j, g)| (j, iou(&b, g)))
            .max_by(|a, b| a.1.total_cmp(&b.1));
        match best {
            Some((j, v)) if v >= iou_thresh && !used[img][j] => {
                used[img][j] = true;
                tp += 1.0;
            }
            _ => fp += 1.0,
        }
        pr.push((tp / n_gt as f32, tp / (tp + fp)));
    }
    // precision envelope, all-point interpolation
    let mut ap = 0.0;
    let mut prev_r = 0.0;
    for i in 0..pr.len() {
        let p_max = pr[i..].iter().map(|x| x.1).fold(0.0, f32::max);
        ap += (pr[i].0 - prev_r) * p_max;
        prev_r = pr[i].0;
    }
    ap
}

/// 4-connected component labelling of a binary image (value > 0.5). Returns (labels, count); 0 = background.
pub fn connected_components(bin: &Image) -> (Vec<usize>, usize) {
    let (w, h) = (bin.width, bin.height);
    let mut labels = vec![0usize; w * h];
    let mut next = 0;
    for start in 0..w * h {
        if labels[start] != 0 || bin.get(start % w, start / w, 0) <= 0.5 {
            continue;
        }
        next += 1;
        let mut stack = vec![start];
        labels[start] = next;
        while let Some(p) = stack.pop() {
            let (x, y) = (p % w, p / w);
            let mut nb = vec![];
            if x > 0 {
                nb.push(p - 1)
            }
            if x + 1 < w {
                nb.push(p + 1)
            }
            if y > 0 {
                nb.push(p - w)
            }
            if y + 1 < h {
                nb.push(p + w)
            }
            for q in nb {
                if labels[q] == 0 && bin.get(q % w, q / w, 0) > 0.5 {
                    labels[q] = next;
                    stack.push(q);
                }
            }
        }
    }
    (labels, next)
}

/// Bounding boxes of each labelled component.
pub fn component_boxes(labels: &[usize], width: usize, count: usize) -> Vec<BBox> {
    let mut b = vec![
        BBox {
            x1: f32::MAX,
            y1: f32::MAX,
            x2: f32::MIN,
            y2: f32::MIN,
            score: 1.0,
            class: 0
        };
        count
    ];
    for (i, &l) in labels.iter().enumerate() {
        if l > 0 {
            let (x, y) = ((i % width) as f32, (i / width) as f32);
            let bb = &mut b[l - 1];
            bb.x1 = bb.x1.min(x);
            bb.y1 = bb.y1.min(y);
            bb.x2 = bb.x2.max(x + 1.0);
            bb.y2 = bb.y2.max(y + 1.0);
        }
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn iou_nms_ap_components() {
        let a = BBox::new(0.0, 0.0, 10.0, 10.0);
        let b = BBox::new(5.0, 0.0, 15.0, 10.0);
        assert!((iou(&a, &b) - 1.0 / 3.0).abs() < 1e-6);
        let boxes = vec![
            BBox { score: 0.9, ..a },
            BBox {
                score: 0.8,
                ..BBox::new(1.0, 1.0, 11.0, 11.0)
            },
            BBox {
                score: 0.7,
                ..BBox::new(50.0, 50.0, 60.0, 60.0)
            },
        ];
        assert_eq!(nms(&boxes, 0.5), vec![0, 2]);
        let ap = average_precision(
            std::slice::from_ref(&boxes),
            &[vec![a, BBox::new(50.0, 50.0, 60.0, 60.0)]],
            0.5,
        );
        assert!(ap > 0.8 && ap <= 1.0, "{ap}");
        let img = Image::from_fn(10, 10, 1, |x, y, _| {
            if (x < 3 && y < 3) || (x > 6 && y > 6) {
                1.0
            } else {
                0.0
            }
        });
        let (l, n) = connected_components(&img);
        assert_eq!(n, 2);
        let bx = component_boxes(&l, 10, n);
        assert_eq!((bx[0].x2, bx[1].x1), (3.0, 7.0));
    }
}
