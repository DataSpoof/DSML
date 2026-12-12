//! Randomised data augmentation.

use crate::image::Image;
use dsml_core::Rng;

/// Composable augmentation policy.
#[derive(Clone, Debug, dsml_derive::State)]
pub struct Augment {
    pub hflip_p: f32,
    pub vflip_p: f32,
    /// Maximum rotation in degrees (uniform in ±max).
    pub max_rotate: f32,
    /// Random crop to this fraction of each side, then resized back.
    pub crop_scale: f32,
    pub brightness: f32,
    pub contrast: f32,
    pub noise_std: f32,
    /// Square cutout side as a fraction of width (0 disables).
    pub cutout: f32,
}
impl Default for Augment {
    fn default() -> Self {
        Augment {
            hflip_p: 0.5,
            vflip_p: 0.0,
            max_rotate: 10.0,
            crop_scale: 0.9,
            brightness: 0.1,
            contrast: 0.1,
            noise_std: 0.0,
            cutout: 0.0,
        }
    }
}
impl Augment {
    pub fn apply(&self, img: &Image, rng: &mut Rng) -> Image {
        let mut out = img.clone();
        if (rng.next_f64() as f32) < self.hflip_p {
            out = out.flip_horizontal();
        }
        if (rng.next_f64() as f32) < self.vflip_p {
            out = out.flip_vertical();
        }
        if self.max_rotate > 0.0 {
            out = out.rotate(rng.uniform(-self.max_rotate as f64, self.max_rotate as f64) as f32);
        }
        if self.crop_scale < 1.0 {
            let (w, h) = (
                ((out.width as f32) * self.crop_scale) as usize,
                ((out.height as f32) * self.crop_scale) as usize,
            );
            if w > 0 && h > 0 {
                let x = rng.gen_range(out.width - w + 1);
                let y = rng.gen_range(out.height - h + 1);
                if let Ok(c) = out.crop(x, y, w, h) {
                    out = c.resize(img.width, img.height);
                }
            }
        }
        let b = rng.uniform(-self.brightness as f64, self.brightness as f64) as f32;
        let c = 1.0 + rng.uniform(-self.contrast as f64, self.contrast as f64) as f32;
        let mean = out.data.iter().sum::<f32>() / out.data.len().max(1) as f32;
        for v in out.data.iter_mut() {
            *v =
                ((*v - mean) * c + mean + b + self.noise_std * rng.normal() as f32).clamp(0.0, 1.0);
        }
        if self.cutout > 0.0 {
            let s = ((out.width as f32) * self.cutout) as usize;
            if s > 0 && s <= out.width && s <= out.height {
                let (x0, y0) = (
                    rng.gen_range(out.width - s + 1),
                    rng.gen_range(out.height - s + 1),
                );
                for y in y0..y0 + s {
                    for x in x0..x0 + s {
                        for ch in 0..out.channels {
                            out.set(x, y, ch, 0.0);
                        }
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn augment_preserves_shape_and_range() {
        let img = Image::from_fn(16, 16, 3, |x, y, _| ((x * y) % 7) as f32 / 7.0);
        let aug = Augment {
            noise_std: 0.05,
            cutout: 0.25,
            ..Default::default()
        };
        let mut rng = Rng::new(0);
        for _ in 0..10 {
            let o = aug.apply(&img, &mut rng);
            assert_eq!((o.width, o.height, o.channels), (16, 16, 3));
            assert!(o.data.iter().all(|v| (0.0..=1.0).contains(v)));
        }
    }
}
