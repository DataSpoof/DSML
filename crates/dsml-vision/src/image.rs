//! Image container, codecs and geometric/colour transforms.

use dsml_core::{DsmlError, Result};

/// Row-major H × W × C image with `f32` samples (nominally in [0, 1]).
#[derive(Clone, Debug, PartialEq, dsml_derive::State)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub data: Vec<f32>,
}

/// Maximum pixel count accepted by decoders (guards against decompression-bomb style headers).
pub const MAX_PIXELS: usize = 100_000_000;

impl Image {
    pub fn new(width: usize, height: usize, channels: usize) -> Self {
        Image {
            width,
            height,
            channels,
            data: vec![0.0; width * height * channels],
        }
    }
    pub fn from_data(width: usize, height: usize, channels: usize, data: Vec<f32>) -> Result<Self> {
        if data.len() != width * height * channels {
            return Err(DsmlError::shape(
                "image data",
                format!("{}", width * height * channels),
                format!("{}", data.len()),
            ));
        }
        Ok(Image {
            width,
            height,
            channels,
            data,
        })
    }
    pub fn from_fn<F: FnMut(usize, usize, usize) -> f32>(
        width: usize,
        height: usize,
        channels: usize,
        mut f: F,
    ) -> Self {
        let mut img = Self::new(width, height, channels);
        for y in 0..height {
            for x in 0..width {
                for c in 0..channels {
                    img.data[(y * width + x) * channels + c] = f(x, y, c);
                }
            }
        }
        img
    }
    #[inline]
    pub fn get(&self, x: usize, y: usize, c: usize) -> f32 {
        self.data[(y * self.width + x) * self.channels + c]
    }
    #[inline]
    pub fn set(&mut self, x: usize, y: usize, c: usize, v: f32) {
        self.data[(y * self.width + x) * self.channels + c] = v;
    }
    /// Clamped access (edge replication).
    pub fn get_clamped(&self, x: isize, y: isize, c: usize) -> f32 {
        let xx = x.clamp(0, self.width as isize - 1) as usize;
        let yy = y.clamp(0, self.height as isize - 1) as usize;
        self.get(xx, yy, c)
    }
    /// Bilinear sample at fractional coordinates.
    pub fn sample(&self, x: f32, y: f32, c: usize) -> f32 {
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let (x0, y0) = (x0 as isize, y0 as isize);
        let a = self.get_clamped(x0, y0, c);
        let b = self.get_clamped(x0 + 1, y0, c);
        let cc = self.get_clamped(x0, y0 + 1, c);
        let d = self.get_clamped(x0 + 1, y0 + 1, c);
        a * (1.0 - fx) * (1.0 - fy) + b * fx * (1.0 - fy) + cc * (1.0 - fx) * fy + d * fx * fy
    }
    pub fn resize(&self, w: usize, h: usize) -> Image {
        let sx = self.width as f32 / w.max(1) as f32;
        let sy = self.height as f32 / h.max(1) as f32;
        Image::from_fn(w, h, self.channels, |x, y, c| {
            self.sample((x as f32 + 0.5) * sx - 0.5, (y as f32 + 0.5) * sy - 0.5, c)
        })
    }
    pub fn crop(&self, x: usize, y: usize, w: usize, h: usize) -> Result<Image> {
        if x + w > self.width || y + h > self.height {
            return Err(DsmlError::invalid("crop rectangle outside image"));
        }
        Ok(Image::from_fn(w, h, self.channels, |i, j, c| {
            self.get(x + i, y + j, c)
        }))
    }
    pub fn flip_horizontal(&self) -> Image {
        Image::from_fn(self.width, self.height, self.channels, |x, y, c| {
            self.get(self.width - 1 - x, y, c)
        })
    }
    pub fn flip_vertical(&self) -> Image {
        Image::from_fn(self.width, self.height, self.channels, |x, y, c| {
            self.get(x, self.height - 1 - y, c)
        })
    }
    /// Rotate 90° clockwise.
    pub fn rotate90(&self) -> Image {
        Image::from_fn(self.height, self.width, self.channels, |x, y, c| {
            self.get(y, self.height - 1 - x, c)
        })
    }
    /// Rotate by `deg` about the centre (bilinear, edge replication), same canvas size.
    pub fn rotate(&self, deg: f32) -> Image {
        let (s, co) = deg.to_radians().sin_cos();
        let (cx, cy) = (
            (self.width as f32 - 1.0) / 2.0,
            (self.height as f32 - 1.0) / 2.0,
        );
        Image::from_fn(self.width, self.height, self.channels, |x, y, c| {
            let (dx, dy) = (x as f32 - cx, y as f32 - cy);
            self.sample(co * dx + s * dy + cx, -s * dx + co * dy + cy, c)
        })
    }
    /// ITU-R BT.601 luma.
    pub fn to_grayscale(&self) -> Image {
        if self.channels == 1 {
            return self.clone();
        }
        Image::from_fn(self.width, self.height, 1, |x, y, _| {
            0.299 * self.get(x, y, 0)
                + 0.587 * self.get(x, y, 1.min(self.channels - 1))
                + 0.114 * self.get(x, y, 2.min(self.channels - 1))
        })
    }
    /// Per-channel (v - mean) / std.
    pub fn normalize(&self, mean: &[f32], std: &[f32]) -> Image {
        Image::from_fn(self.width, self.height, self.channels, |x, y, c| {
            (self.get(x, y, c) - mean[c % mean.len()]) / std[c % std.len()].max(1e-8)
        })
    }
    /// CHW layout (for CNN input).
    pub fn to_chw(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.data.len());
        for c in 0..self.channels {
            for y in 0..self.height {
                for x in 0..self.width {
                    out.push(self.get(x, y, c));
                }
            }
        }
        out
    }

    /// Decode binary or ASCII PPM/PGM (P2, P3, P5, P6), maxval ≤ 65535.
    pub fn decode_pnm(bytes: &[u8]) -> Result<Image> {
        let bad = |m: &str| DsmlError::invalid(format!("invalid PNM: {m}"));
        let mut pos = 0;
        let token = |pos: &mut usize| -> Result<String> {
            loop {
                while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
                    *pos += 1;
                }
                if *pos < bytes.len() && bytes[*pos] == b'#' {
                    while *pos < bytes.len() && bytes[*pos] != b'\n' {
                        *pos += 1;
                    }
                    continue;
                }
                break;
            }
            let s = *pos;
            while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && *pos - s < 16 {
                *pos += 1;
            }
            if s == *pos {
                return Err(bad("unexpected end of header"));
            }
            Ok(String::from_utf8_lossy(&bytes[s..*pos]).into_owned())
        };
        let magic = token(&mut pos)?;
        let channels = match magic.as_str() {
            "P2" | "P5" => 1,
            "P3" | "P6" => 3,
            _ => return Err(bad("unsupported magic (expected P2/P3/P5/P6)")),
        };
        let num = |s: String| s.parse::<usize>().map_err(|_| bad("bad number"));
        let w = num(token(&mut pos)?)?;
        let h = num(token(&mut pos)?)?;
        let maxv = num(token(&mut pos)?)?;
        if w == 0 || h == 0 || maxv == 0 || maxv > 65535 {
            return Err(bad("bad dimensions or maxval"));
        }
        if w.checked_mul(h).map_or(true, |p| p > MAX_PIXELS) {
            return Err(DsmlError::resource("image exceeds pixel limit"));
        }
        let n = w * h * channels;
        let mut data = Vec::with_capacity(n);
        if magic == "P2" || magic == "P3" {
            for _ in 0..n {
                let v = num(token(&mut pos)?)?;
                if v > maxv {
                    return Err(bad("sample exceeds maxval"));
                }
                data.push(v as f32 / maxv as f32);
            }
        } else {
            pos += 1; // single whitespace after maxval
            let bps = if maxv < 256 { 1 } else { 2 };
            let need = n * bps;
            if pos + need > bytes.len() {
                return Err(bad("truncated pixel data"));
            }
            let px = &bytes[pos..pos + need];
            if bps == 1 {
                data.extend(px.iter().map(|&b| b as f32 / maxv as f32));
            } else {
                data.extend(
                    px.chunks_exact(2)
                        .map(|c| u16::from_be_bytes([c[0], c[1]]) as f32 / maxv as f32),
                );
            }
            if data.iter().any(|v| *v > 1.0) {
                return Err(bad("sample exceeds maxval"));
            }
        }
        Image::from_data(w, h, channels, data)
    }
    /// Encode as binary PGM (1 channel) or PPM (3 channels), 8-bit.
    pub fn encode_pnm(&self) -> Result<Vec<u8>> {
        let magic = match self.channels {
            1 => "P5",
            3 => "P6",
            _ => return Err(DsmlError::unsupported("PNM encoding needs 1 or 3 channels")),
        };
        let mut out = format!("{magic}\n{} {}\n255\n", self.width, self.height).into_bytes();
        out.extend(
            self.data
                .iter()
                .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8),
        );
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn codecs_and_transforms() {
        let img = Image::from_fn(4, 3, 3, |x, y, c| ((x + y + c) % 4) as f32 / 3.0);
        let back = Image::decode_pnm(&img.encode_pnm().unwrap()).unwrap();
        assert!(img
            .data
            .iter()
            .zip(&back.data)
            .all(|(a, b)| (a - b).abs() < 1.0 / 255.0));
        let ascii = Image::decode_pnm(b"P2\n# comment\n2 2\n255\n0 255\n128 64\n").unwrap();
        assert_eq!(ascii.get(1, 0, 0), 1.0);
        assert!(Image::decode_pnm(b"P6\n100000 100000\n255\n").is_err());
        assert!(Image::decode_pnm(b"P5\n4 4\n255\n\x00\x01").is_err());
        assert_eq!(img.flip_horizontal().flip_horizontal(), img);
        let r = img.rotate90().rotate90().rotate90().rotate90();
        assert_eq!(r, img);
        assert_eq!(img.resize(8, 6).width, 8);
        assert_eq!(img.crop(1, 1, 2, 2).unwrap().get(0, 0, 0), img.get(1, 1, 0));
        assert!(img.crop(3, 0, 2, 1).is_err());
        assert_eq!(img.to_grayscale().channels, 1);
        let rot = img.rotate(0.0);
        assert!(rot
            .data
            .iter()
            .zip(&img.data)
            .all(|(a, b)| (a - b).abs() < 1e-5));
    }
}
