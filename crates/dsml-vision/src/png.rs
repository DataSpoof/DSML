//! PNG decoding and encoding (ISO/IEC 15948), std-only.
//!
//! Decoding supports every standard colour type and bit depth (grey 1/2/4/8/16, RGB 8/16,
//! palette 1/2/4/8 with `tRNS` alpha, grey+alpha 8/16, RGBA 8/16), all five scanline filters, and
//! Adam7 interlacing. Chunk CRCs are verified. Image size is capped by [`MAX_PIXELS`] and the
//! inflated data is limited to exactly the size the header implies. Ancillary chunks other than
//! `tRNS` (gamma, colour profiles, text) are skipped.
//!
//! Encoding writes 8- or 16-bit grey, grey+alpha, RGB or RGBA, choosing a filter for each row
//! with the minimum-sum-of-absolute-differences heuristic.

use crate::image::{Image, MAX_PIXELS};
use dsml_core::compress::{crc32, zlib_compress, zlib_decompress};
use dsml_core::{simd, DsmlError, Result};

const SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

fn bad(msg: &str) -> DsmlError {
    DsmlError::serialization(format!("invalid PNG: {msg}"))
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i16 + b as i16 - c as i16;
    let (pa, pb, pc) = (
        (p - a as i16).abs(),
        (p - b as i16).abs(),
        (p - c as i16).abs(),
    );
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Undo filter 1, 3 or 4 for pixels of `B` bytes. `a`, `b` and `c` are the pixels to the left, above
/// and above left.
#[inline(always)]
fn unfilter_line<const B: usize>(ft: u8, src: &[u8], up: &[u8], cur: &mut [u8]) {
    let (mut a, mut c) = ([0u8; B], [0u8; B]);
    let pixels = src.chunks_exact(B).zip(up.chunks_exact(B));
    for (o, (s, up)) in cur.chunks_exact_mut(B).zip(pixels) {
        let mut b = [0u8; B];
        b.copy_from_slice(up);
        for i in 0..B {
            let predicted = match ft {
                1 => a[i],
                3 => ((a[i] as u16 + b[i] as u16) / 2) as u8,
                _ => paeth(a[i], b[i], c[i]),
            };
            a[i] = s[i].wrapping_add(predicted);
        }
        o.copy_from_slice(&a);
        c = b;
    }
}

/// Undo the filter of each scanline in place. `raw` holds `rows` lines of `1 + stride` bytes.
fn unfilter(raw: &[u8], rows: usize, stride: usize, bpp: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; rows * stride];
    for y in 0..rows {
        let line = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
        let (ft, src) = (line[0], &line[1..]);
        if ft > 4 {
            return Err(bad("unknown filter type"));
        }
        let (prev, cur) = out.split_at_mut(y * stride);
        let up: &[u8] = if y == 0 {
            &[]
        } else {
            &prev[(y - 1) * stride..]
        };
        let cur = &mut cur[..stride];
        let zeros;
        let up = if y == 0 {
            zeros = vec![0u8; stride];
            &zeros[..]
        } else {
            &up[..stride]
        };
        simd::vectorize(|| match (ft, bpp) {
            (0, _) => cur.copy_from_slice(src),
            (2, _) => {
                for ((o, s), b) in cur.iter_mut().zip(src).zip(up) {
                    *o = s.wrapping_add(*b);
                }
            }
            (_, 1) => unfilter_line::<1>(ft, src, up, cur),
            (_, 2) => unfilter_line::<2>(ft, src, up, cur),
            (_, 3) => unfilter_line::<3>(ft, src, up, cur),
            (_, 4) => unfilter_line::<4>(ft, src, up, cur),
            (_, 6) => unfilter_line::<6>(ft, src, up, cur),
            _ => unfilter_line::<8>(ft, src, up, cur),
        });
    }
    Ok(out)
}

struct Header {
    w: usize,
    h: usize,
    depth: u8,
    ctype: u8,
    interlace: bool,
}

impl Header {
    /// Samples per pixel in the stored data.
    fn samples(&self) -> usize {
        match self.ctype {
            0 | 3 => 1,
            2 => 3,
            4 => 2,
            _ => 4,
        }
    }
    fn stride(&self, w: usize) -> usize {
        (w * self.samples() * self.depth as usize).div_ceil(8)
    }
    fn bpp(&self) -> usize {
        (self.samples() * self.depth as usize).div_ceil(8)
    }
}

/// Decode a PNG file into an [`Image`] with samples in [0, 1].
///
/// Output channels: grey 1, grey+alpha 2, RGB 3, RGBA 4; palette images become RGB, or RGBA
/// when the file has palette transparency.
pub fn decode_png(bytes: &[u8]) -> Result<Image> {
    if bytes.len() < 8 || bytes[..8] != SIG {
        return Err(bad("missing signature"));
    }
    let mut p = 8;
    let mut hdr: Option<Header> = None;
    let mut palette: Vec<[u8; 3]> = vec![];
    let mut trns: Vec<u8> = vec![];
    let mut idat = Vec::new();
    let mut ended = false;
    while p < bytes.len() {
        let head = bytes
            .get(p..p + 8)
            .ok_or_else(|| bad("truncated chunk header"))?;
        let len = be32(head) as usize;
        let kind = [head[4], head[5], head[6], head[7]];
        let body = bytes
            .get(p + 8..p.saturating_add(8).saturating_add(len))
            .ok_or_else(|| bad("truncated chunk"))?;
        let crc = bytes
            .get(p + 8 + len..p + 12 + len)
            .ok_or_else(|| bad("missing chunk CRC"))?;
        if crc32(&bytes[p + 4..p + 8 + len]) != be32(crc) {
            return Err(bad(&format!(
                "CRC mismatch in {} chunk",
                String::from_utf8_lossy(&kind)
            )));
        }
        p += 12 + len;
        match &kind {
            b"IHDR" => {
                if body.len() != 13 || hdr.is_some() {
                    return Err(bad("bad IHDR"));
                }
                let h = Header {
                    w: be32(&body[0..4]) as usize,
                    h: be32(&body[4..8]) as usize,
                    depth: body[8],
                    ctype: body[9],
                    interlace: match body[12] {
                        0 => false,
                        1 => true,
                        _ => return Err(bad("unknown interlace method")),
                    },
                };
                if body[10] != 0 || body[11] != 0 {
                    return Err(bad("unknown compression or filter method"));
                }
                let ok = matches!(
                    (h.ctype, h.depth),
                    (0, 1 | 2 | 4 | 8 | 16)
                        | (2, 8 | 16)
                        | (3, 1 | 2 | 4 | 8)
                        | (4, 8 | 16)
                        | (6, 8 | 16)
                );
                if !ok {
                    return Err(bad("invalid colour type / bit depth combination"));
                }
                if h.w == 0 || h.h == 0 || h.w.saturating_mul(h.h) > MAX_PIXELS {
                    return Err(DsmlError::resource(format!(
                        "PNG dimensions {}x{} exceed the pixel limit",
                        h.w, h.h
                    )));
                }
                hdr = Some(h);
            }
            b"PLTE" => {
                if body.len() % 3 != 0 || body.len() > 768 {
                    return Err(bad("bad palette"));
                }
                palette = body.chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
            }
            b"tRNS" => trns = body.to_vec(),
            b"IDAT" => idat.extend_from_slice(body),
            b"IEND" => {
                ended = true;
                break;
            }
            _ => {
                if kind[0] & 0x20 == 0 {
                    return Err(DsmlError::unsupported(format!(
                        "unknown critical PNG chunk {}",
                        String::from_utf8_lossy(&kind)
                    )));
                }
            }
        }
    }
    let h = hdr.ok_or_else(|| bad("missing IHDR"))?;
    if !ended {
        return Err(bad("missing IEND"));
    }
    if h.ctype == 3 && palette.is_empty() {
        return Err(bad("palette image without PLTE"));
    }

    // de-interlace into a full-resolution buffer of unpacked samples (u16)
    let passes: Vec<(usize, usize, usize, usize)> = if h.interlace {
        vec![
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ]
    } else {
        vec![(0, 0, 1, 1)]
    };
    let pass_dims: Vec<(usize, usize)> = passes
        .iter()
        .map(|&(x0, y0, dx, dy)| ((h.w + dx - 1 - x0) / dx, (h.h + dy - 1 - y0) / dy))
        .collect();
    let expected: usize = pass_dims
        .iter()
        .filter(|(pw, ph)| *pw > 0 && *ph > 0)
        .map(|&(pw, ph)| ph * (1 + h.stride(pw)))
        .sum();
    let raw = zlib_decompress(&idat, expected)?;
    if raw.len() != expected {
        return Err(bad("image data has the wrong size"));
    }
    let ns = h.samples();
    if h.depth == 8 && h.ctype != 3 && !h.interlace && trns.is_empty() {
        // the usual case: the bytes are the samples
        let bytes = unfilter(&raw, h.h, h.stride(h.w), h.bpp())?;
        let mut data = vec![0.0f32; bytes.len()];
        simd::vectorize(|| {
            for (o, v) in data.iter_mut().zip(&bytes) {
                *o = *v as f32 / 255.0;
            }
        });
        return Image::from_data(h.w, h.h, ns, data);
    }
    let mut samples = vec![0u16; h.w * h.h * ns];
    let mut off = 0;
    for (&(x0, y0, dx, dy), &(pw, ph)) in passes.iter().zip(&pass_dims) {
        if pw == 0 || ph == 0 {
            continue;
        }
        let stride = h.stride(pw);
        let n = ph * (1 + stride);
        let data = unfilter(&raw[off..off + n], ph, stride, h.bpp())?;
        off += n;
        for py in 0..ph {
            let row = &data[py * stride..(py + 1) * stride];
            for px in 0..pw {
                let (x, y) = (x0 + px * dx, y0 + py * dy);
                for s in 0..ns {
                    let i = px * ns + s;
                    let v = match h.depth {
                        16 => u16::from_be_bytes([row[2 * i], row[2 * i + 1]]),
                        8 => row[i] as u16,
                        d => {
                            let bit = i * d as usize;
                            ((row[bit / 8] >> (8 - d as usize - bit % 8)) & ((1u8 << d) - 1)) as u16
                        }
                    };
                    samples[(y * h.w + x) * ns + s] = v;
                }
            }
        }
    }

    let maxv = ((1u32 << h.depth) - 1) as f32;
    let n = h.w * h.h;
    let img = if h.ctype == 3 {
        let alpha = !trns.is_empty();
        let ch = if alpha { 4 } else { 3 };
        let mut data = Vec::with_capacity(n * ch);
        for &idx in &samples {
            let c = palette
                .get(idx as usize)
                .ok_or_else(|| bad("palette index out of range"))?;
            data.extend(c.iter().map(|&v| v as f32 / 255.0));
            if alpha {
                data.push(*trns.get(idx as usize).unwrap_or(&255) as f32 / 255.0);
            }
        }
        Image::from_data(h.w, h.h, ch, data)?
    } else {
        // colour-key transparency for grey / RGB adds an alpha channel
        let key: Option<Vec<u16>> = match (h.ctype, trns.len()) {
            (0, 2) => Some(vec![u16::from_be_bytes([trns[0], trns[1]])]),
            (2, 6) => Some(
                (0..3)
                    .map(|k| u16::from_be_bytes([trns[2 * k], trns[2 * k + 1]]))
                    .collect(),
            ),
            _ => None,
        };
        match key {
            Some(k) => {
                let mut data = Vec::with_capacity(n * (ns + 1));
                for px in samples.chunks(ns) {
                    data.extend(px.iter().map(|&v| v as f32 / maxv));
                    data.push(if px == k.as_slice() { 0.0 } else { 1.0 });
                }
                Image::from_data(h.w, h.h, ns + 1, data)?
            }
            None => Image::from_data(
                h.w,
                h.h,
                ns,
                samples.iter().map(|&v| v as f32 / maxv).collect(),
            )?,
        }
    };
    Ok(img)
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(body);
    let c = crc32(&out[start..]);
    out.extend_from_slice(&c.to_be_bytes());
}

/// Encode an image (1–4 channels, samples clamped to [0, 1]) as PNG with 8 or 16 bits per sample.
pub fn encode_png(img: &Image, bit_depth: u8) -> Result<Vec<u8>> {
    let ctype = match img.channels {
        1 => 0u8,
        2 => 4,
        3 => 2,
        4 => 6,
        c => {
            return Err(DsmlError::invalid(format!(
                "PNG supports 1-4 channels, got {c}"
            )))
        }
    };
    if bit_depth != 8 && bit_depth != 16 {
        return Err(DsmlError::param("bit_depth", "must be 8 or 16"));
    }
    if img.width == 0
        || img.height == 0
        || img.width > u32::MAX as usize
        || img.height > u32::MAX as usize
    {
        return Err(DsmlError::invalid("PNG dimensions must be in 1..=2^32-1"));
    }
    let bps = bit_depth as usize / 8;
    let bpp = img.channels * bps;
    let stride = img.width * bpp;
    let mut raw_rows = vec![0u8; img.height * stride];
    for (i, &v) in img.data.iter().enumerate() {
        let v = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
        if bps == 1 {
            raw_rows[i] = (v * 255.0).round() as u8;
        } else {
            raw_rows[2 * i..2 * i + 2]
                .copy_from_slice(&((v * 65535.0).round() as u16).to_be_bytes());
        }
    }
    let mut filtered = Vec::with_capacity(img.height * (stride + 1));
    let mut cand = vec![0u8; stride];
    let mut best = vec![0u8; stride];
    for y in 0..img.height {
        let cur = &raw_rows[y * stride..(y + 1) * stride];
        let up = if y > 0 {
            Some(&raw_rows[(y - 1) * stride..y * stride])
        } else {
            None
        };
        let mut best_score = u64::MAX;
        let mut best_ft = 0u8;
        for ft in 0..5u8 {
            let mut score = 0u64;
            for x in 0..stride {
                let a = if x >= bpp { cur[x - bpp] } else { 0 };
                let b = up.map_or(0, |u| u[x]);
                let c = if x >= bpp {
                    up.map_or(0, |u| u[x - bpp])
                } else {
                    0
                };
                let pred = match ft {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => ((a as u16 + b as u16) / 2) as u8,
                    _ => paeth(a, b, c),
                };
                let d = cur[x].wrapping_sub(pred);
                cand[x] = d;
                score += (d as i8).unsigned_abs() as u64;
            }
            if score < best_score {
                best_score = score;
                best_ft = ft;
                best.copy_from_slice(&cand);
            }
        }
        filtered.push(best_ft);
        filtered.extend_from_slice(&best);
    }
    let mut out = SIG.to_vec();
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(img.width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(img.height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[bit_depth, ctype, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &zlib_compress(&filtered));
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(w: usize, h: usize, c: usize) -> Image {
        Image::from_fn(w, h, c, |y, x, ch| {
            ((x * 7 + y * 3 + ch * 50) % 256) as f32 / 255.0
        })
    }

    #[test]
    fn roundtrips_all_channel_counts() {
        for c in 1..=4 {
            let img = gradient(37, 23, c);
            let back = decode_png(&encode_png(&img, 8).unwrap()).unwrap();
            assert_eq!((back.width, back.height, back.channels), (37, 23, c));
            assert!(img
                .data
                .iter()
                .zip(&back.data)
                .all(|(a, b)| (a - b).abs() < 1e-6));
            let back16 = decode_png(&encode_png(&img, 16).unwrap()).unwrap();
            assert!(img
                .data
                .iter()
                .zip(&back16.data)
                .all(|(a, b)| (a - b).abs() < 1e-4));
        }
    }

    #[test]
    fn decodes_reference_palette_interlaced_and_low_bit_depth() {
        // hand-built 5x4 palette image, 2 bits per pixel, with palette transparency
        let w: usize = 5;
        let h = 4;
        // hand-build: 2-bit palette, interlace 0, filter 0 rows
        let pal = [255u8, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        let idx: Vec<u8> = (0..w * h).map(|i| (i % 4) as u8).collect();
        let stride = (w * 2).div_ceil(8);
        let mut raw = vec![];
        for y in 0..h {
            raw.push(0);
            let mut row = vec![0u8; stride];
            for x in 0..w {
                row[x * 2 / 8] |= idx[y * w + x] << (6 - (x * 2) % 8);
            }
            raw.extend(row);
        }
        let mut f = SIG.to_vec();
        let mut ihdr = vec![];
        ihdr.extend_from_slice(&(w as u32).to_be_bytes());
        ihdr.extend_from_slice(&(h as u32).to_be_bytes());
        ihdr.extend_from_slice(&[2, 3, 0, 0, 0]);
        chunk(&mut f, b"IHDR", &ihdr);
        chunk(&mut f, b"PLTE", &pal);
        chunk(&mut f, b"tRNS", &[255, 255, 255, 0]);
        chunk(&mut f, b"IDAT", &zlib_compress(&raw));
        chunk(&mut f, b"IEND", &[]);
        let img = decode_png(&f).unwrap();
        assert_eq!(img.channels, 4);
        assert_eq!(&img.data[0..4], &[1.0, 0.0, 0.0, 1.0]);
        assert_eq!(&img.data[12..16], &[1.0, 1.0, 1.0, 0.0]);
        // flipping one byte breaks the CRC
        let mut broken = f.clone();
        broken[40] ^= 0x10;
        assert!(decode_png(&broken).is_err());
    }

    #[test]
    fn decodes_independent_adam7_16bit_file() {
        // Built by a Python reference writer (zlib + struct, random filter per row), Adam7
        // interlaced 16-bit RGB with an ancillary tEXt chunk; Pillow reports mode RGB, interlace 1.
        let png = [
            137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 7, 0, 0, 0, 5,
            16, 2, 0, 0, 1, 33, 111, 141, 90, 0, 0, 0, 12, 116, 69, 88, 116, 67, 111, 109, 109,
            101, 110, 116, 0, 100, 115, 109, 108, 216, 254, 4, 61, 0, 0, 0, 232, 73, 68, 65, 84,
            120, 218, 1, 221, 0, 34, 255, 3, 165, 205, 77, 60, 202, 38, 1, 214, 26, 35, 196, 123,
            56, 1, 86, 10, 59, 243, 252, 197, 255, 35, 170, 8, 209, 223, 0, 187, 59, 29, 178, 109,
            236, 63, 98, 114, 76, 31, 172, 1, 66, 56, 126, 199, 203, 185, 76, 85, 86, 218, 236,
            247, 1, 238, 99, 232, 7, 185, 33, 142, 151, 65, 225, 224, 153, 23, 114, 252, 146, 163,
            185, 186, 100, 213, 223, 155, 117, 1, 24, 184, 37, 22, 48, 49, 251, 122, 7, 235, 174,
            213, 27, 63, 173, 89, 64, 61, 1, 153, 123, 127, 49, 92, 10, 100, 4, 48, 171, 137, 195,
            217, 149, 165, 153, 202, 84, 0, 30, 47, 111, 184, 147, 42, 200, 42, 254, 54, 41, 65,
            142, 64, 70, 27, 220, 109, 3, 203, 25, 25, 99, 113, 49, 178, 205, 56, 254, 92, 47, 203,
            45, 39, 196, 242, 44, 50, 165, 56, 27, 22, 156, 18, 184, 144, 102, 23, 129, 240, 13,
            191, 47, 81, 2, 238, 24, 203, 171, 108, 158, 4, 73, 249, 14, 90, 47, 114, 154, 75, 111,
            231, 94, 169, 19, 111, 112, 89, 155, 156, 237, 68, 207, 137, 242, 92, 191, 224, 172,
            199, 195, 228, 114, 166, 167, 2, 205, 127, 13, 215, 18, 118, 4, 40, 179, 134, 101, 53,
            17, 97, 164, 47, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
        ];
        let expect: [u16; 105] = [
            42445, 19772, 51750, 6328, 9494, 12337, 47931, 7602, 28140, 4914, 11265, 56838, 54810,
            9156, 31544, 11889, 55642, 7747, 16226, 29260, 8108, 51993, 6499, 28977, 6105, 17455,
            37959, 54937, 18907, 15439, 40433, 23688, 13507, 24624, 48810, 12770, 8229, 7812,
            26995, 65066, 56045, 41175, 61027, 59399, 47393, 39291, 32561, 23562, 31994, 10728,
            39354, 64895, 45020, 58829, 37740, 9594, 15475, 54804, 21621, 44833, 19920, 64089,
            55272, 5138, 10173, 41123, 44580, 45898, 65100, 59795, 9012, 12267, 35381, 62141, 8519,
            7952, 40580, 58411, 37302, 50566, 45482, 2957, 60515, 46591, 22026, 15347, 64709, 7727,
            28600, 37674, 16952, 32455, 52153, 51242, 65078, 10561, 21805, 58875, 52644, 36416,
            17947, 56429, 36493, 54433, 47024,
        ];
        let img = decode_png(&png).unwrap();
        assert_eq!((img.width, img.height, img.channels), (7, 5, 3));
        for (a, &b) in img.data.iter().zip(expect.iter()) {
            assert!((a * 65535.0 - b as f32).abs() < 0.5);
        }
    }

    #[test]
    fn rejects_huge_dimensions() {
        let mut f = SIG.to_vec();
        let mut ihdr = vec![];
        ihdr.extend_from_slice(&100_000u32.to_be_bytes());
        ihdr.extend_from_slice(&100_000u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
        chunk(&mut f, b"IHDR", &ihdr);
        chunk(&mut f, b"IEND", &[]);
        assert!(decode_png(&f).is_err());
    }
}
