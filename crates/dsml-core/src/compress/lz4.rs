//! LZ4 block and frame formats, std-only.
//!
//! * [`lz4_block_decompress`] / [`lz4_block_compress`]: the raw block format (Parquet's
//!   `LZ4_RAW`, ORC's LZ4).
//! * [`lz4_frame_decompress`] / [`lz4_frame_compress`]: the frame format (`.lz4` files, Arrow
//!   IPC LZ4), with xxHash32 header, block and content checksums verified when present.
//!
//! The encoder is a greedy single-probe hash matcher: fast, valid, but compresses less than
//! the reference `lz4 -9`.

use super::{corrupt, too_big};
use crate::Result;

const MIN_MATCH: usize = 4;
const FRAME_MAGIC: u32 = 0x184D_2204;

/// Decode one LZ4 block, appending to `out`. Matches may refer back into earlier contents of
/// `out` (linked frame blocks).
fn decode_block_into(src: &[u8], out: &mut Vec<u8>, limit: usize) -> Result<()> {
    let mut p = 0usize;
    let ext = |p: &mut usize, mut n: usize| -> Result<usize> {
        loop {
            let b = *src.get(*p).ok_or_else(|| corrupt("truncated LZ4 length"))?;
            *p += 1;
            n = n
                .checked_add(b as usize)
                .ok_or_else(|| corrupt("LZ4 length overflow"))?;
            if b != 255 {
                return Ok(n);
            }
        }
    };
    loop {
        let token = *src.get(p).ok_or_else(|| corrupt("truncated LZ4 block"))?;
        p += 1;
        let mut lit = (token >> 4) as usize;
        if lit == 15 {
            lit = ext(&mut p, lit)?;
        }
        let lits = src
            .get(p..p.saturating_add(lit))
            .ok_or_else(|| corrupt("LZ4 literals past the end"))?;
        if out.len() + lit > limit {
            return Err(too_big(limit));
        }
        out.extend_from_slice(lits);
        p += lit;
        if p == src.len() {
            return Ok(());
        }
        let off = src
            .get(p..p + 2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]) as usize)
            .ok_or_else(|| corrupt("truncated LZ4 offset"))?;
        p += 2;
        if off == 0 || off > out.len() {
            return Err(corrupt("LZ4 offset out of range"));
        }
        let mut len = (token & 15) as usize;
        if len == 15 {
            len = ext(&mut p, len)?;
        }
        len += MIN_MATCH;
        if out.len() + len > limit {
            return Err(too_big(limit));
        }
        let start = out.len() - off;
        if off >= len {
            out.extend_from_within(start..start + len);
        } else {
            for i in 0..len {
                let b = out[start + i];
                out.push(b);
            }
        }
    }
}

/// Decompress a raw LZ4 block of at most `limit` output bytes.
pub fn lz4_block_decompress(src: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    if src.is_empty() {
        return Ok(out);
    }
    decode_block_into(src, &mut out, limit)?;
    Ok(out)
}

fn push_len(out: &mut Vec<u8>, mut n: usize) {
    while n >= 255 {
        out.push(255);
        n -= 255;
    }
    out.push(n as u8);
}

fn emit(out: &mut Vec<u8>, lits: &[u8], m: Option<(usize, usize)>) {
    let ll = lits.len();
    let ml = m.map_or(0, |(_, l)| l - MIN_MATCH);
    let token = ((ll.min(15) as u8) << 4) | if m.is_some() { ml.min(15) as u8 } else { 0 };
    out.push(token);
    if ll >= 15 {
        push_len(out, ll - 15);
    }
    out.extend_from_slice(lits);
    if let Some((off, _)) = m {
        out.extend_from_slice(&(off as u16).to_le_bytes());
        if ml >= 15 {
            push_len(out, ml - 15);
        }
    }
}

/// Compress into one raw LZ4 block.
pub fn lz4_block_compress(src: &[u8]) -> Vec<u8> {
    let n = src.len();
    let mut out = Vec::with_capacity(n / 2 + 16);
    // The format requires the last 5 bytes to be literals and the last match to start at
    // least 12 bytes before the end.
    if n < 13 {
        emit(&mut out, src, None);
        return out;
    }
    const HBITS: u32 = 14;
    let mut table = vec![usize::MAX; 1 << HBITS];
    let hash = |i: usize| {
        let v = u32::from_le_bytes([src[i], src[i + 1], src[i + 2], src[i + 3]]);
        (v.wrapping_mul(2_654_435_761) >> (32 - HBITS)) as usize
    };
    let match_limit = n - 12;
    let end_literals = n - 5;
    let (mut i, mut anchor) = (0usize, 0usize);
    while i < match_limit {
        let h = hash(i);
        let cand = table[h];
        table[h] = i;
        if cand != usize::MAX && i - cand <= 65_535 && src[cand..cand + 4] == src[i..i + 4] {
            let mut len = 4;
            while i + len < end_literals && src[cand + len] == src[i + len] {
                len += 1;
            }
            emit(&mut out, &src[anchor..i], Some((i - cand, len)));
            i += len;
            anchor = i;
        } else {
            i += 1;
        }
    }
    emit(&mut out, &src[anchor..], None);
    out
}

// ---------------------------------------------------------------- xxHash32

const P1: u32 = 2_654_435_761;
const P2: u32 = 2_246_822_519;
const P3: u32 = 3_266_489_917;
const P4: u32 = 668_265_263;
const P5: u32 = 374_761_393;

/// xxHash32 of `data` with `seed`.
pub fn xxh32(data: &[u8], seed: u32) -> u32 {
    let rd = |i: usize| u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
    let round = |acc: u32, v: u32| {
        acc.wrapping_add(v.wrapping_mul(P2))
            .rotate_left(13)
            .wrapping_mul(P1)
    };
    let n = data.len();
    let mut i = 0;
    let mut h = if n >= 16 {
        let mut v = [
            seed.wrapping_add(P1).wrapping_add(P2),
            seed.wrapping_add(P2),
            seed,
            seed.wrapping_sub(P1),
        ];
        while i + 16 <= n {
            for (k, vk) in v.iter_mut().enumerate() {
                *vk = round(*vk, rd(i + 4 * k));
            }
            i += 16;
        }
        v[0].rotate_left(1)
            .wrapping_add(v[1].rotate_left(7))
            .wrapping_add(v[2].rotate_left(12))
            .wrapping_add(v[3].rotate_left(18))
    } else {
        seed.wrapping_add(P5)
    };
    h = h.wrapping_add(n as u32);
    while i + 4 <= n {
        h = h
            .wrapping_add(rd(i).wrapping_mul(P3))
            .rotate_left(17)
            .wrapping_mul(P4);
        i += 4;
    }
    while i < n {
        h = h
            .wrapping_add((data[i] as u32).wrapping_mul(P5))
            .rotate_left(11)
            .wrapping_mul(P1);
        i += 1;
    }
    h ^= h >> 15;
    h = h.wrapping_mul(P2);
    h ^= h >> 13;
    h = h.wrapping_mul(P3);
    h ^ (h >> 16)
}

// ---------------------------------------------------------------- frame

fn u32_at(d: &[u8], p: usize) -> Result<u32> {
    d.get(p..p + 4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or_else(|| corrupt("truncated LZ4 frame"))
}

/// Decompress one or more concatenated LZ4 frames (skippable frames are ignored).
pub fn lz4_frame_decompress(src: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut p = 0usize;
    while p < src.len() {
        let magic = u32_at(src, p)?;
        p += 4;
        if magic & 0xFFFF_FFF0 == 0x184D_2A50 {
            let n = u32_at(src, p)? as usize;
            p = p
                .checked_add(4 + n)
                .filter(|&e| e <= src.len())
                .ok_or_else(|| corrupt("truncated skippable frame"))?;
            continue;
        }
        if magic != FRAME_MAGIC {
            return Err(corrupt("not an LZ4 frame"));
        }
        let hstart = p;
        let flg = *src.get(p).ok_or_else(|| corrupt("truncated LZ4 header"))?;
        let bd = *src
            .get(p + 1)
            .ok_or_else(|| corrupt("truncated LZ4 header"))?;
        p += 2;
        if flg >> 6 != 1 || flg & 2 != 0 || bd & 0x8F != 0 {
            return Err(corrupt("unsupported LZ4 frame version or reserved bits"));
        }
        let block_max = match (bd >> 4) & 7 {
            4 => 64 << 10,
            5 => 256 << 10,
            6 => 1 << 20,
            7 => 4 << 20,
            _ => return Err(corrupt("invalid LZ4 block size")),
        };
        let (block_ck, content_size, content_ck, dict) =
            (flg & 0x10 != 0, flg & 8 != 0, flg & 4 != 0, flg & 1 != 0);
        let mut declared = None;
        if content_size {
            let b = src
                .get(p..p + 8)
                .ok_or_else(|| corrupt("truncated LZ4 header"))?;
            declared = Some(u64::from_le_bytes(b.try_into().expect("8")));
            p += 8;
        }
        if dict {
            return Err(corrupt(
                "LZ4 frames with an external dictionary are not supported",
            ));
        }
        let hc = *src.get(p).ok_or_else(|| corrupt("truncated LZ4 header"))?;
        if (xxh32(&src[hstart..p], 0) >> 8) as u8 != hc {
            return Err(corrupt("LZ4 header checksum mismatch"));
        }
        p += 1;
        let frame_start = out.len();
        loop {
            let size = u32_at(src, p)?;
            p += 4;
            if size == 0 {
                break;
            }
            let raw = size & 0x8000_0000 != 0;
            let len = (size & 0x7FFF_FFFF) as usize;
            if len > block_max {
                return Err(corrupt("LZ4 block larger than the declared maximum"));
            }
            let block = src
                .get(p..p + len)
                .ok_or_else(|| corrupt("truncated LZ4 block"))?;
            p += len;
            if block_ck {
                if u32_at(src, p)? != xxh32(block, 0) {
                    return Err(corrupt("LZ4 block checksum mismatch"));
                }
                p += 4;
            }
            if raw {
                if out.len() + len > limit {
                    return Err(too_big(limit));
                }
                out.extend_from_slice(block);
            } else {
                decode_block_into(block, &mut out, limit)?;
            }
        }
        if content_ck {
            if u32_at(src, p)? != xxh32(&out[frame_start..], 0) {
                return Err(corrupt("LZ4 content checksum mismatch"));
            }
            p += 4;
        }
        if let Some(d) = declared {
            if d != (out.len() - frame_start) as u64 {
                return Err(corrupt("LZ4 content size mismatch"));
            }
        }
    }
    Ok(out)
}

/// Compress into an LZ4 frame (independent 4 MiB blocks, content size and checksum).
pub fn lz4_frame_compress(src: &[u8]) -> Vec<u8> {
    let mut out = FRAME_MAGIC.to_le_bytes().to_vec();
    let hstart = out.len();
    out.push(0b0110_1100); // version 1, independent blocks, content size, content checksum
    out.push(7 << 4); // 4 MiB blocks
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    let hc = (xxh32(&out[hstart..], 0) >> 8) as u8;
    out.push(hc);
    for chunk in src.chunks(4 << 20) {
        let c = lz4_block_compress(chunk);
        if c.len() < chunk.len() {
            out.extend_from_slice(&(c.len() as u32).to_le_bytes());
            out.extend_from_slice(&c);
        } else {
            out.extend_from_slice(&(chunk.len() as u32 | 0x8000_0000).to_le_bytes());
            out.extend_from_slice(chunk);
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&xxh32(src, 0).to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples() -> Vec<Vec<u8>> {
        let mut r = crate::Rng::new(3);
        let text = b"the quick brown fox jumps over the lazy dog. ".repeat(300);
        let noise: Vec<u8> = (0..5000).map(|_| r.gen_range(256) as u8).collect();
        let runs = vec![7u8; 100_000];
        vec![
            vec![],
            b"a".to_vec(),
            b"abcdefghijklm".to_vec(),
            text,
            noise,
            runs,
        ]
    }

    #[test]
    fn xxh32_known_values() {
        assert_eq!(xxh32(b"", 0), 0x02CC_5D05);
        assert_eq!(xxh32(b"abc", 0), 0x32D1_53FF);
        assert_eq!(
            xxh32(b"Nobody inspects the spammish repetition", 0),
            0xE229_3B2F
        );
    }

    #[test]
    fn block_and_frame_roundtrip() {
        for s in samples() {
            let b = lz4_block_compress(&s);
            assert_eq!(lz4_block_decompress(&b, s.len()).unwrap(), s);
            let f = lz4_frame_compress(&s);
            assert_eq!(lz4_frame_decompress(&f, s.len()).unwrap(), s);
        }
        let runs = vec![7u8; 100_000];
        assert!(lz4_block_compress(&runs).len() < 1000);
    }

    #[test]
    fn rejects_bombs_and_corruption() {
        let runs = vec![0u8; 100_000];
        let b = lz4_block_compress(&runs);
        assert!(lz4_block_decompress(&b, 1000).is_err());
        let mut f = lz4_frame_compress(b"hello hello hello hello hello");
        let n = f.len();
        f[n - 1] ^= 1;
        assert!(lz4_frame_decompress(&f, 1 << 20).is_err());
        assert!(lz4_block_decompress(&[0x10, b'a', 9, 0], 100).is_err()); // offset past start
    }
}
