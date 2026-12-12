//! MP3 (MPEG-1, MPEG-2 and MPEG-2.5 Layer III) decoder, std-only and safe.
//!
//! This is a port of the Layer III path of [minimp3](https://github.com/lieff/minimp3)
//! (public domain / CC0) to safe Rust: side information, scalefactors (MPEG-1 and the MPEG-2
//! LSF scheme), Huffman decoding, the bit reservoir, mid/side and intensity stereo, alias
//! reduction, long/short/mixed block IMDCT with overlap-add, and the polyphase synthesis
//! filterbank. Free-format streams, CRC-protected frames, ID3v2/ID3v1 tags, and the
//! Xing/Info/LAME header frame (including LAME encoder-delay and padding trimming) are handled.
//!
//! Layer I and Layer II streams are rejected with an "unsupported" error.
//!
//! Every bit read is bounds-checked; malformed input produces an error or silence, never a
//! panic. The decoded sample count is capped by [`MAX_SAMPLES`].

// Constants are kept exactly as in minimp3.
#![allow(clippy::excessive_precision)]

mod tables;

use crate::wav::Audio;
use dsml_core::{DsmlError, Result};
use tables::*;

/// Maximum number of decoded samples (all channels) accepted.
pub const MAX_SAMPLES: usize = 1_000_000_000;

const HDR_SIZE: usize = 4;
const MAX_FREE_FORMAT_FRAME_SIZE: usize = 2304;
const MAX_FRAME_SYNC_MATCHES: usize = 10;
const MAX_BITRESERVOIR_BYTES: usize = 511;
const SHORT_BLOCK_TYPE: u8 = 2;
const STOP_BLOCK_TYPE: u8 = 3;
/// minimp3's `MAX_SCFI` for `BITS_DEQUANTIZER_OUT = -1`.
const GAIN_BIAS: i32 = -4 - 210;

// ----- frame header -----

type Hdr = [u8; 4];

fn is_mono(h: &Hdr) -> bool {
    h[3] & 0xC0 == 0xC0
}
fn is_ms_stereo(h: &Hdr) -> bool {
    h[3] & 0xE0 == 0x60
}
fn is_free_format(h: &Hdr) -> bool {
    h[2] & 0xF0 == 0
}
fn is_crc(h: &Hdr) -> bool {
    h[1] & 1 == 0
}
fn padding_bit(h: &Hdr) -> bool {
    h[2] & 2 != 0
}
fn mpeg1(h: &Hdr) -> bool {
    h[1] & 0x8 != 0
}
fn not_mpeg25(h: &Hdr) -> bool {
    h[1] & 0x10 != 0
}
fn i_stereo(h: &Hdr) -> bool {
    h[3] & 0x10 != 0
}
fn ms_flag(h: &Hdr) -> bool {
    h[3] & 0x20 != 0
}
fn layer_bits(h: &Hdr) -> u8 {
    (h[1] >> 1) & 3
}
fn bitrate_idx(h: &Hdr) -> usize {
    (h[2] >> 4) as usize
}
fn sample_rate_idx(h: &Hdr) -> usize {
    ((h[2] >> 2) & 3) as usize
}
fn my_sample_rate(h: &Hdr) -> usize {
    sample_rate_idx(h) + (((h[1] >> 3) & 1) as usize + ((h[1] >> 4) & 1) as usize) * 3
}
fn is_frame_576(h: &Hdr) -> bool {
    h[1] & 14 == 2
}
fn is_layer1(h: &Hdr) -> bool {
    h[1] & 6 == 6
}

fn hdr_valid(h: &[u8]) -> bool {
    h.len() >= 4
        && h[0] == 0xff
        && ((h[1] & 0xF0) == 0xf0 || (h[1] & 0xFE) == 0xe2)
        && (h[1] >> 1) & 3 != 0
        && h[2] >> 4 != 15
        && (h[2] >> 2) & 3 != 3
}

fn hdr4(b: &[u8]) -> Hdr {
    [b[0], b[1], b[2], b[3]]
}

fn hdr_compare(h1: &Hdr, h2: &[u8]) -> bool {
    hdr_valid(h2) && {
        let h2 = hdr4(h2);
        (h1[1] ^ h2[1]) & 0xFE == 0
            && (h1[2] ^ h2[2]) & 0x0C == 0
            && is_free_format(h1) == is_free_format(&h2)
    }
}

fn bitrate_kbps(h: &Hdr) -> usize {
    const HALFRATE: [[[u8; 15]; 3]; 2] = [
        [
            [0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80],
            [0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80],
            [0, 16, 24, 28, 32, 40, 48, 56, 64, 72, 80, 88, 96, 112, 128],
        ],
        [
            [0, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160],
            [
                0, 16, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192,
            ],
            [
                0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224,
            ],
        ],
    ];
    2 * HALFRATE[mpeg1(h) as usize][layer_bits(h) as usize - 1][bitrate_idx(h)] as usize
}

fn sample_rate_hz(h: &Hdr) -> u32 {
    const HZ: [u32; 3] = [44100, 48000, 32000];
    HZ[sample_rate_idx(h)] >> (!mpeg1(h) as u32) >> (!not_mpeg25(h) as u32)
}

fn frame_samples(h: &Hdr) -> usize {
    if is_layer1(h) {
        384
    } else {
        1152 >> is_frame_576(h) as usize
    }
}

fn frame_bytes(h: &Hdr, free_format_size: usize) -> usize {
    let mut n = frame_samples(h) * bitrate_kbps(h) * 125 / sample_rate_hz(h) as usize;
    if is_layer1(h) {
        n &= !3;
    }
    if n == 0 {
        free_format_size
    } else {
        n
    }
}

fn hdr_padding(h: &Hdr) -> usize {
    if padding_bit(h) {
        if is_layer1(h) {
            4
        } else {
            1
        }
    } else {
        0
    }
}

// ----- bit reader -----

struct Bs<'a> {
    buf: &'a [u8],
    pos: usize,
    limit: usize,
}

impl<'a> Bs<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Bs {
            buf,
            pos: 0,
            limit: buf.len() * 8,
        }
    }
    fn byte(&self, i: usize) -> u32 {
        self.buf.get(i).copied().unwrap_or(0) as u32
    }
    fn get(&mut self, n: u32) -> u32 {
        let start = self.pos;
        self.pos += n as usize;
        if self.pos > self.limit {
            return 0;
        }
        let mut v = 0u32;
        for p in start..self.pos {
            v = (v << 1) | ((self.byte(p >> 3) >> (7 - (p & 7))) & 1);
        }
        v
    }
}

// ----- side information -----

#[derive(Clone, Copy)]
struct GrInfo {
    sfbtab: &'static [u8],
    part_23_length: u16,
    big_values: u16,
    scalefac_compress: u16,
    global_gain: u8,
    block_type: u8,
    mixed_block_flag: u8,
    n_long_sfb: u8,
    n_short_sfb: u8,
    table_select: [u8; 3],
    region_count: [u8; 3],
    subblock_gain: [u8; 3],
    preflag: u8,
    scalefac_scale: u8,
    count1_table: u8,
    scfsi: u8,
}

impl Default for GrInfo {
    fn default() -> Self {
        GrInfo {
            sfbtab: &SCF_LONG[0],
            part_23_length: 0,
            big_values: 0,
            scalefac_compress: 0,
            global_gain: 0,
            block_type: 0,
            mixed_block_flag: 0,
            n_long_sfb: 0,
            n_short_sfb: 0,
            table_select: [0; 3],
            region_count: [0; 3],
            subblock_gain: [0; 3],
            preflag: 0,
            scalefac_scale: 0,
            count1_table: 0,
            scfsi: 0,
        }
    }
}

/// Returns `main_data_begin`, or `None` for a corrupt side-information block.
fn read_side_info(bs: &mut Bs, gr: &mut [GrInfo; 4], h: &Hdr) -> Option<usize> {
    let mut scfsi: u32 = 0;
    let mut part_23_sum = 0usize;
    let mut gr_count = if is_mono(h) { 1 } else { 2 };
    let sr_idx = my_sample_rate(h).saturating_sub(1);
    let main_data_begin;
    if mpeg1(h) {
        gr_count *= 2;
        main_data_begin = bs.get(9) as usize;
        scfsi = bs.get(7 + gr_count as u32);
    } else {
        main_data_begin = (bs.get(8 + gr_count as u32) >> gr_count) as usize;
    }
    for g in gr.iter_mut().take(gr_count) {
        if is_mono(h) {
            scfsi <<= 4;
        }
        g.part_23_length = bs.get(12) as u16;
        part_23_sum += g.part_23_length as usize;
        g.big_values = bs.get(9) as u16;
        if g.big_values > 288 {
            return None;
        }
        g.global_gain = bs.get(8) as u8;
        g.scalefac_compress = bs.get(if mpeg1(h) { 4 } else { 9 }) as u16;
        g.sfbtab = &SCF_LONG[sr_idx];
        g.n_long_sfb = 22;
        g.n_short_sfb = 0;
        let tables;
        if bs.get(1) != 0 {
            g.block_type = bs.get(2) as u8;
            if g.block_type == 0 {
                return None;
            }
            g.mixed_block_flag = bs.get(1) as u8;
            g.region_count = [7, 255, 0];
            if g.block_type == SHORT_BLOCK_TYPE {
                scfsi &= 0x0F0F;
                if g.mixed_block_flag == 0 {
                    g.region_count[0] = 8;
                    g.sfbtab = &SCF_SHORT[sr_idx];
                    g.n_long_sfb = 0;
                    g.n_short_sfb = 39;
                } else {
                    g.sfbtab = &SCF_MIXED[sr_idx];
                    g.n_long_sfb = if mpeg1(h) { 8 } else { 6 };
                    g.n_short_sfb = 30;
                }
            }
            tables = bs.get(10) << 5;
            for s in g.subblock_gain.iter_mut() {
                *s = bs.get(3) as u8;
            }
        } else {
            g.block_type = 0;
            g.mixed_block_flag = 0;
            tables = bs.get(15);
            g.region_count[0] = bs.get(4) as u8;
            g.region_count[1] = bs.get(3) as u8;
            g.region_count[2] = 255;
        }
        g.table_select = [
            (tables >> 10) as u8,
            ((tables >> 5) & 31) as u8,
            (tables & 31) as u8,
        ];
        g.preflag = if mpeg1(h) {
            bs.get(1) as u8
        } else {
            (g.scalefac_compress >= 500) as u8
        };
        g.scalefac_scale = bs.get(1) as u8;
        g.count1_table = bs.get(1) as u8;
        g.scfsi = ((scfsi >> 12) & 15) as u8;
        scfsi <<= 4;
    }
    if part_23_sum + bs.pos > bs.limit + main_data_begin * 8 {
        return None;
    }
    Some(main_data_begin)
}

// ----- scalefactors -----

fn read_scalefactors(
    scf: &mut [u8; 44],
    ist_pos: &mut [u8; 40],
    scf_size: &[u8; 4],
    scf_count: &[u8],
    bs: &mut Bs,
    mut scfsi: i32,
) {
    let mut o = 0usize;
    for i in 0..4 {
        let cnt = scf_count.get(i).copied().unwrap_or(0) as usize;
        if cnt == 0 || o + cnt > 40 {
            break;
        }
        if scfsi & 8 != 0 {
            scf[o..o + cnt].copy_from_slice(&ist_pos[o..o + cnt]);
        } else {
            let bits = scf_size[i] as u32;
            if bits == 0 {
                scf[o..o + cnt].fill(0);
                ist_pos[o..o + cnt].fill(0);
            } else {
                let max_scf: i64 = if scfsi < 0 { (1i64 << bits) - 1 } else { -1 };
                for k in 0..cnt {
                    let s = bs.get(bits);
                    ist_pos[o + k] = if s as i64 == max_scf { 255 } else { s as u8 };
                    scf[o + k] = s as u8;
                }
            }
        }
        o += cnt;
        scfsi = scfsi.wrapping_mul(2);
    }
    scf[o] = 0;
    scf[o + 1] = 0;
    scf[o + 2] = 0;
}

fn decode_scalefactors(
    h: &Hdr,
    ist_pos: &mut [u8; 40],
    bs: &mut Bs,
    gr: &GrInfo,
    scf: &mut [f32; 40],
    ch: usize,
) {
    let row = (gr.n_short_sfb != 0) as usize + (gr.n_long_sfb == 0) as usize;
    let mut partition: &[u8] = &SCF_PARTITIONS[row];
    let mut scf_size = [0u8; 4];
    let mut iscf = [0u8; 44];
    let scf_shift = gr.scalefac_scale as u32 + 1;
    let mut scfsi = gr.scfsi as i32;

    if mpeg1(h) {
        const SCFC_DECODE: [u8; 16] = [0, 1, 2, 3, 12, 5, 6, 7, 9, 10, 11, 13, 14, 15, 18, 19];
        let part = SCFC_DECODE[(gr.scalefac_compress & 15) as usize];
        scf_size[0] = part >> 2;
        scf_size[1] = part >> 2;
        scf_size[2] = part & 3;
        scf_size[3] = part & 3;
    } else {
        const G_MOD: [i32; 24] = [
            5, 5, 4, 4, 5, 5, 4, 1, 4, 3, 1, 1, 5, 6, 6, 1, 4, 4, 4, 1, 4, 3, 1, 1,
        ];
        let ist = (i_stereo(h) && ch != 0) as usize;
        let mut sfc = (gr.scalefac_compress >> ist) as i32;
        let mut k = ist * 3 * 4;
        while sfc >= 0 && k + 4 <= G_MOD.len() {
            let mut modprod = 1;
            for i in (0..4).rev() {
                scf_size[i] = (sfc / modprod % G_MOD[k + i]) as u8;
                modprod *= G_MOD[k + i];
            }
            sfc -= modprod;
            k += 4;
        }
        partition = &partition[k.min(partition.len())..];
        scfsi = -16;
    }
    read_scalefactors(&mut iscf, ist_pos, &scf_size, partition, bs, scfsi);

    let n_long = gr.n_long_sfb as usize;
    let n_short = gr.n_short_sfb as usize;
    if n_short != 0 {
        let sh = 3 - scf_shift;
        for i in (0..n_short).step_by(3) {
            for j in 0..3 {
                iscf[n_long + i + j] = iscf[n_long + i + j].wrapping_add(gr.subblock_gain[j] << sh);
            }
        }
    } else if gr.preflag != 0 {
        const PREAMP: [u8; 10] = [1, 1, 1, 1, 2, 2, 3, 3, 3, 2];
        for i in 0..10 {
            iscf[11 + i] = iscf[11 + i].wrapping_add(PREAMP[i]);
        }
    }

    let gain_exp = gr.global_gain as i32 + GAIN_BIAS - if is_ms_stereo(h) { 2 } else { 0 };
    for i in 0..(n_long + n_short).min(40) {
        let e = gain_exp - ((iscf[i] as i32) << scf_shift);
        scf[i] = 2f64.powf(e as f64 / 4.0) as f32;
    }
}

fn pow43(x: i32) -> f32 {
    (x as f64).powf(4.0 / 3.0) as f32
}

// ----- Huffman decoding -----

struct Cache<'a> {
    buf: &'a [u8],
    next: usize,
    cache: u32,
    sh: i32,
}

impl<'a> Cache<'a> {
    fn byte(&self, i: usize) -> u32 {
        self.buf.get(i).copied().unwrap_or(0) as u32
    }
    fn new(buf: &'a [u8], pos: usize) -> Self {
        let mut c = Cache {
            buf,
            next: pos / 8,
            cache: 0,
            sh: (pos & 7) as i32 - 8,
        };
        let n = c.next;
        c.cache =
            ((c.byte(n) << 24) | (c.byte(n + 1) << 16) | (c.byte(n + 2) << 8) | c.byte(n + 3))
                << (pos & 7);
        c.next += 4;
        c
    }
    fn peek(&self, n: u32) -> u32 {
        if n == 0 {
            0
        } else {
            self.cache >> (32 - n)
        }
    }
    fn flush(&mut self, n: u32) {
        self.cache = self.cache.checked_shl(n).unwrap_or(0);
        self.sh += n as i32;
    }
    fn check(&mut self) {
        while self.sh >= 0 {
            self.cache |= self.byte(self.next) << self.sh;
            self.next += 1;
            self.sh -= 8;
        }
    }
    fn sign(&self) -> f32 {
        if self.cache >> 31 != 0 {
            -1.0
        } else {
            1.0
        }
    }
    fn pos(&self) -> isize {
        self.next as isize * 8 - 24 + self.sh as isize
    }
}

fn huffman(dst: &mut [f32], bs: &mut Bs, gr: &GrInfo, scf: &[f32; 40], limit: usize) {
    let mut c = Cache::new(bs.buf, bs.pos);
    let sfb = gr.sfbtab;
    let mut sfb_i = 0usize;
    let mut scf_i = 0usize;
    let mut d = 0usize;
    let mut one = 0.0f32;
    let mut ireg = 0usize;
    let mut big = gr.big_values as i32;
    let sfb_at = |i: usize| sfb.get(i).copied().unwrap_or(0) as i32;

    'big: while big > 0 && ireg < 3 {
        let tab_num = gr.table_select[ireg] as usize;
        let mut sfb_cnt = gr.region_count[ireg] as i32;
        ireg += 1;
        let cb = TABINDEX[tab_num] as usize;
        let linbits = LINBITS[tab_num];
        loop {
            let np = sfb_at(sfb_i) / 2;
            sfb_i += 1;
            if np == 0 || scf_i >= 40 {
                break 'big;
            }
            let mut pairs = big.min(np);
            one = scf[scf_i];
            scf_i += 1;
            while pairs > 0 {
                if d + 2 > dst.len() {
                    break 'big;
                }
                let mut w = 5u32;
                let mut leaf = TABS.get(cb + c.peek(w) as usize).copied().unwrap_or(0) as i32;
                while leaf < 0 {
                    c.flush(w);
                    w = (leaf & 7) as u32;
                    let idx = cb as i64 + c.peek(w) as i64 - (leaf >> 3) as i64;
                    leaf = TABS.get(idx as usize).copied().unwrap_or(0) as i32;
                }
                c.flush((leaf >> 8) as u32);
                for _ in 0..2 {
                    let mut lsb = leaf & 0x0F;
                    if linbits != 0 && lsb == 15 {
                        lsb += c.peek(linbits) as i32;
                        c.flush(linbits);
                        c.check();
                        dst[d] = one * pow43(lsb) * c.sign();
                    } else {
                        dst[d] = pow43(lsb) * c.sign() * one;
                    }
                    c.flush(if lsb != 0 { 1 } else { 0 });
                    d += 1;
                    leaf >>= 4;
                }
                c.check();
                pairs -= 1;
            }
            big -= np;
            if big <= 0 {
                break;
            }
            sfb_cnt -= 1;
            if sfb_cnt < 0 {
                break;
            }
        }
    }

    let mut np = 1 - big;
    let cb1: &[u8] = if gr.count1_table != 0 { &TAB33 } else { &TAB32 };
    loop {
        let mut leaf = cb1[c.peek(4) as usize & 15] as i32;
        if leaf & 8 == 0 {
            let bits = (leaf & 3) as u32;
            let extra = if bits == 0 {
                0
            } else {
                (c.cache << 4) >> (32 - bits)
            };
            leaf = cb1
                .get((leaf >> 3) as usize + extra as usize)
                .copied()
                .unwrap_or(0) as i32;
        }
        c.flush((leaf & 7) as u32);
        if c.pos() > limit as isize || d + 4 > dst.len() {
            break;
        }
        let mut stop = false;
        for half in 0..2 {
            np -= 1;
            if np == 0 {
                np = sfb_at(sfb_i) / 2;
                sfb_i += 1;
                if np == 0 || scf_i >= 40 {
                    stop = true;
                    break;
                }
                one = scf[scf_i];
                scf_i += 1;
            }
            for s in 2 * half..2 * half + 2 {
                if leaf & (128 >> s) != 0 {
                    dst[d + s] = if c.cache >> 31 != 0 { -one } else { one };
                    c.flush(1);
                }
            }
        }
        if stop {
            break;
        }
        c.check();
        d += 4;
    }
    bs.pos = limit;
}

// ----- stereo -----

fn midside_stereo(g: &mut [f32], off: usize, n: usize) {
    for i in off..(off + n).min(576) {
        let a = g[i];
        let b = g[i + 576];
        g[i] = a + b;
        g[i + 576] = a - b;
    }
}

fn intensity_band(g: &mut [f32], off: usize, n: usize, kl: f32, kr: f32) {
    for i in off..(off + n).min(576) {
        g[i + 576] = g[i] * kr;
        g[i] *= kl;
    }
}

fn stereo_top_band(right: &[f32], sfb: &[u8], nbands: usize, max_band: &mut [i32; 3]) {
    *max_band = [-1; 3];
    let mut off = 0usize;
    for i in 0..nbands.min(sfb.len()) {
        let w = sfb[i] as usize;
        let mut k = 0;
        while k + 1 < w && off + k + 1 < right.len() {
            if right[off + k] != 0.0 || right[off + k + 1] != 0.0 {
                max_band[i % 3] = i as i32;
                break;
            }
            k += 2;
        }
        off += w;
    }
}

fn stereo_process(
    g: &mut [f32],
    ist_pos: &[u8; 40],
    sfb: &[u8],
    h: &Hdr,
    max_band: &[i32; 3],
    mpeg2_sh: u32,
) {
    const PAN: [f32; 14] = [
        0.0,
        1.0,
        0.211_324_87,
        0.788_675_13,
        0.366_025_4,
        0.633_974_6,
        0.5,
        0.5,
        0.633_974_6,
        0.366_025_4,
        0.788_675_13,
        0.211_324_87,
        1.0,
        0.0,
    ];
    let m1 = mpeg1(h);
    let max_pos = if m1 { 7 } else { 64 };
    let mut off = 0usize;
    let mut i = 0usize;
    while i < sfb.len() && i < 40 && sfb[i] != 0 {
        let w = sfb[i] as usize;
        let ipos = ist_pos[i] as u32;
        if i as i32 > max_band[i % 3] && ipos < max_pos {
            let s = if ms_flag(h) {
                std::f32::consts::SQRT_2
            } else {
                1.0
            };
            let (kl, kr) = if m1 {
                (PAN[2 * ipos as usize], PAN[2 * ipos as usize + 1])
            } else {
                let e = ((ipos + 1) >> 1) << mpeg2_sh;
                let kr = 2f64.powf(-(e as f64) / 4.0) as f32;
                if ipos & 1 != 0 {
                    (kr, 1.0)
                } else {
                    (1.0, kr)
                }
            };
            intensity_band(g, off, w, kl * s, kr * s);
        } else if ms_flag(h) {
            midside_stereo(g, off, w);
        }
        off += w;
        i += 1;
    }
}

fn intensity_stereo(g: &mut [f32], ist_pos: &mut [u8; 40], gr0: &GrInfo, gr1: &GrInfo, h: &Hdr) {
    let mut max_band = [-1i32; 3];
    let n_sfb = (gr0.n_long_sfb + gr0.n_short_sfb) as usize;
    let max_blocks = if gr0.n_short_sfb != 0 { 3 } else { 1 };
    stereo_top_band(&g[576..], gr0.sfbtab, n_sfb, &mut max_band);
    if gr0.n_long_sfb != 0 {
        let m = max_band[0].max(max_band[1]).max(max_band[2]);
        max_band = [m; 3];
    }
    for i in 0..max_blocks {
        let default_pos = if mpeg1(h) { 3 } else { 0 };
        let itop = n_sfb - max_blocks + i;
        let prev = itop - max_blocks;
        ist_pos[itop] = if max_band[i] >= prev as i32 {
            default_pos
        } else {
            ist_pos[prev]
        };
    }
    stereo_process(
        g,
        ist_pos,
        gr0.sfbtab,
        h,
        &max_band,
        (gr1.scalefac_compress & 1) as u32,
    );
}

// ----- reorder, alias reduction, IMDCT -----

fn reorder(g: &mut [f32], sfb: &[u8]) {
    let mut scratch = [0f32; 576];
    let mut src = 0usize;
    let mut dst = 0usize;
    let mut j = 0usize;
    while j < sfb.len() && sfb[j] != 0 {
        let len = sfb[j] as usize;
        if src + 3 * len > g.len() {
            break;
        }
        for i in 0..len {
            scratch[dst] = g[src + i];
            scratch[dst + 1] = g[src + len + i];
            scratch[dst + 2] = g[src + 2 * len + i];
            dst += 3;
        }
        src += 3 * len;
        j += 3;
    }
    g[..dst].copy_from_slice(&scratch[..dst]);
}

fn antialias(g: &mut [f32], nbands: i32) {
    const AA: [[f32; 8]; 2] = [
        [
            0.857_492_9,
            0.881_742,
            0.949_628_65,
            0.983_314_6,
            0.995_517_8,
            0.999_160_6,
            0.999_899_2,
            0.999_993_16,
        ],
        [
            0.514_495_76,
            0.471_731_97,
            0.313_377_45,
            0.181_913_2,
            0.094_574_19,
            0.040_965_58,
            0.014_198_56,
            0.003_699_97,
        ],
    ];
    for b in 0..nbands.max(0) as usize {
        let base = b * 18;
        for i in 0..8 {
            let u = g[base + 18 + i];
            let d = g[base + 17 - i];
            g[base + 18 + i] = u * AA[0][i] - d * AA[1][i];
            g[base + 17 - i] = u * AA[1][i] + d * AA[0][i];
        }
    }
}

fn dct3_9(y: &mut [f32; 9]) {
    let (mut s0, mut s2, mut s4, mut s6, mut s8) = (y[0], y[2], y[4], y[6], y[8]);
    let mut t0 = s0 + s6 * 0.5;
    s0 -= s6;
    let mut t4 = (s4 + s2) * 0.939_692_6;
    let mut t2 = (s8 + s2) * 0.766_044_4;
    s6 = (s4 - s8) * 0.173_648_18;
    s4 += s8 - s2;

    s2 = s0 - s4 * 0.5;
    y[4] = s4 + s0;
    s8 = t0 - t2 + s6;
    s0 = t0 - t4 + t2;
    s4 = t0 + t4 - s6;

    let (mut s1, mut s3, mut s5, mut s7) = (y[1], y[3], y[5], y[7]);

    s3 *= 0.866_025_4;
    t0 = (s5 + s1) * 0.984_807_75;
    t4 = (s5 - s7) * 0.342_020_14;
    t2 = (s1 + s7) * 0.642_787_6;
    s1 = (s1 - s5 - s7) * 0.866_025_4;

    s5 = t0 - s3 - t2;
    s7 = t4 - s3 - t0;
    s3 = t4 + s3 - t2;

    y[0] = s4 - s7;
    y[1] = s2 + s1;
    y[2] = s0 - s3;
    y[3] = s8 + s5;
    y[5] = s8 - s5;
    y[6] = s0 + s3;
    y[7] = s2 - s1;
    y[8] = s4 + s7;
}

const TWID9: [f32; 18] = [
    0.737_277_3,
    0.793_353_3,
    0.843_391_4,
    0.887_010_8,
    0.923_879_5,
    0.953_716_95,
    0.976_296,
    0.991_444_9,
    0.999_048_2,
    0.675_590_2,
    0.608_761_4,
    0.537_299_6,
    0.461_748_6,
    0.382_683_43,
    0.300_705_8,
    0.216_439_6,
    0.130_526_19,
    0.043_619_38,
];

fn imdct36(g: &mut [f32], overlap: &mut [f32], window: &[f32; 18], nbands: usize) {
    for j in 0..nbands {
        let gb = &mut g[j * 18..j * 18 + 18];
        let ov = &mut overlap[j * 9..j * 9 + 9];
        let mut co = [0f32; 9];
        let mut si = [0f32; 9];
        co[0] = -gb[0];
        si[0] = gb[17];
        for i in 0..4 {
            si[8 - 2 * i] = gb[4 * i + 1] - gb[4 * i + 2];
            co[1 + 2 * i] = gb[4 * i + 1] + gb[4 * i + 2];
            si[7 - 2 * i] = gb[4 * i + 4] - gb[4 * i + 3];
            co[2 + 2 * i] = -(gb[4 * i + 3] + gb[4 * i + 4]);
        }
        dct3_9(&mut co);
        dct3_9(&mut si);
        si[1] = -si[1];
        si[3] = -si[3];
        si[5] = -si[5];
        si[7] = -si[7];
        for i in 0..9 {
            let ovl = ov[i];
            let sum = co[i] * TWID9[9 + i] + si[i] * TWID9[i];
            ov[i] = co[i] * TWID9[i] - si[i] * TWID9[9 + i];
            gb[i] = ovl * window[i] - sum * window[9 + i];
            gb[17 - i] = ovl * window[9 + i] + sum * window[i];
        }
    }
}

fn idct3(x0: f32, x1: f32, x2: f32) -> [f32; 3] {
    let m1 = x1 * 0.866_025_4;
    let a1 = x0 - x2 * 0.5;
    [a1 + m1, x0 + x2, a1 - m1]
}

/// `x` is read with stride 3 (`x[0]`, `x[3]`, …, `x[15]`).
fn imdct12(x: &[f32], dst: &mut [f32; 6], overlap: &mut [f32; 3]) {
    const TWID3: [f32; 6] = [
        0.793_353_3,
        0.923_879_5,
        0.991_444_9,
        0.608_761_4,
        0.382_683_43,
        0.130_526_19,
    ];
    let co = idct3(-x[0], x[6] + x[3], x[12] + x[9]);
    let mut si = idct3(x[15], x[12] - x[9], x[6] - x[3]);
    si[1] = -si[1];
    for i in 0..3 {
        let ovl = overlap[i];
        let sum = co[i] * TWID3[3 + i] + si[i] * TWID3[i];
        overlap[i] = co[i] * TWID3[i] - si[i] * TWID3[3 + i];
        dst[i] = ovl * TWID3[2 - i] - sum * TWID3[5 - i];
        dst[5 - i] = ovl * TWID3[5 - i] + sum * TWID3[2 - i];
    }
}

fn imdct_short(g: &mut [f32], overlap: &mut [f32], nbands: usize) {
    for b in 0..nbands {
        let gb = &mut g[b * 18..b * 18 + 18];
        let ov = &mut overlap[b * 9..b * 9 + 9];
        let mut tmp = [0f32; 18];
        tmp.copy_from_slice(gb);
        gb[..6].copy_from_slice(&ov[..6]);
        let mut o3 = [ov[6], ov[7], ov[8]];
        let mut out = [0f32; 6];
        imdct12(&tmp, &mut out, &mut o3);
        gb[6..12].copy_from_slice(&out);
        imdct12(&tmp[1..], &mut out, &mut o3);
        gb[12..18].copy_from_slice(&out);
        imdct12(&tmp[2..], &mut out, &mut o3);
        ov[..6].copy_from_slice(&out);
        ov[6..9].copy_from_slice(&o3);
    }
}

fn change_sign(g: &mut [f32]) {
    let mut base = 18;
    for _ in (0..32).step_by(2) {
        for i in (1..18).step_by(2) {
            g[base + i] = -g[base + i];
        }
        base += 36;
    }
}

fn imdct_gr(g: &mut [f32], overlap: &mut [f32], block_type: u8, n_long_bands: usize) {
    const MDCT_WINDOW: [[f32; 18]; 2] = [
        [
            0.999_048_2,
            0.991_444_9,
            0.976_296,
            0.953_716_95,
            0.923_879_5,
            0.887_010_8,
            0.843_391_4,
            0.793_353_3,
            0.737_277_3,
            0.043_619_38,
            0.130_526_19,
            0.216_439_6,
            0.300_705_8,
            0.382_683_43,
            0.461_748_6,
            0.537_299_6,
            0.608_761_4,
            0.675_590_2,
        ],
        [
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            0.991_444_9,
            0.923_879_5,
            0.793_353_3,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.130_526_19,
            0.382_683_43,
            0.608_761_4,
        ],
    ];
    if n_long_bands > 0 {
        imdct36(g, overlap, &MDCT_WINDOW[0], n_long_bands);
    }
    let (g, overlap) = (
        &mut g[18 * n_long_bands..],
        &mut overlap[9 * n_long_bands..],
    );
    if block_type == SHORT_BLOCK_TYPE {
        imdct_short(g, overlap, 32 - n_long_bands);
    } else {
        imdct36(
            g,
            overlap,
            &MDCT_WINDOW[(block_type == STOP_BLOCK_TYPE) as usize],
            32 - n_long_bands,
        );
    }
}

// ----- synthesis filterbank -----

fn dct_ii(g: &mut [f32], n: usize) {
    const SEC: [f32; 24] = [
        10.190_008,
        0.500_603,
        0.502_419_3,
        3.407_608_5,
        0.505_470_9,
        0.522_498_6,
        2.057_781,
        0.515_447_3,
        0.566_944_04,
        1.484_164_6,
        0.531_042_6,
        0.646_821_8,
        1.169_439_9,
        0.553_103_9,
        0.788_154_6,
        0.972_568_2,
        0.582_935,
        1.060_677_6,
        0.839_349_6,
        0.622_504_1,
        1.722_447_2,
        0.744_536_3,
        0.674_808_3,
        5.101_148_6,
    ];
    for k in 0..n {
        let mut t = [[0f32; 8]; 4];
        for i in 0..8 {
            let x0 = g[k + i * 18];
            let x1 = g[k + (15 - i) * 18];
            let x2 = g[k + (16 + i) * 18];
            let x3 = g[k + (31 - i) * 18];
            let t0 = x0 + x3;
            let t1 = x1 + x2;
            let t2 = (x1 - x2) * SEC[3 * i];
            let t3 = (x0 - x3) * SEC[3 * i + 1];
            t[0][i] = t0 + t1;
            t[1][i] = (t0 - t1) * SEC[3 * i + 2];
            t[2][i] = t3 + t2;
            t[3][i] = (t3 - t2) * SEC[3 * i + 2];
        }
        for x in t.iter_mut() {
            let (mut x0, mut x1, mut x2, mut x3, mut x4, mut x5, mut x6, mut x7) =
                (x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]);
            let mut xt = x0 - x7;
            x0 += x7;
            x7 = x1 - x6;
            x1 += x6;
            x6 = x2 - x5;
            x2 += x5;
            x5 = x3 - x4;
            x3 += x4;
            x4 = x0 - x3;
            x0 += x3;
            x3 = x1 - x2;
            x1 += x2;
            x[0] = x0 + x1;
            x[4] = (x0 - x1) * 0.707_106_77;
            x5 += x6;
            x6 = (x6 + x7) * 0.707_106_77;
            x7 += xt;
            x3 = (x3 + x4) * 0.707_106_77;
            x5 -= x7 * 0.198_912_37;
            x7 += x5 * 0.382_683_43;
            x5 -= x7 * 0.198_912_37;
            x0 = xt - x6;
            xt += x6;
            x[1] = (xt + x7) * 0.509_795_6;
            x[2] = (x4 + x3) * 0.541_196_1;
            x[3] = (x0 - x5) * 0.601_344_9;
            x[5] = (x0 + x5) * 0.899_976_2;
            x[6] = (x4 - x3) * 1.306_563;
            x[7] = (xt - x7) * 2.562_915_5;
        }
        let mut y = k;
        for i in 0..7 {
            g[y] = t[0][i];
            g[y + 18] = t[2][i] + t[3][i] + t[3][i + 1];
            g[y + 2 * 18] = t[1][i] + t[1][i + 1];
            g[y + 3 * 18] = t[2][i + 1] + t[3][i] + t[3][i + 1];
            y += 4 * 18;
        }
        g[y] = t[0][7];
        g[y + 18] = t[2][7] + t[3][7];
        g[y + 2 * 18] = t[1][7];
        g[y + 3 * 18] = t[3][7];
    }
}

fn scale_pcm(s: f32) -> f32 {
    s * (1.0 / 32768.0)
}

fn synth_pair(pcm: &mut [f32], d: usize, nch: usize, z: &[f32], zb: usize) {
    let at = |k: usize| z[zb + k * 64];
    let mut a = (at(14) - at(0)) * 29.0;
    a += (at(1) + at(13)) * 213.0;
    a += (at(12) - at(2)) * 459.0;
    a += (at(3) + at(11)) * 2037.0;
    a += (at(10) - at(4)) * 5153.0;
    a += (at(5) + at(9)) * 6574.0;
    a += (at(8) - at(6)) * 37489.0;
    a += at(7) * 75038.0;
    pcm[d] = scale_pcm(a);

    let at = |k: usize| z[zb + 2 + k * 64];
    let mut a = at(14) * 104.0;
    a += at(12) * 1567.0;
    a += at(10) * 9727.0;
    a += at(8) * 64019.0;
    a += at(6) * -9975.0;
    a += at(4) * -45.0;
    a += at(2) * 146.0;
    a += at(0) * -5.0;
    pcm[d + 16 * nch] = scale_pcm(a);
}

/// One pair of subband sample rows: `g[xl..]` holds the left channel and `g[xl + 576..]` the
/// right one; `lins[lb..]` is the working window.
fn synth(
    g: &[f32],
    xl: usize,
    pcm: &mut [f32],
    dl: usize,
    nch: usize,
    lins: &mut [f32],
    lb: usize,
) {
    let xr = xl + 576 * (nch - 1);
    let dr = dl + (nch - 1);
    let zl = lb + 15 * 64;

    lins[zl + 4 * 15] = g[xl + 18 * 16];
    lins[zl + 4 * 15 + 1] = g[xr + 18 * 16];
    lins[zl + 4 * 15 + 2] = g[xl];
    lins[zl + 4 * 15 + 3] = g[xr];

    lins[zl + 4 * 31] = g[xl + 1 + 18 * 16];
    lins[zl + 4 * 31 + 1] = g[xr + 1 + 18 * 16];
    lins[zl + 4 * 31 + 2] = g[xl + 1];
    lins[zl + 4 * 31 + 3] = g[xr + 1];

    synth_pair(pcm, dr, nch, lins, lb + 4 * 15 + 1);
    synth_pair(pcm, dr + 32 * nch, nch, lins, lb + 4 * 15 + 64 + 1);
    synth_pair(pcm, dl, nch, lins, lb + 4 * 15);
    synth_pair(pcm, dl + 32 * nch, nch, lins, lb + 4 * 15 + 64);

    let mut w = 0usize;
    for i in (0..15usize).rev() {
        let mut a = [0f32; 4];
        let mut b = [0f32; 4];
        lins[zl + 4 * i] = g[xl + 18 * (31 - i)];
        lins[zl + 4 * i + 1] = g[xr + 18 * (31 - i)];
        lins[zl + 4 * i + 2] = g[xl + 1 + 18 * (31 - i)];
        lins[zl + 4 * i + 3] = g[xr + 1 + 18 * (31 - i)];
        lins[zl + 4 * (i + 16)] = g[xl + 1 + 18 * (1 + i)];
        lins[zl + 4 * (i + 16) + 1] = g[xr + 1 + 18 * (1 + i)];
        lins[zl + 4 * i + 2 - 64] = g[xl + 18 * (1 + i)];
        lins[zl + 4 * i + 3 - 64] = g[xr + 18 * (1 + i)];

        // S0(0) S2(1) S1(2) S2(3) S1(4) S2(5) S1(6) S2(7)
        for k in 0..8usize {
            let w0 = SYNTH_WIN[w];
            let w1 = SYNTH_WIN[w + 1];
            w += 2;
            let vz = zl + 4 * i - k * 64;
            let vy = zl + 4 * i - (15 - k) * 64;
            for j in 0..4 {
                let z = lins[vz + j];
                let y = lins[vy + j];
                let bb = z * w1 + y * w0;
                let aa = if k % 2 == 1 {
                    y * w1 - z * w0
                } else {
                    z * w0 - y * w1
                };
                if k == 0 {
                    b[j] = bb;
                    a[j] = aa;
                } else {
                    b[j] += bb;
                    a[j] += aa;
                }
            }
        }
        pcm[dr + (15 - i) * nch] = scale_pcm(a[1]);
        pcm[dr + (17 + i) * nch] = scale_pcm(b[1]);
        pcm[dl + (15 - i) * nch] = scale_pcm(a[0]);
        pcm[dl + (17 + i) * nch] = scale_pcm(b[0]);
        pcm[dr + (47 - i) * nch] = scale_pcm(a[3]);
        pcm[dr + (49 + i) * nch] = scale_pcm(b[3]);
        pcm[dl + (47 - i) * nch] = scale_pcm(a[2]);
        pcm[dl + (49 + i) * nch] = scale_pcm(b[2]);
    }
}

// ----- decoder state -----

struct Decoder {
    header: Option<Hdr>,
    free_format_bytes: usize,
    mdct_overlap: Vec<f32>,
    qmf_state: Vec<f32>,
    reserv: Vec<u8>,
}

impl Decoder {
    fn new() -> Self {
        Decoder {
            header: None,
            free_format_bytes: 0,
            mdct_overlap: vec![0.0; 2 * 9 * 32],
            qmf_state: vec![0.0; 15 * 2 * 32],
            reserv: Vec::new(),
        }
    }

    fn reset(&mut self) {
        *self = Decoder::new();
    }

    fn synth_granule(&mut self, grbuf: &mut [f32], nch: usize, pcm: &mut [f32]) {
        for ch in 0..nch {
            dct_ii(&mut grbuf[576 * ch..576 * ch + 576], 18);
        }
        let mut lins = vec![0f32; (18 + 15) * 64];
        lins[..15 * 64].copy_from_slice(&self.qmf_state);
        for i in (0..18).step_by(2) {
            synth(grbuf, i, pcm, 32 * nch * i, nch, &mut lins, i * 64);
        }
        if nch == 1 {
            for i in (0..15 * 64).step_by(2) {
                self.qmf_state[i] = lins[18 * 64 + i];
            }
        } else {
            self.qmf_state
                .copy_from_slice(&lins[18 * 64..18 * 64 + 15 * 64]);
        }
    }

    /// Decode one Layer III frame (`frame` includes the header). Returns the interleaved
    /// samples, or an empty vector when the bit reservoir is not yet filled.
    fn decode_frame(&mut self, frame: &[u8]) -> Result<Vec<f32>> {
        let h = hdr4(frame);
        if layer_bits(&h) != 1 {
            return Err(DsmlError::unsupported(
                "MP3: only MPEG Layer III is supported (this stream is Layer I or II)",
            ));
        }
        self.header = Some(h);
        let nch = if is_mono(&h) { 1 } else { 2 };
        let mut bs = Bs::new(&frame[HDR_SIZE..]);
        if is_crc(&h) {
            bs.get(16);
        }
        let mut gr = [GrInfo::default(); 4];
        let Some(main_data_begin) = read_side_info(&mut bs, &mut gr, &h) else {
            self.reset();
            return Ok(Vec::new());
        };
        if bs.pos > bs.limit {
            self.reset();
            return Ok(Vec::new());
        }
        // Restore the bit reservoir.
        let side_end = bs.pos / 8;
        let have = self.reserv.len().min(main_data_begin);
        let mut maindata = Vec::with_capacity(have + frame.len());
        maindata.extend_from_slice(&self.reserv[self.reserv.len() - have..]);
        maindata.extend_from_slice(&frame[HDR_SIZE + side_end.min(frame.len() - HDR_SIZE)..]);
        let success = self.reserv.len() >= main_data_begin;
        let mut bs = Bs::new(&maindata);

        let granules = if mpeg1(&h) { 2 } else { 1 };
        let mut out = Vec::new();
        if success {
            out = vec![0f32; 576 * nch * granules];
            let my_sr = my_sample_rate(&h);
            // Per-channel scalefactors of the previous granule. MPEG-1 granule 1 copies
            // bands from granule 0 when its scfsi bits are set, so this must live for the
            // whole frame, not one granule.
            let mut ist_pos = [[0u8; 40]; 2];
            for igr in 0..granules {
                let mut grbuf = vec![0f32; 2 * 576];
                let mut scf = [0f32; 40];
                let gri = &gr[igr * nch..igr * nch + nch];
                for ch in 0..nch {
                    let limit = bs.pos + gri[ch].part_23_length as usize;
                    decode_scalefactors(&h, &mut ist_pos[ch], &mut bs, &gri[ch], &mut scf, ch);
                    huffman(
                        &mut grbuf[576 * ch..576 * ch + 576],
                        &mut bs,
                        &gri[ch],
                        &scf,
                        limit,
                    );
                }
                if nch == 2 && i_stereo(&h) {
                    intensity_stereo(&mut grbuf, &mut ist_pos[1], &gri[0], &gri[1], &h);
                } else if nch == 2 && is_ms_stereo(&h) {
                    midside_stereo(&mut grbuf, 0, 576);
                }
                for (ch, g) in gri.iter().enumerate() {
                    let mut aa_bands = 31;
                    let n_long_bands =
                        (if g.mixed_block_flag != 0 { 2 } else { 0 }) << (my_sr == 2) as usize;
                    let gb = &mut grbuf[576 * ch..576 * ch + 576];
                    if g.n_short_sfb != 0 {
                        aa_bands = n_long_bands as i32 - 1;
                        reorder(
                            &mut gb[n_long_bands * 18..],
                            &g.sfbtab[(g.n_long_sfb as usize).min(g.sfbtab.len())..],
                        );
                    }
                    antialias(gb, aa_bands);
                    imdct_gr(
                        gb,
                        &mut self.mdct_overlap[288 * ch..288 * ch + 288],
                        g.block_type,
                        n_long_bands,
                    );
                    change_sign(gb);
                }
                let pcm = &mut out[576 * nch * igr..576 * nch * (igr + 1)];
                self.synth_granule(&mut grbuf, nch, pcm);
            }
        }
        // Save the reservoir.
        let pos = bs.pos.div_ceil(8).min(maindata.len());
        let start = pos.max(maindata.len().saturating_sub(MAX_BITRESERVOIR_BYTES));
        self.reserv = maindata[start..].to_vec();
        Ok(out)
    }
}

// ----- stream parsing -----

fn hdr_is_null_or_tag(b: &[u8]) -> bool {
    (b.len() >= 4 && b[..4] == [0, 0, 0, 0]) || (b.len() == 128 && &b[..3] == b"TAG")
}

fn match_frame(data: &[u8], frame_bytes0: usize) -> bool {
    let h = hdr4(data);
    let mut i = 0usize;
    for nmatch in 0..MAX_FRAME_SYNC_MATCHES {
        let hi = hdr4(&data[i..]);
        let fb = frame_bytes(&hi, frame_bytes0) + hdr_padding(&hi);
        if fb == 0 {
            return false;
        }
        i += fb;
        if i + HDR_SIZE > data.len() {
            return nmatch > 0;
        }
        if hdr_is_null_or_tag(&data[i..]) {
            return nmatch > 0;
        }
        if !hdr_compare(&h, &data[i..]) {
            return false;
        }
    }
    true
}

/// Find the next frame at or after `data[0]`: returns (offset, frame length with padding).
fn find_frame(data: &[u8], free_format_bytes: &mut usize) -> Option<(usize, usize)> {
    let n = data.len();
    let mut i = 0usize;
    while i + HDR_SIZE < n {
        if hdr_valid(&data[i..]) {
            let h = hdr4(&data[i..]);
            let mut fbytes = frame_bytes(&h, *free_format_bytes);
            let mut frame_and_padding = fbytes + hdr_padding(&h);
            let mut k = HDR_SIZE;
            while fbytes == 0
                && k < MAX_FREE_FORMAT_FRAME_SIZE
                && i + 2 * k < n.saturating_sub(HDR_SIZE)
            {
                if hdr_compare(&h, &data[i + k..]) {
                    let fb = k - hdr_padding(&h);
                    let nextfb = fb + hdr_padding(&hdr4(&data[i + k..]));
                    if i + k + nextfb + HDR_SIZE > n || !hdr_compare(&h, &data[i + k + nextfb..]) {
                        k += 1;
                        continue;
                    }
                    frame_and_padding = k;
                    fbytes = fb;
                    *free_format_bytes = fb;
                }
                k += 1;
            }
            if (fbytes != 0 && i + frame_and_padding <= n && match_frame(&data[i..], fbytes))
                || (i == 0 && frame_and_padding == n)
            {
                return Some((i, frame_and_padding));
            }
            *free_format_bytes = 0;
        }
        i += 1;
    }
    None
}

fn skip_id3v2(b: &[u8]) -> usize {
    if b.len() > 10 && &b[..3] == b"ID3" && b[5] & 15 == 0 && b[6..10].iter().all(|&x| x < 0x80) {
        let mut size = ((b[6] as usize) << 21)
            | ((b[7] as usize) << 14)
            | ((b[8] as usize) << 7)
            | b[9] as usize;
        size += 10;
        if b[5] & 16 != 0 {
            size += 10; // footer
        }
        size.min(b.len())
    } else {
        0
    }
}

/// Gapless information from a Xing/Info frame with a LAME extension.
struct XingInfo {
    delay: usize,
    padding: usize,
}

/// If `frame` is a Xing/Info (or VBRI) header frame, return its gapless info.
fn xing_info(frame: &[u8]) -> Option<XingInfo> {
    let h = hdr4(frame);
    let side = if mpeg1(&h) {
        if is_mono(&h) {
            17
        } else {
            32
        }
    } else if is_mono(&h) {
        9
    } else {
        17
    };
    let off = HDR_SIZE + side + if is_crc(&h) { 2 } else { 0 };
    let tag = frame.get(off..off + 4)?;
    if tag == b"VBRI" || frame.get(HDR_SIZE + 32..HDR_SIZE + 36) == Some(b"VBRI") {
        return Some(XingInfo {
            delay: 0,
            padding: 0,
        });
    }
    if tag != b"Xing" && tag != b"Info" {
        return None;
    }
    let flags = u32::from_be_bytes(frame.get(off + 4..off + 8)?.try_into().ok()?);
    let mut p = off + 8;
    for bit in [1u32, 2, 4] {
        if flags & bit != 0 {
            p += if bit == 4 { 100 } else { 4 };
        }
    }
    if flags & 8 != 0 {
        p += 4;
    }
    // LAME extension: 9-byte encoder string, ..., delay/padding at offset 21.
    let mut info = XingInfo {
        delay: 0,
        padding: 0,
    };
    if let Some(d) = frame.get(p + 21..p + 24) {
        if frame
            .get(p..p + 4)
            .map(|s| s.iter().all(|c| c.is_ascii_graphic() || *c == b' '))
            == Some(true)
            && frame[p] != 0
        {
            info.delay = ((d[0] as usize) << 4) | (d[1] as usize >> 4);
            info.padding = (((d[1] & 15) as usize) << 8) | d[2] as usize;
        }
    }
    Some(info)
}

/// Decode an MP3 file (MPEG-1/2/2.5 Layer III) to interleaved `f32` samples in `[-1, 1]`.
///
/// When the first frame is a Xing/Info header with LAME gapless information, the encoder
/// delay (plus the 529-sample decoder delay) is removed from the start and the padding from
/// the end, as `minimp3_ex`, `ffmpeg` and `lame --decode` do.
pub fn read_mp3(bytes: &[u8]) -> Result<Audio> {
    let mut p = skip_id3v2(bytes);
    let mut dec = Decoder::new();
    let mut samples: Vec<f32> = Vec::new();
    let mut fmt: Option<(u32, u16)> = None;
    let mut first = true;
    let mut gapless: Option<XingInfo> = None;
    while p + HDR_SIZE < bytes.len() {
        let rest = &bytes[p..];
        // Fast path: the next frame continues the current stream.
        let mut found = None;
        if let Some(h) = dec.header {
            if hdr_compare(&h, rest) {
                let hh = hdr4(rest);
                let fs = frame_bytes(&hh, dec.free_format_bytes) + hdr_padding(&hh);
                if fs != 0
                    && fs <= rest.len()
                    && (fs == rest.len()
                        || (fs + HDR_SIZE <= rest.len() && hdr_compare(&hh, &rest[fs..]))
                        || hdr_is_null_or_tag(&rest[fs..]))
                {
                    found = Some((0, fs));
                }
            }
        }
        if found.is_none() {
            let ff = dec.free_format_bytes;
            dec.reset();
            dec.free_format_bytes = ff;
            found = find_frame(rest, &mut dec.free_format_bytes);
        }
        let Some((off, len)) = found else { break };
        let frame = &rest[off..off + len];
        p += off + len;
        if len <= HDR_SIZE {
            continue;
        }
        let h = hdr4(frame);
        if first {
            first = false;
            if let Some(x) = xing_info(frame) {
                gapless = Some(x);
                dec.header = Some(h);
                continue;
            }
        }
        let ch = if is_mono(&h) { 1u16 } else { 2 };
        let sr = sample_rate_hz(&h);
        match fmt {
            None => fmt = Some((sr, ch)),
            Some(f) if f != (sr, ch) => {
                return Err(DsmlError::unsupported(
                    "MP3: sample rate or channel count changes mid-stream",
                ))
            }
            _ => {}
        }
        let pcm = dec.decode_frame(frame)?;
        if samples.len() + pcm.len() > MAX_SAMPLES {
            return Err(DsmlError::resource("MP3: too many samples"));
        }
        samples.extend_from_slice(&pcm);
    }
    let Some((sample_rate, channels)) = fmt else {
        return Err(DsmlError::serialization(
            "invalid MP3: no Layer III frames found",
        ));
    };
    if let Some(g) = gapless {
        if g.delay != 0 || g.padding != 0 {
            let c = channels as usize;
            let start = ((g.delay + 529) * c).min(samples.len());
            let end_trim = (g.padding.saturating_sub(529) * c).min(samples.len() - start);
            samples.truncate(samples.len() - end_trim);
            samples.drain(..start);
        }
    }
    Ok(Audio {
        sample_rate,
        channels,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_fields() {
        // MPEG-1 Layer III, 128 kbit/s, 44.1 kHz, joint stereo.
        let h: Hdr = [0xFF, 0xFB, 0x90, 0x44];
        assert!(hdr_valid(&h));
        assert_eq!(bitrate_kbps(&h), 128);
        assert_eq!(sample_rate_hz(&h), 44100);
        assert_eq!(frame_samples(&h), 1152);
        assert_eq!(frame_bytes(&h, 0), 417);
        // MPEG-2 Layer III, 64 kbit/s, 22.05 kHz, mono.
        let h: Hdr = [0xFF, 0xF3, 0x80, 0xC0];
        assert_eq!(sample_rate_hz(&h), 22050);
        assert_eq!(bitrate_kbps(&h), 64);
        assert_eq!(frame_samples(&h), 576);
    }

    #[test]
    fn rejects_garbage_and_layer2() {
        assert!(read_mp3(b"").is_err());
        assert!(read_mp3(&[0u8; 5000]).is_err());
        let mut x = 12345u32;
        let noise: Vec<u8> = (0..20000)
            .map(|_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
                (x >> 16) as u8
            })
            .collect();
        let _ = read_mp3(&noise); // must not panic
                                  // A run of valid Layer II headers with zero payload.
        let h = [0xFF, 0xFD, 0x90, 0x44];
        let len = frame_bytes(&h, 0);
        let mut s = Vec::new();
        for _ in 0..4 {
            s.extend_from_slice(&h);
            s.resize(s.len() + len - 4, 0);
        }
        assert!(read_mp3(&s).is_err());
    }

    #[test]
    fn fuzzed_valid_headers_never_panic() {
        // Valid Layer III frame headers followed by pseudo-random payload.
        let mut x = 99u32;
        for hdr in [
            [0xFF, 0xFB, 0x90, 0x44],
            [0xFF, 0xF3, 0x80, 0xC0],
            [0xFF, 0xE3, 0x40, 0x10],
        ] {
            let len = frame_bytes(&hdr, 0);
            let mut s = Vec::new();
            for _ in 0..30 {
                s.extend_from_slice(&hdr);
                for _ in 0..len - 4 {
                    x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    s.push((x >> 24) as u8);
                }
            }
            if let Ok(a) = read_mp3(&s) {
                assert!(a.samples.iter().all(|v| v.is_finite()));
            }
        }
    }
}
