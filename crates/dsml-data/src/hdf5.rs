//! HDF5 reader for numeric datasets, std-only.
//!
//! Covers the files h5py and the HDF5 C library write by default and with `libver="latest"`:
//!
//! * superblock versions 0–3, object header versions 1 and 2 (with continuation blocks);
//! * old-style groups (symbol table, v1 B-tree, local heap), compact new-style groups
//!   (link messages) and dense groups (fractal heap + v2 B-tree name index up to one level
//!   deep); hard links are followed, soft and external links are skipped;
//! * compact, contiguous and chunked layouts (layout messages v3, v4 and the HDF5 2.0 v5);
//!   chunk indexes:
//!   v1 B-tree, single chunk, implicit and (non-paged) fixed array;
//! * filters: deflate, shuffle and Fletcher-32;
//! * fixed-point (8–64 bit, signed or unsigned) and IEEE floating-point (32/64 bit) data in
//!   either byte order, returned as `f64`.
//!
//! Filtered fractal heaps, extensible-array and v2 B-tree chunk indexes (datasets with
//! unlimited dimensions), SZIP / third-party filters, and compound, string, enum and
//! variable-length types are rejected with an `Unsupported` error. Attributes are not read.
//! Every address and size is checked against the file.

use dsml_core::compress::zlib_decompress;
use dsml_core::{DsmlError, Result};
use std::collections::BTreeMap;

const SIG: &[u8; 8] = b"\x89HDF\r\n\x1a\n";
const MAX_BYTES: usize = 1 << 31;

fn bad(msg: impl std::fmt::Display) -> DsmlError {
    DsmlError::serialization(format!("invalid HDF5 file: {msg}"))
}
fn unsup(msg: impl std::fmt::Display) -> DsmlError {
    DsmlError::unsupported(format!("HDF5: {msg}"))
}

/// A dataset read into memory.
#[derive(Clone, Debug, PartialEq)]
pub struct Hdf5Dataset {
    pub shape: Vec<usize>,
    /// Row-major values.
    pub data: Vec<f64>,
    /// Element type, e.g. `"i32"`, `"u8"`, `"f64"`.
    pub dtype: String,
}

impl Hdf5Dataset {
    /// The dataset as a matrix: 1-D becomes a column, 2-D keeps its shape.
    pub fn to_matrix(&self) -> Result<dsml_core::Matrix> {
        match self.shape.as_slice() {
            [n] => dsml_core::Matrix::from_vec(*n, 1, self.data.clone()),
            [r, c] => dsml_core::Matrix::from_vec(*r, *c, self.data.clone()),
            s => Err(DsmlError::invalid(format!(
                "dataset of shape {s:?} is not 1-D or 2-D"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DType {
    float: bool,
    signed: bool,
    big_endian: bool,
    size: usize,
}

impl DType {
    fn name(&self) -> String {
        let k = if self.float {
            "f"
        } else if self.signed {
            "i"
        } else {
            "u"
        };
        format!("{k}{}", self.size * 8)
    }
    fn decode(&self, b: &[u8]) -> f64 {
        let mut le = [0u8; 8];
        if self.big_endian {
            for (i, &x) in b.iter().rev().enumerate() {
                le[i] = x;
            }
        } else {
            le[..b.len()].copy_from_slice(b);
        }
        let u = u64::from_le_bytes(le);
        match (self.float, self.size) {
            (true, 4) => f32::from_bits(u as u32) as f64,
            (true, _) => f64::from_bits(u),
            (false, s) if self.signed => {
                let shift = 64 - 8 * s as u32;
                ((u << shift) as i64 >> shift) as f64
            }
            _ => u as f64,
        }
    }
}

enum Layout {
    Compact(Vec<u8>),
    Contiguous {
        addr: u64,
        size: u64,
    },
    ChunkedV1 {
        btree: u64,
        chunk: Vec<usize>,
    },
    Single {
        addr: u64,
        size: u64,
        mask: u32,
        chunk: Vec<usize>,
    },
    Implicit {
        addr: u64,
        chunk: Vec<usize>,
    },
    FixedArray {
        addr: u64,
        chunk: Vec<usize>,
    },
}

#[derive(Clone, Copy)]
enum Filter {
    Deflate,
    Shuffle(usize),
    Fletcher,
}

/// An open HDF5 file.
pub struct Hdf5File {
    d: Vec<u8>,
    so: usize,
    sl: usize,
    base: u64,
    root: u64,
    /// Root group symbol-table (B-tree, heap) from a v0/v1 superblock's cached entry.
    root_stab: Option<(u64, u64)>,
}

struct Message<'a> {
    ty: u16,
    data: &'a [u8],
}

impl Hdf5File {
    /// Parse the superblock of an in-memory HDF5 file.
    pub fn from_bytes(d: Vec<u8>) -> Result<Hdf5File> {
        let mut at = 0usize;
        loop {
            if d.get(at..at + 8) == Some(SIG.as_slice()) {
                break;
            }
            at = if at == 0 { 512 } else { at * 2 };
            if at + 8 > d.len() {
                return Err(bad("no HDF5 signature"));
            }
        }
        let v = *d.get(at + 8).ok_or_else(|| bad("truncated superblock"))?;
        let mut f = Hdf5File {
            d,
            so: 8,
            sl: 8,
            base: 0,
            root: 0,
            root_stab: None,
        };
        match v {
            0 | 1 => {
                f.so = f.byte(at + 13)? as usize;
                f.sl = f.byte(at + 14)? as usize;
                let mut p = at + 24 + if v == 1 { 4 } else { 0 };
                f.check_sizes()?;
                f.base = f.off(&mut p)?;
                p += 3 * f.so; // free space, end of file, driver info
                let _name = f.off(&mut p)?;
                f.root = f.off(&mut p)?;
                let cache = f.u32(p)?;
                p += 8;
                if cache == 1 {
                    let mut q = p;
                    let bt = f.off(&mut q)?;
                    let heap = f.off(&mut q)?;
                    f.root_stab = Some((bt, heap));
                }
            }
            2 | 3 => {
                f.so = f.byte(at + 9)? as usize;
                f.sl = f.byte(at + 10)? as usize;
                f.check_sizes()?;
                let mut p = at + 12;
                f.base = f.off(&mut p)?;
                p += 2 * f.so; // superblock extension, end of file
                f.root = f.off(&mut p)?;
            }
            v => return Err(unsup(format!("superblock version {v}"))),
        }
        Ok(f)
    }

    /// Open an HDF5 file from disk.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Hdf5File> {
        Self::from_bytes(std::fs::read(path)?)
    }

    fn check_sizes(&self) -> Result<()> {
        if ![2, 4, 8].contains(&self.so) || ![2, 4, 8].contains(&self.sl) {
            return Err(bad("unsupported offset or length size"));
        }
        Ok(())
    }
    fn byte(&self, p: usize) -> Result<u8> {
        self.d
            .get(p)
            .copied()
            .ok_or_else(|| bad("read past the end"))
    }
    fn uint(&self, p: usize, n: usize) -> Result<u64> {
        let b = self
            .d
            .get(p..p.checked_add(n).ok_or_else(|| bad("offset overflow"))?)
            .ok_or_else(|| bad("read past the end"))?;
        Ok(b.iter().rev().fold(0u64, |a, &x| (a << 8) | x as u64))
    }
    fn u16(&self, p: usize) -> Result<u16> {
        Ok(self.uint(p, 2)? as u16)
    }
    fn u32(&self, p: usize) -> Result<u32> {
        Ok(self.uint(p, 4)? as u32)
    }
    fn off(&self, p: &mut usize) -> Result<u64> {
        let v = self.uint(*p, self.so)?;
        *p += self.so;
        Ok(v)
    }
    fn len(&self, p: &mut usize) -> Result<u64> {
        let v = self.uint(*p, self.sl)?;
        *p += self.sl;
        Ok(v)
    }
    fn undefined(&self, a: u64) -> bool {
        self.so < 8 && a == (1u64 << (8 * self.so)) - 1 || a == u64::MAX
    }
    fn addr(&self, a: u64) -> Result<usize> {
        let x = a
            .checked_add(self.base)
            .filter(|&x| (x as usize) < self.d.len())
            .ok_or_else(|| bad(format!("address {a:#x} outside the file")))?;
        Ok(x as usize)
    }
    fn slice(&self, a: u64, n: u64) -> Result<&[u8]> {
        let s = self.addr(a)?;
        let n = usize::try_from(n).map_err(|_| bad("size too large"))?;
        self.d
            .get(s..s.checked_add(n).ok_or_else(|| bad("size overflow"))?)
            .ok_or_else(|| bad("block extends past the end of the file"))
    }

    // ------------------------------------------------------------ object headers

    fn messages(&self, addr: u64) -> Result<Vec<Message<'_>>> {
        let p = self.addr(addr)?;
        let mut out = vec![];
        let mut blocks: Vec<(usize, usize, bool)> = vec![]; // (start, end, v2)
        if self.d.get(p..p + 4) == Some(b"OHDR".as_slice()) {
            let flags = self.byte(p + 5)?;
            let mut q = p + 6;
            if flags & 0x20 != 0 {
                q += 16;
            }
            if flags & 0x10 != 0 {
                q += 4;
            }
            let w = 1usize << (flags & 3);
            let size = self.uint(q, w)? as usize;
            q += w;
            blocks.push((q, q + size, true));
            let creation_order = flags & 4 != 0;
            let mut i = 0;
            while i < blocks.len() {
                if i > 64 {
                    return Err(bad("too many object header continuation blocks"));
                }
                let (mut q, end, _) = blocks[i];
                while q + 4 <= end {
                    let ty = self.byte(q)? as u16;
                    let size = self.u16(q + 1)? as usize;
                    q += 4 + if creation_order { 2 } else { 0 };
                    let data = self
                        .d
                        .get(q..q + size)
                        .ok_or_else(|| bad("message past the end"))?;
                    q += size;
                    if ty == 0x10 {
                        let mut c = 0;
                        let a = self.uint_at(data, &mut c, self.so)?;
                        let l = self.uint_at(data, &mut c, self.sl)? as usize;
                        let s = self.addr(a)?;
                        if self.d.get(s..s + 4) != Some(b"OCHK".as_slice()) {
                            return Err(bad("bad continuation block signature"));
                        }
                        blocks.push((s + 4, s + l - 4, true));
                    } else {
                        out.push(Message { ty, data });
                    }
                }
                i += 1;
            }
            return Ok(out);
        }
        if self.byte(p)? != 1 {
            return Err(unsup(format!("object header version {}", self.byte(p)?)));
        }
        let n = self.u16(p + 2)? as usize;
        let size = self.u32(p + 8)? as usize;
        blocks.push((p + 16, p + 16 + size, false));
        let mut i = 0;
        while i < blocks.len() && out.len() < n {
            if i > 64 {
                return Err(bad("too many object header continuation blocks"));
            }
            let (mut q, end, _) = blocks[i];
            while q + 8 <= end {
                let ty = self.u16(q)?;
                let size = self.u16(q + 2)? as usize;
                let data = self
                    .d
                    .get(q + 8..q + 8 + size)
                    .ok_or_else(|| bad("message past the end"))?;
                q += 8 + size;
                if ty == 0x10 {
                    let mut c = 0;
                    let a = self.uint_at(data, &mut c, self.so)?;
                    let l = self.uint_at(data, &mut c, self.sl)? as usize;
                    let s = self.addr(a)?;
                    blocks.push((s, s + l, false));
                } else {
                    out.push(Message { ty, data });
                }
            }
            i += 1;
        }
        Ok(out)
    }

    fn uint_at(&self, d: &[u8], p: &mut usize, n: usize) -> Result<u64> {
        let b = d.get(*p..*p + n).ok_or_else(|| bad("truncated message"))?;
        *p += n;
        Ok(b.iter().rev().fold(0u64, |a, &x| (a << 8) | x as u64))
    }

    // ------------------------------------------------------------ groups

    /// Children of the group at `addr`: name → object header address.
    fn children(&self, addr: u64, stab: Option<(u64, u64)>) -> Result<BTreeMap<String, u64>> {
        let msgs = self.messages(addr)?;
        let mut out = BTreeMap::new();
        let mut stab = stab;
        for m in &msgs {
            match m.ty {
                0x11 => {
                    let mut p = 0;
                    let bt = self.uint_at(m.data, &mut p, self.so)?;
                    let heap = self.uint_at(m.data, &mut p, self.so)?;
                    stab = Some((bt, heap));
                }
                0x06 => {
                    if let Some((name, a)) = self.link(m.data)? {
                        out.insert(name, a);
                    }
                }
                0x02 => {
                    // Link info: a defined fractal-heap address means dense storage.
                    let d = m.data;
                    let flags = *d.get(1).ok_or_else(|| bad("truncated link info"))?;
                    let mut p = 2 + if flags & 1 != 0 { 8 } else { 0 };
                    let heap = self.uint_at(d, &mut p, self.so)?;
                    let names = self.uint_at(d, &mut p, self.so)?;
                    if !self.undefined(heap) {
                        self.dense_links(heap, names, &mut out)?;
                    }
                }
                _ => {}
            }
        }
        if let Some((bt, heap)) = stab {
            self.symbol_table(bt, heap, &mut out, 0)?;
        }
        Ok(out)
    }

    fn link(&self, d: &[u8]) -> Result<Option<(String, u64)>> {
        let flags = *d.get(1).ok_or_else(|| bad("truncated link"))?;
        let mut p = 2;
        let ty = if flags & 8 != 0 {
            p += 1;
            d[p - 1]
        } else {
            0
        };
        if flags & 4 != 0 {
            p += 8;
        }
        if flags & 0x10 != 0 {
            p += 1;
        }
        let nl = self.uint_at(d, &mut p, 1 << (flags & 3))? as usize;
        let name = d.get(p..p + nl).ok_or_else(|| bad("truncated link name"))?;
        p += nl;
        let name = String::from_utf8_lossy(name).into_owned();
        if ty != 0 {
            return Ok(None); // soft or external link
        }
        Ok(Some((name, self.uint_at(d, &mut p, self.so)?)))
    }

    /// Links of a dense group: heap IDs from the v2 B-tree name index (depth ≤ 1), objects
    /// from the fractal heap's direct blocks.
    fn dense_links(&self, heap: u64, index: u64, out: &mut BTreeMap<String, u64>) -> Result<()> {
        // Fractal heap header.
        let h = self.addr(heap)?;
        if self.d.get(h..h + 4) != Some(b"FRHP".as_slice()) {
            return Err(bad("bad fractal heap signature"));
        }
        let id_len = self.u16(h + 5)? as usize;
        let filters_len = self.u16(h + 7)?;
        if filters_len != 0 {
            return Err(unsup("filtered fractal heaps"));
        }
        let mut q = h + 10 + 4; // flags, max managed object size
        q += self.sl + self.so + self.sl + self.so; // huge-object id, huge B-tree, free space, manager
        q += 8 * self.sl; // managed/allocated space, iterator, counts and sizes
        let width = self.u16(q)? as usize;
        q += 2;
        let start = self.len(&mut q)? as usize;
        let max_direct = self.len(&mut q)? as usize;
        let max_heap_bits = self.u16(q)? as usize;
        q += 4; // max heap size, starting rows
        let root = self.off(&mut q)?;
        let rows = self.u16(q)? as usize;
        if width == 0 || start == 0 || !start.is_power_of_two() || !max_direct.is_power_of_two() {
            return Err(bad("invalid fractal heap geometry"));
        }
        let off_bytes = max_heap_bits.div_ceil(8);
        let row_size = |r: usize| if r == 0 { start } else { start << (r - 1) };
        let max_direct_rows = (max_direct.trailing_zeros() - start.trailing_zeros()) as usize + 2;
        // Collect direct blocks as (heap offset, file position, size).
        let mut blocks: Vec<(usize, usize, usize)> = vec![];
        let mut stack: Vec<(u64, usize, usize)> = vec![]; // (indirect addr, rows, depth)
        if rows == 0 {
            if !self.undefined(root) {
                let b = self.addr(root)?;
                let boff = self.uint(b + 5 + self.so, off_bytes)? as usize;
                blocks.push((boff, b, start));
            }
        } else {
            stack.push((root, rows, 0));
        }
        while let Some((a, nrows, depth)) = stack.pop() {
            if depth > 16 || blocks.len() > 1 << 20 {
                return Err(bad("fractal heap too deep"));
            }
            let b = self.addr(a)?;
            if self.d.get(b..b + 4) != Some(b"FHIB".as_slice()) {
                return Err(bad("bad fractal heap indirect block"));
            }
            let mut e = b + 5 + self.so + off_bytes;
            for r in 0..nrows {
                for _ in 0..width {
                    let child = self.off(&mut e)?;
                    if self.undefined(child) {
                        continue;
                    }
                    if r < max_direct_rows {
                        let c = self.addr(child)?;
                        if self.d.get(c..c + 4) != Some(b"FHDB".as_slice()) {
                            return Err(bad("bad fractal heap direct block"));
                        }
                        let boff = self.uint(c + 5 + self.so, off_bytes)? as usize;
                        blocks.push((boff, c, row_size(r)));
                    } else {
                        let sub = (row_size(r).trailing_zeros() as usize)
                            .saturating_sub((start * width).trailing_zeros() as usize)
                            + 1;
                        stack.push((child, sub, depth + 1));
                    }
                }
            }
        }
        // v2 B-tree of link names (type 5 records: 4-byte hash + heap ID).
        let t = self.addr(index)?;
        if self.d.get(t..t + 4) != Some(b"BTHD".as_slice()) {
            return Err(bad("bad v2 B-tree header"));
        }
        let node_size = self.u32(t + 6)? as usize;
        let rec = self.u16(t + 10)? as usize;
        let depth = self.u16(t + 12)?;
        let mut q = t + 16;
        let root_node = self.off(&mut q)?;
        let root_n = self.u16(q)? as usize;
        if rec < 4 + id_len {
            return Err(bad("v2 B-tree record too small"));
        }
        let mut leaves: Vec<(u64, usize)> = vec![];
        match depth {
            0 => leaves.push((root_node, root_n)),
            1 => {
                let max_leaf = (node_size - 10) / rec;
                let w = (64 - (max_leaf as u64).leading_zeros() as usize).div_ceil(8);
                let n = self.addr(root_node)?;
                if self.d.get(n..n + 4) != Some(b"BTIN".as_slice()) {
                    return Err(bad("bad v2 B-tree internal node"));
                }
                // Internal records also carry links.
                for i in 0..root_n {
                    self.heap_link(n + 6 + i * rec + 4, id_len, off_bytes, &blocks, out)?;
                }
                let mut c = n + 6 + root_n * rec;
                for _ in 0..=root_n {
                    let a = self.off(&mut c)?;
                    let k = self.uint(c, w)? as usize;
                    c += w;
                    leaves.push((a, k));
                }
            }
            _ => return Err(unsup("dense groups with a v2 B-tree deeper than one level")),
        }
        for (a, k) in leaves {
            let n = self.addr(a)?;
            if self.d.get(n..n + 4) != Some(b"BTLF".as_slice()) {
                return Err(bad("bad v2 B-tree leaf"));
            }
            for i in 0..k {
                self.heap_link(n + 6 + i * rec + 4, id_len, off_bytes, &blocks, out)?;
            }
        }
        Ok(())
    }

    fn heap_link(
        &self,
        id_at: usize,
        id_len: usize,
        off_bytes: usize,
        blocks: &[(usize, usize, usize)],
        out: &mut BTreeMap<String, u64>,
    ) -> Result<()> {
        let kind = (self.byte(id_at)? >> 4) & 3;
        if kind != 0 {
            return Err(unsup("huge or tiny fractal heap objects"));
        }
        let off = self.uint(id_at + 1, off_bytes)? as usize;
        let len_bytes = id_len.saturating_sub(1 + off_bytes).clamp(1, 8);
        let len = self.uint(id_at + 1 + off_bytes, len_bytes)? as usize;
        let &(boff, pos, _) = blocks
            .iter()
            .find(|&&(b, _, s)| off >= b && off < b + s)
            .ok_or_else(|| bad("heap object outside every direct block"))?;
        let s = pos + (off - boff);
        let msg = self
            .d
            .get(s..s + len)
            .ok_or_else(|| bad("heap object past the end"))?;
        if let Some((name, a)) = self.link(msg)? {
            out.insert(name, a);
        }
        Ok(())
    }

    fn symbol_table(
        &self,
        node: u64,
        heap: u64,
        out: &mut BTreeMap<String, u64>,
        depth: usize,
    ) -> Result<()> {
        if depth > 32 {
            return Err(bad("group B-tree too deep"));
        }
        let h = self.addr(heap)?;
        if self.d.get(h..h + 4) != Some(b"HEAP".as_slice()) {
            return Err(bad("bad local heap signature"));
        }
        let mut q = h + 8;
        let seg_size = self.len(&mut q)?;
        let _free = self.len(&mut q)?;
        let seg = self.off(&mut q)?;
        let heap_data = self.slice(seg, seg_size)?;
        let p = self.addr(node)?;
        if self.d.get(p..p + 4) != Some(b"TREE".as_slice()) {
            return Err(bad("bad group B-tree signature"));
        }
        let level = self.byte(p + 5)?;
        let used = self.u16(p + 6)? as usize;
        let mut q = p + 8 + 2 * self.so;
        q += self.sl; // key 0
        for _ in 0..used {
            let child = self.off(&mut q)?;
            q += self.sl;
            if level > 0 {
                self.symbol_table(child, heap, out, depth + 1)?;
                continue;
            }
            let s = self.addr(child)?;
            if self.d.get(s..s + 4) != Some(b"SNOD".as_slice()) {
                return Err(bad("bad symbol node signature"));
            }
            let n = self.u16(s + 6)? as usize;
            let mut e = s + 8;
            for _ in 0..n {
                let name_off = self.off(&mut e)? as usize;
                let obj = self.off(&mut e)?;
                e += 24;
                let rest = heap_data
                    .get(name_off..)
                    .ok_or_else(|| bad("link name outside the heap"))?;
                let end = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                out.insert(String::from_utf8_lossy(&rest[..end]).into_owned(), obj);
            }
        }
        Ok(())
    }

    fn resolve(&self, path: &str) -> Result<u64> {
        let mut addr = self.root;
        let mut stab = self.root_stab;
        for part in path.split('/').filter(|s| !s.is_empty()) {
            let kids = self.children(addr, stab)?;
            addr = *kids
                .get(part)
                .ok_or_else(|| DsmlError::invalid(format!("no HDF5 object `{path}`")))?;
            stab = None;
        }
        Ok(addr)
    }

    /// Paths of every dataset in the file, depth-first.
    pub fn datasets(&self) -> Result<Vec<String>> {
        let mut out = vec![];
        let mut seen = std::collections::BTreeSet::new();
        self.walk(
            self.root,
            self.root_stab,
            String::new(),
            &mut out,
            &mut seen,
            0,
        )?;
        Ok(out)
    }

    fn walk(
        &self,
        addr: u64,
        stab: Option<(u64, u64)>,
        prefix: String,
        out: &mut Vec<String>,
        seen: &mut std::collections::BTreeSet<u64>,
        depth: usize,
    ) -> Result<()> {
        if depth > 64 || !seen.insert(addr) {
            return Ok(());
        }
        for (name, a) in self.children(addr, stab)? {
            let path = format!("{prefix}/{name}");
            let msgs = self.messages(a)?;
            if msgs.iter().any(|m| m.ty == 0x08) {
                out.push(path);
            } else if msgs.iter().any(|m| matches!(m.ty, 0x11 | 0x06 | 0x02)) {
                self.walk(a, None, path, out, seen, depth + 1)?;
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------ datasets

    /// Read the dataset at `path` (e.g. `"/grp/values"`).
    pub fn read(&self, path: &str) -> Result<Hdf5Dataset> {
        let msgs = self.messages(self.resolve(path)?)?;
        let find = |t: u16| msgs.iter().find(|m| m.ty == t).map(|m| m.data);
        let shape =
            self.dataspace(find(0x01).ok_or_else(|| bad("dataset without a dataspace"))?)?;
        let dt = self.datatype(find(0x03).ok_or_else(|| bad("dataset without a datatype"))?)?;
        let layout = self.layout(find(0x08).ok_or_else(|| bad("dataset without a layout"))?)?;
        let filters = match find(0x0B) {
            Some(d) => self.filters(d)?,
            None => vec![],
        };
        let n: usize = shape
            .iter()
            .try_fold(1usize, |a, &x| a.checked_mul(x))
            .ok_or_else(|| bad("dataset too large"))?;
        let bytes = n
            .checked_mul(dt.size)
            .filter(|&b| b <= MAX_BYTES)
            .ok_or_else(|| DsmlError::resource("HDF5 dataset too large"))?;
        let raw = self.raw(&layout, &shape, dt.size, &filters, bytes)?;
        Ok(Hdf5Dataset {
            data: raw.chunks_exact(dt.size).map(|c| dt.decode(c)).collect(),
            shape,
            dtype: dt.name(),
        })
    }

    fn dataspace(&self, d: &[u8]) -> Result<Vec<usize>> {
        let version = *d.first().ok_or_else(|| bad("empty dataspace"))?;
        let rank = *d.get(1).ok_or_else(|| bad("truncated dataspace"))? as usize;
        let mut p = match version {
            1 => 8,
            2 => {
                if d.get(3) == Some(&2) {
                    return Ok(vec![0]); // null dataspace
                }
                4
            }
            v => return Err(unsup(format!("dataspace version {v}"))),
        };
        (0..rank)
            .map(|_| Ok(self.uint_at(d, &mut p, self.sl)? as usize))
            .collect()
    }

    fn datatype(&self, d: &[u8]) -> Result<DType> {
        if d.len() < 8 {
            return Err(bad("truncated datatype"));
        }
        let class = d[0] & 15;
        let bits = d[1];
        let size = u32::from_le_bytes(d[4..8].try_into().expect("4")) as usize;
        match class {
            0 if [1, 2, 4, 8].contains(&size) => Ok(DType {
                float: false,
                signed: bits & 8 != 0,
                big_endian: bits & 1 != 0,
                size,
            }),
            1 if size == 4 || size == 8 => {
                if bits & 0x40 != 0 {
                    return Err(unsup("VAX floating point"));
                }
                Ok(DType {
                    float: true,
                    signed: true,
                    big_endian: bits & 1 != 0,
                    size,
                })
            }
            c => Err(unsup(format!(
                "datatype class {c} of size {size} (only integers and 32/64-bit floats)"
            ))),
        }
    }

    fn layout(&self, d: &[u8]) -> Result<Layout> {
        let version = *d.first().ok_or_else(|| bad("empty layout"))?;
        let class = *d.get(1).ok_or_else(|| bad("truncated layout"))?;
        let mut p = 2;
        match (version, class) {
            (3..=5, 0) => {
                let n = self.uint_at(d, &mut p, 2)? as usize;
                Ok(Layout::Compact(
                    d.get(p..p + n)
                        .ok_or_else(|| bad("truncated compact data"))?
                        .to_vec(),
                ))
            }
            (3..=5, 1) => Ok(Layout::Contiguous {
                addr: self.uint_at(d, &mut p, self.so)?,
                size: self.uint_at(d, &mut p, self.sl)?,
            }),
            (3, 2) => {
                let dims = *d.get(p).ok_or_else(|| bad("truncated layout"))? as usize;
                p += 1;
                let btree = self.uint_at(d, &mut p, self.so)?;
                let mut chunk: Vec<usize> = (0..dims)
                    .map(|_| Ok(self.uint_at(d, &mut p, 4)? as usize))
                    .collect::<Result<_>>()?;
                chunk.pop(); // element size
                Ok(Layout::ChunkedV1 { btree, chunk })
            }
            (4 | 5, 2) => {
                let flags = *d.get(p).ok_or_else(|| bad("truncated layout"))?;
                let dims = *d.get(p + 1).ok_or_else(|| bad("truncated layout"))? as usize;
                let w = *d.get(p + 2).ok_or_else(|| bad("truncated layout"))? as usize;
                p += 3;
                let mut chunk: Vec<usize> = (0..dims)
                    .map(|_| Ok(self.uint_at(d, &mut p, w)? as usize))
                    .collect::<Result<_>>()?;
                chunk.pop();
                let index = *d.get(p).ok_or_else(|| bad("truncated layout"))?;
                p += 1;
                match index {
                    1 => {
                        let (size, mask) = if flags & 2 != 0 {
                            (
                                Some(self.uint_at(d, &mut p, self.sl)?),
                                self.uint_at(d, &mut p, 4)? as u32,
                            )
                        } else {
                            (None, 0)
                        };
                        Ok(Layout::Single {
                            addr: self.uint_at(d, &mut p, self.so)?,
                            size: size.unwrap_or(u64::MAX),
                            mask,
                            chunk,
                        })
                    }
                    2 => Ok(Layout::Implicit {
                        addr: self.uint_at(d, &mut p, self.so)?,
                        chunk,
                    }),
                    3 => {
                        p += 1; // page bits
                        Ok(Layout::FixedArray {
                            addr: self.uint_at(d, &mut p, self.so)?,
                            chunk,
                        })
                    }
                    4 => Err(unsup("extensible-array chunk index (unlimited dimension)")),
                    5 => Err(unsup("v2 B-tree chunk index")),
                    i => Err(bad(format!("unknown chunk index type {i}"))),
                }
            }
            (v, c) => Err(unsup(format!("layout version {v} class {c}"))),
        }
    }

    fn filters(&self, d: &[u8]) -> Result<Vec<Filter>> {
        let version = *d.first().ok_or_else(|| bad("empty filter pipeline"))?;
        let n = *d.get(1).ok_or_else(|| bad("truncated filter pipeline"))? as usize;
        let mut p = if version == 1 { 8 } else { 2 };
        let mut out = vec![];
        for _ in 0..n {
            let id = self.uint_at(d, &mut p, 2)? as u16;
            let name_len = if version == 1 || id >= 256 {
                self.uint_at(d, &mut p, 2)? as usize
            } else {
                0
            };
            let _flags = self.uint_at(d, &mut p, 2)?;
            let nv = self.uint_at(d, &mut p, 2)? as usize;
            p += if version == 1 {
                name_len.div_ceil(8) * 8
            } else {
                name_len
            };
            let vals: Vec<u64> = (0..nv)
                .map(|_| self.uint_at(d, &mut p, 4))
                .collect::<Result<_>>()?;
            if version == 1 && nv % 2 == 1 {
                p += 4;
            }
            out.push(match id {
                1 => Filter::Deflate,
                2 => Filter::Shuffle(vals.first().copied().unwrap_or(1) as usize),
                3 => Filter::Fletcher,
                id => {
                    return Err(unsup(format!(
                        "filter {id} (only deflate, shuffle, fletcher32)"
                    )))
                }
            });
        }
        Ok(out)
    }

    fn unfilter(
        &self,
        mut b: Vec<u8>,
        filters: &[Filter],
        mask: u32,
        limit: usize,
    ) -> Result<Vec<u8>> {
        for (i, f) in filters.iter().enumerate().rev() {
            if mask & (1 << i) != 0 {
                continue;
            }
            b = match *f {
                Filter::Deflate => zlib_decompress(&b, limit)?,
                Filter::Fletcher => {
                    if b.len() < 4 {
                        return Err(bad("chunk shorter than its checksum"));
                    }
                    b.truncate(b.len() - 4);
                    b
                }
                Filter::Shuffle(k) => {
                    if k <= 1 {
                        b
                    } else {
                        let n = b.len() / k;
                        let mut o = b.clone();
                        for j in 0..k {
                            for i in 0..n {
                                o[i * k + j] = b[j * n + i];
                            }
                        }
                        o
                    }
                }
            };
        }
        Ok(b)
    }

    fn raw(
        &self,
        layout: &Layout,
        shape: &[usize],
        esize: usize,
        filters: &[Filter],
        bytes: usize,
    ) -> Result<Vec<u8>> {
        let mut out = vec![0u8; bytes];
        let (chunk, chunks): (&Vec<usize>, Vec<(Vec<usize>, Vec<u8>)>) = match layout {
            Layout::Compact(b) => {
                let n = bytes.min(b.len());
                out[..n].copy_from_slice(&b[..n]);
                return Ok(out);
            }
            Layout::Contiguous { addr, size } => {
                if self.undefined(*addr) {
                    return Ok(out); // never written: fill value (zeros)
                }
                let b = self.slice(*addr, (*size).min(bytes as u64))?;
                out[..b.len()].copy_from_slice(b);
                return Ok(out);
            }
            Layout::ChunkedV1 { btree, chunk } => {
                let mut v = vec![];
                self.chunk_btree(*btree, shape.len(), filters, chunk, esize, &mut v, 0)?;
                (chunk, v)
            }
            Layout::Single {
                addr,
                size,
                mask,
                chunk,
            } => {
                let cb = chunk.iter().product::<usize>() * esize;
                let stored = if *size == u64::MAX { cb as u64 } else { *size };
                let b = self.slice(*addr, stored)?.to_vec();
                (
                    chunk,
                    vec![(vec![0; shape.len()], self.unfilter(b, filters, *mask, cb)?)],
                )
            }
            Layout::Implicit { addr, chunk } => {
                let cb = chunk.iter().product::<usize>() * esize;
                let grid = grid(shape, chunk);
                let mut v = vec![];
                for (i, c) in grid.into_iter().enumerate() {
                    v.push((c, self.slice(*addr + (i * cb) as u64, cb as u64)?.to_vec()));
                }
                (chunk, v)
            }
            Layout::FixedArray { addr, chunk } => (
                chunk,
                self.fixed_array(*addr, shape, chunk, esize, filters)?,
            ),
        };
        let rank = shape.len();
        let cb = chunk.iter().product::<usize>() * esize;
        for (origin, data) in chunks {
            if data.len() < cb {
                return Err(bad("chunk smaller than its declared size"));
            }
            // Copy each contiguous row (last dimension) of the chunk into place.
            let rows: usize = chunk[..rank - 1].iter().product();
            for r in 0..rows {
                let mut idx = vec![0usize; rank];
                let mut rem = r;
                for k in (0..rank - 1).rev() {
                    idx[k] = rem % chunk[k];
                    rem /= chunk[k];
                }
                let pos: Vec<usize> = (0..rank).map(|k| origin[k] + idx[k]).collect();
                if (0..rank - 1).any(|k| pos[k] >= shape[k]) || origin[rank - 1] >= shape[rank - 1]
                {
                    continue;
                }
                let width = chunk[rank - 1].min(shape[rank - 1] - origin[rank - 1]);
                let mut dst = 0usize;
                for k in 0..rank {
                    dst = dst * shape[k] + pos[k];
                }
                let src = r * chunk[rank - 1];
                out[dst * esize..(dst + width) * esize]
                    .copy_from_slice(&data[src * esize..(src + width) * esize]);
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn chunk_btree(
        &self,
        node: u64,
        rank: usize,
        filters: &[Filter],
        chunk: &[usize],
        esize: usize,
        out: &mut Vec<(Vec<usize>, Vec<u8>)>,
        depth: usize,
    ) -> Result<()> {
        if depth > 32 {
            return Err(bad("chunk B-tree too deep"));
        }
        let p = self.addr(node)?;
        if self.d.get(p..p + 4) != Some(b"TREE".as_slice()) || self.byte(p + 4)? != 1 {
            return Err(bad("bad chunk B-tree node"));
        }
        let level = self.byte(p + 5)?;
        let used = self.u16(p + 6)? as usize;
        let mut q = p + 8 + 2 * self.so;
        let cb = chunk.iter().product::<usize>() * esize;
        for _ in 0..used {
            let size = self.u32(q)? as u64;
            let mask = self.u32(q + 4)?;
            q += 8;
            let origin: Vec<usize> = (0..rank)
                .map(|k| Ok(self.uint(q + 8 * k, 8)? as usize))
                .collect::<Result<_>>()?;
            q += 8 * (rank + 1);
            let child = self.off(&mut q)?;
            if level > 0 {
                self.chunk_btree(child, rank, filters, chunk, esize, out, depth + 1)?;
            } else {
                let b = self.slice(child, size)?.to_vec();
                out.push((origin, self.unfilter(b, filters, mask, cb)?));
            }
        }
        Ok(())
    }

    fn fixed_array(
        &self,
        addr: u64,
        shape: &[usize],
        chunk: &[usize],
        esize: usize,
        filters: &[Filter],
    ) -> Result<Vec<(Vec<usize>, Vec<u8>)>> {
        let p = self.addr(addr)?;
        if self.d.get(p..p + 4) != Some(b"FAHD".as_slice()) {
            return Err(bad("bad fixed array header signature"));
        }
        let client = self.byte(p + 5)?;
        let entry = self.byte(p + 6)? as usize;
        let page_bits = self.byte(p + 7)?;
        let mut q = p + 8;
        let n = self.len(&mut q)? as usize;
        let block = self.off(&mut q)?;
        if n > (1usize << page_bits) {
            return Err(unsup("paged fixed-array chunk index"));
        }
        let b = self.addr(block)?;
        if self.d.get(b..b + 4) != Some(b"FADB".as_slice()) {
            return Err(bad("bad fixed array data block signature"));
        }
        let mut q = b + 6 + self.so;
        let cb = chunk.iter().product::<usize>() * esize;
        let grid = grid(shape, chunk);
        if grid.len() != n {
            return Err(bad("fixed array size does not match the chunk grid"));
        }
        let mut out = vec![];
        for origin in grid {
            let start = q;
            let a = self.off(&mut q)?;
            let (size, mask) = if client == 1 {
                let w = entry - self.so - 4;
                let s = self.uint(q, w)?;
                (s, self.u32(q + w)?)
            } else {
                (cb as u64, 0)
            };
            q = start + entry;
            if self.undefined(a) {
                continue;
            }
            let raw = self.slice(a, size)?.to_vec();
            out.push((origin, self.unfilter(raw, filters, mask, cb)?));
        }
        Ok(out)
    }
}

/// Chunk origins in row-major order.
fn grid(shape: &[usize], chunk: &[usize]) -> Vec<Vec<usize>> {
    let counts: Vec<usize> = shape
        .iter()
        .zip(chunk)
        .map(|(&s, &c)| s.div_ceil(c.max(1)))
        .collect();
    let total: usize = counts.iter().product();
    (0..total)
        .map(|mut i| {
            let mut o = vec![0; shape.len()];
            for k in (0..shape.len()).rev() {
                o[k] = (i % counts[k]) * chunk[k];
                i /= counts[k];
            }
            o
        })
        .collect()
}

/// Read one dataset from an HDF5 file on disk.
pub fn read_hdf5(path: impl AsRef<std::path::Path>, dataset: &str) -> Result<Hdf5Dataset> {
    Hdf5File::open(path)?.read(dataset)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_scalar_types() {
        let i16be = DType {
            float: false,
            signed: true,
            big_endian: true,
            size: 2,
        };
        assert_eq!(i16be.decode(&[0xFF, 0xFE]), -2.0);
        let u32le = DType {
            float: false,
            signed: false,
            big_endian: false,
            size: 4,
        };
        assert_eq!(u32le.decode(&[1, 0, 0, 0x80]), 2147483649.0);
        let f32le = DType {
            float: true,
            signed: true,
            big_endian: false,
            size: 4,
        };
        assert_eq!(f32le.decode(&1.5f32.to_le_bytes()), 1.5);
    }

    #[test]
    fn chunk_grid_is_row_major() {
        assert_eq!(
            grid(&[5, 4], &[2, 3]),
            vec![
                vec![0, 0],
                vec![0, 3],
                vec![2, 0],
                vec![2, 3],
                vec![4, 0],
                vec![4, 3]
            ]
        );
    }

    #[test]
    fn rejects_non_hdf5() {
        assert!(Hdf5File::from_bytes(b"not hdf5".to_vec()).is_err());
        assert!(Hdf5File::from_bytes(vec![0; 4096]).is_err());
    }
}
