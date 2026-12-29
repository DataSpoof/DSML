//! Reuse of large `f32` buffers.
//!
//! A training step allocates and frees the same large arrays again and again. The system
//! allocator returns such blocks to the operating system, which then has to clear every page at
//! the next use. Buffers handed back with [`give`] are kept (at most [`LIMIT`] values in total)
//! and returned by [`take`] for the next request of the same length.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, OnceLock};

/// Shorter buffers come from the system allocator, which is fast for them.
const MIN: usize = 4096;
/// Most values kept for reuse (256 MB).
pub const LIMIT: usize = 64 << 20;

#[derive(Default)]
struct Shelf {
    by_len: HashMap<usize, Vec<Vec<f32>>>,
    held: usize,
}

fn shelf() -> MutexGuard<'static, Shelf> {
    static SHELF: OnceLock<Mutex<Shelf>> = OnceLock::new();
    let m = SHELF.get_or_init(Default::default);
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A buffer of `n` values with **arbitrary contents**: write every element before reading it.
pub fn take(n: usize) -> Vec<f32> {
    if n >= MIN {
        let mut s = shelf();
        if let Some(v) = s.by_len.get_mut(&n).and_then(Vec::pop) {
            s.held -= n;
            return v;
        }
    }
    vec![0.0; n]
}

/// A buffer of `n` zeros.
pub fn zeroed(n: usize) -> Vec<f32> {
    if n < MIN {
        return vec![0.0; n];
    }
    let mut v = take(n);
    v.fill(0.0);
    v
}

/// A copy of `src`.
pub fn copy_of(src: &[f32]) -> Vec<f32> {
    if src.len() < MIN {
        return src.to_vec();
    }
    let mut v = take(src.len());
    v.copy_from_slice(src);
    v
}

/// Hand a buffer back for reuse.
pub fn give(v: Vec<f32>) {
    let n = v.len();
    if !(MIN..=LIMIT).contains(&n) || v.capacity() > n + n / 4 {
        return;
    }
    let mut s = shelf();
    if s.held + n > LIMIT {
        // sizes have changed: start again rather than keep buffers nobody asks for
        *s = Shelf::default();
    }
    s.held += n;
    s.by_len.entry(n).or_default().push(v);
}

/// Free all buffers kept for reuse.
pub fn release() {
    *shelf() = Shelf::default();
}

/// A buffer that goes back for reuse when it is dropped.
#[derive(Debug)]
pub struct Scratch(pub Vec<f32>);
impl Drop for Scratch {
    fn drop(&mut self) {
        give(std::mem::take(&mut self.0));
    }
}
impl std::ops::Deref for Scratch {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.0
    }
}
impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn buffers_are_reused_and_zeroed() {
        let n = 123_457; // a length no other test uses
        give(vec![7.0; n]);
        assert_eq!(take(n), vec![7.0; n]);
        drop(Scratch(vec![7.0; n]));
        assert_eq!(zeroed(n), vec![0.0; n]);
        assert_eq!(copy_of(&vec![2.0; n]), vec![2.0; n]);
        assert_eq!(take(10).len(), 10);
    }
}
