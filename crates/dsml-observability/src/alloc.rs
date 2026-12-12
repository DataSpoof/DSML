//! Allocation tracking. Install in a binary with
//!
//! ```ignore
//! #[global_allocator]
//! static ALLOC: dsml_observability::alloc::TrackingAllocator = dsml_observability::alloc::TrackingAllocator;
//! ```
//!
//! then read [`current_bytes`], [`peak_bytes`] and [`allocation_count`] to measure the
//! memory footprint of a training run (peak resident memory benchmark metric).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static COUNT: AtomicUsize = AtomicUsize::new(0);

/// A `GlobalAlloc` that forwards to the system allocator and counts bytes.
pub struct TrackingAllocator;

#[allow(unsafe_code)]
// SAFETY: every method forwards unchanged to `System`, which upholds the
// `GlobalAlloc` contract; we only update atomic counters around the calls.
unsafe impl GlobalAlloc for TrackingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: same layout contract as the caller's.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
            COUNT.fetch_add(1, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` was allocated by `System` with this layout.
        unsafe { System.dealloc(ptr, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }
}

/// Bytes currently allocated (only meaningful when the allocator is installed).
pub fn current_bytes() -> usize {
    CURRENT.load(Ordering::Relaxed)
}
/// Peak bytes allocated since start or the last [`reset_peak`].
pub fn peak_bytes() -> usize {
    PEAK.load(Ordering::Relaxed)
}
/// Number of allocations performed.
pub fn allocation_count() -> usize {
    COUNT.load(Ordering::Relaxed)
}
/// Reset the peak to the current value.
pub fn reset_peak() {
    PEAK.store(CURRENT.load(Ordering::Relaxed), Ordering::Relaxed);
}
