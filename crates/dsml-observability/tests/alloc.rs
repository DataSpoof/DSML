//! The tracking allocator, installed for real. CI also runs this file under Miri.
use dsml_observability::alloc::{
    allocation_count, current_bytes, peak_bytes, reset_peak, TrackingAllocator,
};

#[global_allocator]
static ALLOC: TrackingAllocator = TrackingAllocator;

#[test]
fn counts_what_a_program_allocates() {
    reset_peak();
    let (before, count) = (current_bytes(), allocation_count());
    let mut v = std::hint::black_box(vec![7u8; 1 << 20]);
    assert!(current_bytes() + 4096 >= before + (1 << 20));
    assert!(allocation_count() > count);
    v.resize(3 << 20, 9); // grows, so the data moves to a new block
    assert!(v[..1 << 20].iter().step_by(4099).all(|&b| b == 7) && v[2 << 20] == 9);
    assert!(peak_bytes() + 4096 >= before + (3 << 20));
    drop(v);
    // the test harness allocates a little in other threads, so leave some room
    assert!(
        current_bytes() < before + (1 << 20),
        "memory was not given back"
    );
}
