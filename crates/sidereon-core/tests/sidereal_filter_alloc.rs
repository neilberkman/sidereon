//! A phase-bin output that the allocator refuses is refused before any of its
//! memory is written.

use std::alloc::{GlobalAlloc, Layout, System};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

use sidereon_core::astro::time::Duration;
use sidereon_core::sidereal::{sidereal_filter, SiderealFilterError, SiderealFilterOptions};

const BINS: usize = 1_000_000;

static LARGE: AtomicUsize = AtomicUsize::new(0);
static FIRST: AtomicPtr<u64> = AtomicPtr::new(null_mut());
/// The first eight bytes of the first large block when the second was asked for.
static WRITTEN: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Grants one block of `BINS` bytes or more, zeroed, and refuses the next ones.
struct OneLargeBlock;

unsafe impl GlobalAlloc for OneLargeBlock {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() < BINS {
            return System.alloc(layout);
        }
        if LARGE.fetch_add(1, Ordering::SeqCst) == 0 {
            let block = System.alloc_zeroed(layout);
            FIRST.store(block.cast(), Ordering::SeqCst);
            return block;
        }
        let first = FIRST.load(Ordering::SeqCst);
        if !first.is_null() {
            WRITTEN.store(first.read() as usize, Ordering::SeqCst);
        }
        null_mut()
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout);
    }
}

#[global_allocator]
static GLOBAL: OneLargeBlock = OneLargeBlock;

#[test]
fn refused_phase_bins_leave_the_granted_memory_untouched() {
    let period = Duration::from_nanos(BINS as i128 * 1_000_000_000);
    let result = sidereal_filter(&[1.0, 2.0], period, SiderealFilterOptions::default());
    assert_eq!(
        result,
        Err(SiderealFilterError::InvalidInput {
            field: "period",
            reason: "too many phase bins",
        })
    );
    assert_eq!(LARGE.load(Ordering::SeqCst), 2);
    assert_eq!(WRITTEN.load(Ordering::SeqCst), 0);
}
