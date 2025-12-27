//! Loom concurrency tests for seize.
//!
//! Note: Full loom testing would require replacing std atomics with loom atomics
//! throughout the crate. These tests provide basic concurrent correctness checks.

#![cfg(loom)]

use loom::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};
use loom::sync::Arc;
use loom::thread;
use std::ptr;

/// Test basic concurrent access pattern that mimics how seize is used.
/// This doesn't use seize directly (loom requires its own atomics) but
/// tests the kind of concurrent patterns seize enables.
#[test]
fn concurrent_ptr_swap() {
    loom::model(|| {
        let ptr = Arc::new(AtomicPtr::new(Box::into_raw(Box::new(1usize))));
        let count = Arc::new(AtomicUsize::new(0));

        let handles: Vec<_> = (0..2)
            .map(|_| {
                let ptr = ptr.clone();
                let count = count.clone();
                thread::spawn(move || {
                    // Simulate protect + swap + retire pattern
                    let old = ptr.swap(Box::into_raw(Box::new(2usize)), Ordering::AcqRel);
                    if !old.is_null() {
                        // Simulate deferred free
                        count.fetch_add(1, Ordering::Relaxed);
                        unsafe { drop(Box::from_raw(old)) };
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }

        // Clean up final pointer
        let final_ptr = ptr.load(Ordering::Acquire);
        if !final_ptr.is_null() {
            unsafe { drop(Box::from_raw(final_ptr)) };
        }

        // At least one swap should have succeeded
        assert!(count.load(Ordering::Relaxed) >= 1);
    });
}

/// Test compare-exchange pattern used in lock-free data structures.
#[test]
fn concurrent_cas() {
    loom::model(|| {
        let counter = Arc::new(AtomicUsize::new(0));

        let handles: Vec<_> = (0..2)
            .map(|_| {
                let counter = counter.clone();
                thread::spawn(move || {
                    // Try to increment via CAS
                    loop {
                        let current = counter.load(Ordering::Acquire);
                        if counter
                            .compare_exchange(
                                current,
                                current + 1,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_ok()
                        {
                            break;
                        }
                    }
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }

        assert_eq!(counter.load(Ordering::Acquire), 2);
    });
}

/// Test the publish-subscribe pattern (one writer, multiple readers).
#[test]
fn publish_subscribe() {
    loom::model(|| {
        let data = Arc::new(AtomicPtr::new(ptr::null_mut::<usize>()));
        let ready = Arc::new(AtomicUsize::new(0));

        // Writer thread
        let data_w = data.clone();
        let ready_w = ready.clone();
        let writer = thread::spawn(move || {
            let value = Box::into_raw(Box::new(42usize));
            data_w.store(value, Ordering::Release);
            ready_w.store(1, Ordering::Release);
        });

        // Reader thread
        let data_r = data.clone();
        let ready_r = ready.clone();
        let reader = thread::spawn(move || {
            // Spin until ready
            while ready_r.load(Ordering::Acquire) == 0 {
                loom::thread::yield_now();
            }

            let ptr = data_r.load(Ordering::Acquire);
            if !ptr.is_null() {
                let val = unsafe { *ptr };
                assert_eq!(val, 42);
            }
        });

        writer.join().unwrap();
        reader.join().unwrap();

        // Clean up
        let ptr = data.load(Ordering::Acquire);
        if !ptr.is_null() {
            unsafe { drop(Box::from_raw(ptr)) };
        }
    });
}
