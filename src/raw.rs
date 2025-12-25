//! Core Crystalline-L memory reclamation algorithm.
//!
//! This module implements the lock-free Crystalline-L algorithm from
//! "Crystalline: Fast and Memory Efficient Wait-Free Reclamation"
//! by Nikolaev & Ravindran (arXiv:2108.02763).
//!
//! ## Key Features
//!
//! - **Index-based reservations**: Each thread has MAX_IDX reservation slots
//! - **Dynamic batching**: try_retire() called periodically, not just at threshold
//! - **Era-based protection**: Birth eras allow skipping inactive threads
//! - **Asynchronous reclamation**: Any thread can reclaim any batch

use crate::header::{Header, INVPTR, REFC_PROTECT};
use crate::tls::ThreadLocal;
use crate::utils::CachePadded;

use std::cell::{Cell, UnsafeCell};
use std::num::NonZeroU64;
use std::ptr;
use std::sync::atomic::{self, AtomicPtr, AtomicU64, Ordering};

/// Default number of reservation slots per thread.
pub const DEFAULT_MAX_IDX: usize = 2;

/// Default frequency of try_retire() calls.
const DEFAULT_RETIRE_FREQ: usize = 120;

/// Default frequency of era advancement.
const DEFAULT_EPOCH_FREQ: u64 = 110;

/// Core collector managing memory reclamation state.
pub struct Collector<const MAX_IDX: usize = DEFAULT_MAX_IDX> {
    /// Global era clock, incremented periodically during allocation.
    pub(crate) epoch: AtomicU64,

    /// Per-thread reservation arrays (MAX_IDX slots per thread).
    reservations: ThreadLocal<CachePadded<Reservations<MAX_IDX>>>,

    /// Per-thread retirement batches.
    batches: ThreadLocal<UnsafeCell<CachePadded<Batch>>>,

    /// Per-thread allocation counter for era advancement.
    alloc_count: ThreadLocal<UnsafeCell<u64>>,

    /// Number of allocations before advancing the era.
    pub(crate) epoch_frequency: Option<NonZeroU64>,

    /// Frequency of try_retire() calls during retire().
    pub(crate) retire_freq: usize,
}

impl<const MAX_IDX: usize> Collector<MAX_IDX> {
    /// Create a new collector with default settings.
    pub fn new() -> Self {
        Self::with_config(NonZeroU64::new(DEFAULT_EPOCH_FREQ), DEFAULT_RETIRE_FREQ)
    }

    /// Create a collector with estimated thread count.
    pub fn with_threads(threads: usize, epoch_freq: NonZeroU64, retire_freq: usize) -> Self {
        Self {
            epoch: AtomicU64::new(1),
            reservations: ThreadLocal::with_capacity(threads),
            batches: ThreadLocal::with_capacity(threads),
            alloc_count: ThreadLocal::with_capacity(threads),
            epoch_frequency: Some(epoch_freq),
            retire_freq,
        }
    }

    /// Create a collector with custom configuration.
    pub fn with_config(epoch_freq: Option<NonZeroU64>, retire_freq: usize) -> Self {
        let cpus = std::thread::available_parallelism()
            .map(Into::into)
            .unwrap_or(1);

        Self {
            epoch: AtomicU64::new(1),
            reservations: ThreadLocal::with_capacity(cpus),
            batches: ThreadLocal::with_capacity(cpus),
            alloc_count: ThreadLocal::with_capacity(cpus),
            epoch_frequency: epoch_freq,
            retire_freq,
        }
    }

    /// Get the current global era.
    #[inline]
    #[allow(dead_code)]
    pub fn current_era(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// Allocate a birth era for a new object, potentially advancing the global era.
    #[inline]
    pub fn alloc_era(&self) -> u64 {
        // Safety: alloc_count is only accessed by the current thread
        let count_ptr = self.alloc_count.load().get();
        let count = unsafe { &mut *count_ptr };
        *count += 1;

        match self.epoch_frequency {
            Some(ref freq) if *count % freq.get() == 0 => {
                // Time to advance the era
                self.epoch.fetch_add(1, Ordering::Relaxed) + 1
            }
            Some(_) => self.epoch.load(Ordering::Relaxed),
            None => 0, // Era tracking disabled
        }
    }

    /// Pin a reservation slot, returning true if this is the first pin.
    ///
    /// The slot is marked as active (list = null instead of INVPTR).
    #[inline]
    pub fn pin(&self, index: usize) {
        debug_assert!(index < MAX_IDX, "index out of bounds");

        let reservations = self.reservations.load();
        let slot = &reservations.slots[index];

        // Increment guard count
        let guards = slot.guards.get();
        slot.guards.set(guards + 1);

        if guards == 0 {
            // First guard for this slot - mark as active
            // SeqCst: establish total order with fence in try_retire
            slot.list.store(ptr::null_mut(), Ordering::SeqCst);
        }
    }

    /// Unpin a reservation slot, traversing any accumulated nodes.
    #[inline]
    pub fn unpin(&self, index: usize) {
        debug_assert!(index < MAX_IDX, "index out of bounds");

        let reservations = self.reservations.load();
        let slot = &reservations.slots[index];

        let guards = slot.guards.get();
        slot.guards.set(guards - 1);

        if guards == 1 {
            // Last guard for this slot - mark as inactive and traverse
            // AcqRel: release critical section, acquire any new nodes
            let head = slot.list.swap(INVPTR, Ordering::AcqRel);

            if !head.is_null() && head != INVPTR {
                // Safety: head is a valid reservation list
                unsafe { self.traverse(head) };
            }
        }
    }

    /// The protect loop - safely load a pointer with era tracking.
    ///
    /// This implements the core Crystalline-L protection algorithm:
    /// 1. Load the pointer
    /// 2. Check if our era matches the global era
    /// 3. If not, update our era and retry
    #[inline]
    pub fn protect<T>(&self, index: usize, ptr: &AtomicPtr<T>) -> *mut T {
        if self.epoch_frequency.is_none() {
            // Era tracking disabled, but loads still need SeqCst for total order
            return ptr.load(Ordering::SeqCst);
        }

        let reservations = self.reservations.load();
        let slot = &reservations.slots[index];

        // Load our last recorded era
        let mut prev_era = slot.era.load(Ordering::Relaxed);

        loop {
            // SeqCst: participate in total order with retire's fence
            let loaded = ptr.load(Ordering::SeqCst);

            // Relaxed: we already have SeqCst above
            let curr_era = self.epoch.load(Ordering::Relaxed);

            if prev_era == curr_era {
                return loaded;
            }

            // Era changed - update and retry
            prev_era = self.update_era(index, curr_era);
        }
    }

    /// Update the era for a reservation slot, traversing any pending nodes.
    #[inline]
    fn update_era(&self, index: usize, mut curr_era: u64) -> u64 {
        let reservations = self.reservations.load();
        let slot = &reservations.slots[index];

        // If there are pending nodes, traverse them before updating era
        if !slot.list.load(Ordering::Relaxed).is_null() {
            let list = slot.list.swap(ptr::null_mut(), Ordering::AcqRel);

            if list != INVPTR && !list.is_null() {
                // Safety: list is a valid reservation list
                unsafe { self.traverse(list) };
            }

            // Re-read era after traversal
            curr_era = self.epoch.load(Ordering::Relaxed);
        }

        // SeqCst: establish total order with retire's fence
        slot.era.store(curr_era, Ordering::SeqCst);
        curr_era
    }

    /// Add a node to the retirement batch.
    ///
    /// # Safety
    ///
    /// - `header` must be a valid header pointer from a CrystallineBox allocation
    /// - The header must not have been retired before
    /// - The reclaim function must correctly handle the data type
    #[inline]
    pub unsafe fn retire(&self, header: *mut Header, reclaim: unsafe fn(*mut u8)) {
        debug_assert!(!header.is_null(), "attempted to retire null header");

        // Safety: batches are only accessed by the current thread
        let batch = unsafe { &mut *self.batches.load().get() };

        // Store the reclaim function
        // Safety: header is valid
        unsafe { (*header).set_reclaim(reclaim) };

        let first = batch.first.load(Ordering::Relaxed);

        if first.is_null() {
            // This is the REFS node (first in batch)
            batch.refs.store(header, Ordering::Relaxed);
            // Safety: header is valid
            unsafe { (*header).set_refc(REFC_PROTECT) };
            // min_birth initialized from this node's birth
        } else {
            // This is a SLOT node
            let refs = batch.refs.load(Ordering::Relaxed);
            // Safety: batch.refs is valid, header is valid
            unsafe {
                let refs_birth = (*refs).birth();
                let node_birth = (*header).birth();

                // Track minimum birth era in the batch
                if refs_birth > node_birth {
                    (*refs).set_birth(node_birth);
                }

                // Link into batch
                (*header).set_blink(refs); // SLOT points to REFS
                (*header).set_bnext(first); // Next in batch list
            }
        }

        batch.first.store(header, Ordering::Relaxed);
        batch.counter += 1;

        // Dynamic batching: try to retire periodically
        if batch.counter % self.retire_freq == 0 {
            let refs = batch.refs.load(Ordering::Relaxed);
            let first = batch.first.load(Ordering::Relaxed);
            // Point REFS.blink to first SLOT
            // Safety: batch.refs is valid
            unsafe { (*refs).set_blink(first) };
            self.try_retire(batch);
        }
    }

    /// Attempt to retire nodes in the batch.
    ///
    /// This is the core retirement algorithm from the paper.
    pub fn try_retire(&self, batch: &mut Batch) {
        // SeqCst fence establishes total order with pin operations
        atomic::fence(Ordering::SeqCst);

        let first = batch.first.load(Ordering::Relaxed);
        if first.is_null() {
            return;
        }

        // Check if we have enough nodes for active threads
        let thread_count = self.reservations.threads.load(Ordering::Relaxed);
        if batch.counter <= thread_count {
            return;
        }

        let refs = batch.refs.load(Ordering::Relaxed);

        // Safety: batch is not empty
        let min_birth = unsafe { (*refs).birth() };
        let mut last = first;

        // First pass: find slots that need nodes and record them
        for reservation in self.reservations.iter() {
            for slot in &reservation.slots {
                // Skip inactive slots
                if slot.list.load(Ordering::Relaxed) == INVPTR {
                    continue;
                }

                // Skip slots with era behind batch's minimum birth
                if slot.era.load(Ordering::Relaxed) < min_birth {
                    continue;
                }

                // Check if we have enough nodes
                if last == refs {
                    return; // Not enough nodes, try later
                }

                // Record slot for second pass
                // Safety: last is valid, slot is valid
                unsafe {
                    (*last).set_slot(slot as *const _ as *const ());
                    last = (*last).bnext();
                }
            }
        }

        // Acquire fence pairs with release in slot updates
        atomic::fence(Ordering::Acquire);

        // Second pass: attach nodes to reservation lists
        let mut curr = first;
        // Start with negative protection value (will be added to refc which has REFC_PROTECT)
        // Use wrapping negation to handle the large value
        let mut active_count: i64 = (REFC_PROTECT as i64).wrapping_neg();

        while curr != last {
            // Safety: slot was set in first pass
            let slot = unsafe { &*((*curr).slot() as *const Reservation) };

            loop {
                // Acquire: get current list head
                let prev = slot.list.load(Ordering::Acquire);

                // Thread became inactive, skip
                if prev == INVPTR {
                    break;
                }

                // Set next pointer for reservation list
                // Safety: curr is valid
                unsafe {
                    (*curr).store_next(prev, Ordering::Relaxed);
                }

                // Release: publish new head
                match slot.list.compare_exchange_weak(
                    prev,
                    curr,
                    Ordering::Release,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        active_count += 1;
                        break;
                    }
                    Err(_) => {
                        // Lost race, acquire new head and retry
                        atomic::fence(Ordering::Acquire);
                        continue;
                    }
                }
            }

            // Safety: curr is valid
            curr = unsafe { (*curr).bnext() };
        }

        // Update reference count
        // Safety: refs node holds the reference count
        // Safety: refs is valid
        unsafe {
            let refc = (*refs).refc();
            let prev = refc.fetch_add(active_count as u64, Ordering::Release);
            let new_count = (prev as i64).wrapping_add(active_count);

            if new_count == 0 {
                // All threads have traversed, free the batch
                atomic::fence(Ordering::Acquire);
                self.free_batch(refs);
            }
        }

        // Reset batch
        batch.first.store(ptr::null_mut(), Ordering::Relaxed);
        batch.counter = 0;
    }

    /// Force retirement of current batch.
    pub fn flush(&self) {
        // Safety: batches are only accessed by current thread
        let batch = unsafe { &mut *self.batches.load().get() };

        let first = batch.first.load(Ordering::Relaxed);
        if !first.is_null() {
            let refs = batch.refs.load(Ordering::Relaxed);
            // Safety: batch.refs is valid when batch.first is not null
            unsafe {
                (*refs).set_blink(first);
            }
            self.try_retire(batch);
        }
    }

    /// Traverse a reservation list, decrementing reference counts.
    ///
    /// # Safety
    ///
    /// `list` must be a valid reservation list head.
    unsafe fn traverse(&self, mut list: *mut Header) {
        while !list.is_null() {
            let curr = list;

            // Get next before we potentially free this node
            // Safety: curr is valid
            list = unsafe { (*curr).load_next(Ordering::Relaxed) };

            // Get the REFS node for this batch
            // Safety: curr is valid
            let refs = unsafe { (*curr).blink() };

            // Decrement reference count
            // Safety: refs is valid
            let refc = unsafe { (*refs).refc() };
            if refc.fetch_sub(1, Ordering::Release) == 1 {
                // Last reference, acquire to synchronize with other threads
                atomic::fence(Ordering::Acquire);
                // Safety: refs is valid, batch has refcount 0
                unsafe { self.free_batch(refs) };
            }
        }
    }

    /// Free all nodes in a batch.
    ///
    /// # Safety
    ///
    /// - `refs` must be the REFS node of a batch with reference count 0
    /// - All nodes in the batch must be valid
    unsafe fn free_batch(&self, refs: *mut Header) {
        // REFS.blink points to first SLOT (or back to REFS for single-node batch)
        // Safety: refs is valid
        let mut node = unsafe { (*refs).blink() };

        loop {
            let curr = node;

            // Get next node in batch before freeing
            // For REFS node, bnext is actually refc which should be 0 (null pointer)
            // Safety: curr is valid
            node = unsafe { (*curr).bnext() };

            // Call the reclaim function
            // Safety: curr is valid
            let reclaim = unsafe { (*curr).reclaim_fn() };
            // Use raw pointer helper with provenance from curr
            let data_ptr = unsafe { Header::data_ptr_from_header::<u8>(curr) };
            // Safety: reclaim was set correctly for this data type
            unsafe { reclaim(data_ptr) };

            // REFS node is last (its bnext/refc is 0 = null)
            if node.is_null() {
                break;
            }
        }
    }
}

impl<const MAX_IDX: usize> Default for Collector<MAX_IDX> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_IDX: usize> Drop for Collector<MAX_IDX> {
    fn drop(&mut self) {
        // Free any remaining batches
        for batch_cell in self.batches.iter() {
            // Safety: we have &mut self
            let batch = unsafe { &mut *batch_cell.get() };

            let first = batch.first.load(Ordering::Relaxed);
            if !first.is_null() {
                let refs = batch.refs.load(Ordering::Relaxed);
                unsafe {
                    // Set up blink for free_batch
                    (*refs).set_blink(first);
                    // Set bnext of refs to null to terminate
                    (*refs).set_bnext(ptr::null_mut());
                    self.free_batch(refs);
                }
            }
        }
    }
}

/// Per-slot reservation state.
struct Reservation {
    /// Head of the reservation list.
    /// - INVPTR: slot is inactive
    /// - null: slot is active, list is empty
    /// - other: slot is active, points to first node
    list: AtomicPtr<Header>,

    /// Era this slot last accessed a pointer in.
    era: AtomicU64,

    /// Number of active guards for this slot (for reentrancy).
    guards: Cell<u64>,
}

impl Default for Reservation {
    fn default() -> Self {
        Self {
            list: AtomicPtr::new(INVPTR),
            era: AtomicU64::new(0),
            guards: Cell::new(0),
        }
    }
}

/// Per-thread array of reservation slots.
struct Reservations<const MAX_IDX: usize> {
    slots: [Reservation; MAX_IDX],
}

impl<const MAX_IDX: usize> Default for Reservations<MAX_IDX> {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| Reservation::default()),
        }
    }
}

/// A batch of nodes waiting to be retired.
///
/// Uses AtomicPtr to ensure pointer provenance is preserved through
/// ThreadLocal/UnsafeCell storage. Since Batch is only accessed by
/// one thread, we use relaxed ordering everywhere.
pub struct Batch {
    /// Head of the batch (most recently added node).
    first: AtomicPtr<Header>,

    /// REFS node (first node added, holds reference count).
    refs: AtomicPtr<Header>,

    /// Number of nodes in the batch.
    counter: usize,
}

impl Default for Batch {
    fn default() -> Self {
        Self {
            first: AtomicPtr::new(ptr::null_mut()),
            refs: AtomicPtr::new(ptr::null_mut()),
            counter: 0,
        }
    }
}

// Safety: Batch contains atomic pointers but is only accessed by one thread
unsafe impl Send for Batch {}
unsafe impl Sync for Batch {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_collector_creation() {
        let collector = Collector::<2>::new();
        assert!(collector.current_era() >= 1);
    }

    #[test]
    fn test_era_advancement() {
        let collector = Collector::<2>::with_config(
            NonZeroU64::new(2), // Advance every 2 allocations
            10,
        );

        let era1 = collector.alloc_era();
        let _era2 = collector.alloc_era();
        let era3 = collector.alloc_era();

        // Era should advance after 2 allocations
        assert!(era3 > era1);
    }

    #[test]
    fn test_pin_unpin() {
        let collector = Collector::<2>::new();

        collector.pin(0);
        collector.pin(0); // Reentrant
        collector.unpin(0);
        collector.unpin(0);
    }

    #[test]
    fn test_reservation_initial_state() {
        let reservation = Reservation::default();
        assert_eq!(reservation.list.load(Ordering::Relaxed), INVPTR);
        assert_eq!(reservation.era.load(Ordering::Relaxed), 0);
        assert_eq!(reservation.guards.get(), 0);
    }

    /// Test that header->data_ptr conversion preserves provenance
    #[test]
    fn test_header_data_ptr_provenance() {
        use crate::crystalline_box::CrystallineBox;

        // Allocate a value
        let boxed = CrystallineBox::new(42u64, 0);
        let data_ptr = boxed.into_raw();

        // Compute header from data
        let header = unsafe { Header::from_data_ptr(data_ptr) };

        // Store in an AtomicPtr (simulating batch storage)
        let stored = AtomicPtr::new(header);

        // Load back
        let recovered = stored.load(Ordering::Relaxed);

        // Compute data pointer from recovered header
        let data_ptr2 = unsafe { Header::data_ptr_from_header::<u64>(recovered) };

        // This should work - read the value
        let value = unsafe { *data_ptr2 };
        assert_eq!(value, 42);

        // Cleanup: reconstruct the box and drop it
        unsafe {
            ptr::drop_in_place(data_ptr2);
            crate::crystalline_box::dealloc_raw(data_ptr2);
        }
    }

    /// Test that the batch chain with blink and bnext preserves provenance
    #[test]
    fn test_batch_chain_provenance() {
        use crate::crystalline_box::CrystallineBox;
        use std::cell::UnsafeCell;

        // Allocate two values
        let box1 = CrystallineBox::new(11u64, 0);
        let data1 = box1.into_raw();
        let header1 = unsafe { Header::from_data_ptr(data1) };

        let box2 = CrystallineBox::new(22u64, 0);
        let data2 = box2.into_raw();
        let header2 = unsafe { Header::from_data_ptr(data2) };

        // Use UnsafeCell to simulate ThreadLocal storage
        let batch = UnsafeCell::new(Batch::default());

        // Store headers through UnsafeCell (like real code)
        unsafe {
            let b = &mut *batch.get();
            b.first.store(header2, Ordering::Relaxed);
            b.refs.store(header1, Ordering::Relaxed);

            // Link them
            (*header2).set_blink(header1);
            (*header2).set_bnext(header1);

            // Set refs.blink to point to first
            let refs = b.refs.load(Ordering::Relaxed);
            let first = b.first.load(Ordering::Relaxed);
            (*refs).set_blink(first);
            (*refs).set_bnext(ptr::null_mut());
        }

        // Simulate free_batch iteration - load from UnsafeCell
        let refs = unsafe { (*batch.get()).refs.load(Ordering::Relaxed) };
        let mut node = unsafe { (*refs).blink() };

        while !node.is_null() {
            let curr = node;
            node = unsafe { (*curr).bnext() };

            // This is the critical part - compute data_ptr and use it
            let data_ptr = unsafe { Header::data_ptr_from_header::<u64>(curr) };
            let value = unsafe { *data_ptr };

            // Verify we can read correct values
            if curr == header2 {
                assert_eq!(value, 22);
            } else if curr == header1 {
                assert_eq!(value, 11);
            }

            // Simulate reclaim
            unsafe {
                ptr::drop_in_place(data_ptr);
                crate::crystalline_box::dealloc_raw(data_ptr);
            }
        }
    }

    /// Test using actual ThreadLocal (like real code)
    #[test]
    fn test_batch_with_threadlocal() {
        use crate::crystalline_box::CrystallineBox;
        use crate::tls::ThreadLocal;
        use std::cell::UnsafeCell;

        // Create ThreadLocal storage
        let batches: ThreadLocal<UnsafeCell<Batch>> = ThreadLocal::with_capacity(4);

        // Allocate two values
        let box1 = CrystallineBox::new(11u64, 0);
        let data1 = box1.into_raw();
        let header1 = unsafe { Header::from_data_ptr(data1) };

        let box2 = CrystallineBox::new(22u64, 0);
        let data2 = box2.into_raw();
        let header2 = unsafe { Header::from_data_ptr(data2) };

        // Store headers through ThreadLocal (like real code)
        unsafe {
            let b = &mut *batches.load().get();
            b.first.store(header2, Ordering::Relaxed);
            b.refs.store(header1, Ordering::Relaxed);

            // Link them
            (*header2).set_blink(header1);
            (*header2).set_bnext(header1);

            // Set refs.blink to point to first
            let refs = b.refs.load(Ordering::Relaxed);
            let first = b.first.load(Ordering::Relaxed);
            (*refs).set_blink(first);
            (*refs).set_bnext(ptr::null_mut());
        }

        // Simulate free_batch iteration - load from ThreadLocal
        let refs = unsafe { (*batches.load().get()).refs.load(Ordering::Relaxed) };
        let mut node = unsafe { (*refs).blink() };

        while !node.is_null() {
            let curr = node;
            node = unsafe { (*curr).bnext() };

            // This is the critical part - compute data_ptr and use it
            let data_ptr = unsafe { Header::data_ptr_from_header::<u64>(curr) };
            let value = unsafe { *data_ptr };

            // Verify we can read correct values
            if curr == header2 {
                assert_eq!(value, 22);
            } else if curr == header1 {
                assert_eq!(value, 11);
            }

            // Simulate reclaim
            unsafe {
                ptr::drop_in_place(data_ptr);
                crate::crystalline_box::dealloc_raw(data_ptr);
            }
        }
    }

    /// Test using Collector's batches via a helper function
    #[test]
    fn test_collector_batches_via_fn() {
        use crate::crystalline_box::CrystallineBox;

        let collector = Collector::<2>::with_config(None, 100);

        let box1 = CrystallineBox::new(111u64, 0);
        let data1 = box1.into_raw();
        let header1 = unsafe { Header::from_data_ptr(data1) };

        let box2 = CrystallineBox::new(222u64, 0);
        let data2 = box2.into_raw();
        let header2 = unsafe { Header::from_data_ptr(data2) };

        // Helper function that mimics retire() but is simpler
        unsafe fn store_first(collector: &Collector<2>, header: *mut Header) {
            unsafe {
                let batch = &mut *collector.batches.load().get();
                (*header).set_reclaim(|_| {});
                batch.refs.store(header, Ordering::Relaxed);
                (*header).set_refc(REFC_PROTECT);
                batch.first.store(header, Ordering::Relaxed);
            }
        }

        unsafe fn store_second(collector: &Collector<2>, header: *mut Header) {
            unsafe {
                let batch = &mut *collector.batches.load().get();
                (*header).set_reclaim(|_| {});
                let first = batch.first.load(Ordering::Relaxed);
                let refs = batch.refs.load(Ordering::Relaxed);
                (*header).set_blink(refs);
                (*header).set_bnext(first);
                batch.first.store(header, Ordering::Relaxed);
            }
        }

        // Call through helper functions (like retire does)
        unsafe {
            store_first(&collector, header1);
            store_second(&collector, header2);
        }
    }

    /// Test that exactly mimics retire() including birth era comparison
    #[test]
    fn test_exact_retire_mimic() {
        use crate::crystalline_box::CrystallineBox;

        let collector = Collector::<2>::with_config(None, 100);

        let box1 = CrystallineBox::new(111u64, 0);
        let data1 = box1.into_raw();
        let header1 = unsafe { Header::from_data_ptr(data1) };

        let box2 = CrystallineBox::new(222u64, 0);
        let data2 = box2.into_raw();
        let header2 = unsafe { Header::from_data_ptr(data2) };

        unsafe fn my_reclaim(data: *mut u8) {
            unsafe {
                let ptr = data as *mut u64;
                ptr::drop_in_place(ptr);
                crate::crystalline_box::dealloc_raw(ptr);
            }
        }

        // Exactly mimic retire() for header1
        unsafe {
            let batch = &mut *collector.batches.load().get();

            (*header1).set_reclaim(my_reclaim);

            let first = batch.first.load(Ordering::Relaxed);

            if first.is_null() {
                // This is the REFS node
                batch.refs.store(header1, Ordering::Relaxed);
                (*header1).set_refc(REFC_PROTECT);
            }

            batch.first.store(header1, Ordering::Relaxed);
            batch.counter += 1;
        }

        // Exactly mimic retire() for header2
        unsafe {
            let batch = &mut *collector.batches.load().get();

            (*header2).set_reclaim(my_reclaim);

            let first = batch.first.load(Ordering::Relaxed);

            if first.is_null() {
                unreachable!();
            } else {
                // This is a SLOT node
                let refs = batch.refs.load(Ordering::Relaxed);

                let refs_birth = (*refs).birth();
                let node_birth = (*header2).birth();

                if refs_birth > node_birth {
                    (*refs).set_birth(node_birth);
                }

                (*header2).set_blink(refs);
                (*header2).set_bnext(first);
            }

            batch.first.store(header2, Ordering::Relaxed);
            batch.counter += 1;
        }

        // Setup for free (like try_retire does)
        unsafe {
            let batch = &mut *collector.batches.load().get();
            let refs = batch.refs.load(Ordering::Relaxed);
            let first = batch.first.load(Ordering::Relaxed);
            (*refs).set_blink(first);
            (*refs).set_refc(0);
        }

        // Free batch - USING DIRECT DEALLOC (not reclaim_fn)
        unsafe {
            let batch = &*collector.batches.load().get();
            let refs = batch.refs.load(Ordering::Relaxed);
            let mut node = (*refs).blink();

            while !node.is_null() {
                let curr = node;
                node = (*curr).bnext();

                // Direct dealloc instead of reclaim_fn
                let data_ptr = Header::data_ptr_from_header::<u64>(curr);
                ptr::drop_in_place(data_ptr);
                crate::crystalline_box::dealloc_raw(data_ptr);
            }

            // Clear batch
            let batch = &mut *collector.batches.load().get();
            batch.first.store(ptr::null_mut(), Ordering::Relaxed);
        }
    }

    /// Test that mimics exact retire flow but uses reclaim_fn
    #[test]
    fn test_exact_retire_with_reclaim_fn() {
        use crate::crystalline_box::CrystallineBox;

        let collector = Collector::<2>::with_config(None, 100);

        let box1 = CrystallineBox::new(111u64, 0);
        let data1 = box1.into_raw();
        let header1 = unsafe { Header::from_data_ptr(data1) };

        let box2 = CrystallineBox::new(222u64, 0);
        let data2 = box2.into_raw();
        let header2 = unsafe { Header::from_data_ptr(data2) };

        unsafe fn my_reclaim(data: *mut u8) {
            unsafe {
                let ptr = data as *mut u64;
                ptr::drop_in_place(ptr);
                crate::crystalline_box::dealloc_raw(ptr);
            }
        }

        // Same setup as test_exact_retire_mimic
        unsafe {
            let batch = &mut *collector.batches.load().get();
            (*header1).set_reclaim(my_reclaim);
            batch.refs.store(header1, Ordering::Relaxed);
            (*header1).set_refc(REFC_PROTECT);
            batch.first.store(header1, Ordering::Relaxed);
        }

        unsafe {
            let batch = &mut *collector.batches.load().get();
            (*header2).set_reclaim(my_reclaim);
            let first = batch.first.load(Ordering::Relaxed);
            let refs = batch.refs.load(Ordering::Relaxed);
            (*header2).set_blink(refs);
            (*header2).set_bnext(first);
            batch.first.store(header2, Ordering::Relaxed);
        }

        unsafe {
            let batch = &mut *collector.batches.load().get();
            let refs = batch.refs.load(Ordering::Relaxed);
            let first = batch.first.load(Ordering::Relaxed);
            (*refs).set_blink(first);
            (*refs).set_refc(0);
        }

        // Free batch - USING RECLAIM_FN
        unsafe {
            let batch = &*collector.batches.load().get();
            let refs = batch.refs.load(Ordering::Relaxed);
            let mut node = (*refs).blink();

            while !node.is_null() {
                let curr = node;
                node = (*curr).bnext();

                // Use reclaim_fn like the actual code
                let reclaim_fn = (*curr).reclaim_fn();
                let data_ptr = Header::data_ptr_from_header::<u8>(curr);
                reclaim_fn(data_ptr);
            }

            let batch = &mut *collector.batches.load().get();
            batch.first.store(ptr::null_mut(), Ordering::Relaxed);
        }
    }

    /// Test using Collector's batches directly without retire()
    #[test]
    fn test_collector_batches_direct() {
        use crate::crystalline_box::CrystallineBox;

        let collector = Collector::<2>::with_config(None, 100);

        let box1 = CrystallineBox::new(111u64, 0);
        let data1 = box1.into_raw();
        let header1 = unsafe { Header::from_data_ptr(data1) };

        let box2 = CrystallineBox::new(222u64, 0);
        let data2 = box2.into_raw();
        let header2 = unsafe { Header::from_data_ptr(data2) };

        // Access batch directly from collector (not through retire)
        unsafe {
            let batch = &mut *collector.batches.load().get();

            (*header1).set_reclaim(|_| {});
            batch.refs.store(header1, Ordering::Relaxed);
            (*header1).set_refc(REFC_PROTECT);
            batch.first.store(header1, Ordering::Relaxed);
        }

        unsafe {
            let batch = &mut *collector.batches.load().get();
            (*header2).set_reclaim(|_| {});
            let first = batch.first.load(Ordering::Relaxed);
            let refs = batch.refs.load(Ordering::Relaxed);
            (*header2).set_blink(refs);
            (*header2).set_bnext(first);
            batch.first.store(header2, Ordering::Relaxed);
        }

        unsafe {
            let batch = &mut *collector.batches.load().get();
            let refs = batch.refs.load(Ordering::Relaxed);
            let first = batch.first.load(Ordering::Relaxed);
            (*refs).set_blink(first);
            (*refs).set_refc(0);
        }

        // Free batch
        unsafe {
            let batch = &*collector.batches.load().get();
            let refs = batch.refs.load(Ordering::Relaxed);
            let mut node = (*refs).blink();

            while !node.is_null() {
                let curr = node;
                node = (*curr).bnext();

                let data_ptr = Header::data_ptr_from_header::<u64>(curr);
                ptr::drop_in_place(data_ptr);
                crate::crystalline_box::dealloc_raw(data_ptr);
            }

            // Clear batch so drop doesn't try to free again
            let batch = &mut *collector.batches.load().get();
            batch.first.store(ptr::null_mut(), Ordering::Relaxed);
        }
    }

    /// Test retire but skip try_retire, manually call free_batch
    #[test]
    fn test_retire_then_manual_free() {
        use crate::crystalline_box::CrystallineBox;

        // Create collector with HIGH retire frequency so try_retire is NOT called
        let collector = Collector::<2>::with_config(None, 100);

        let box1 = CrystallineBox::new(111u64, 0);
        let data1 = box1.into_raw();
        let header1 = unsafe { Header::from_data_ptr(data1) };

        let box2 = CrystallineBox::new(222u64, 0);
        let data2 = box2.into_raw();
        let header2 = unsafe { Header::from_data_ptr(data2) };

        unsafe fn reclaim(data: *mut u8) {
            let ptr = data as *mut u64;
            unsafe {
                ptr::drop_in_place(ptr);
                crate::crystalline_box::dealloc_raw(ptr);
            }
        }

        // Retire both nodes (try_retire won't be called because retire_freq is 100)
        unsafe {
            collector.retire(header1, reclaim);
            collector.retire(header2, reclaim);
        }

        // Manually set up for free_batch and call it
        unsafe {
            let batch = &mut *collector.batches.load().get();
            let refs = batch.refs.load(Ordering::Relaxed);
            let first = batch.first.load(Ordering::Relaxed);
            (*refs).set_blink(first);
            (*refs).set_refc(0); // Reduce refc like try_retire does
            collector.free_batch(refs);

            // Clear batch so drop doesn't try to free again
            batch.first.store(ptr::null_mut(), Ordering::Relaxed);
        }
    }

    /// Test actual retire/try_retire/free_batch flow
    #[test]
    fn test_actual_retire_flow() {
        use crate::crystalline_box::CrystallineBox;

        // Create collector with low retire frequency to trigger try_retire
        let collector = Collector::<2>::with_config(None, 2);

        // Allocate values and get headers
        let box1 = CrystallineBox::new(111u64, 0);
        let data1 = box1.into_raw();
        let header1 = unsafe { Header::from_data_ptr(data1) };

        let box2 = CrystallineBox::new(222u64, 0);
        let data2 = box2.into_raw();
        let header2 = unsafe { Header::from_data_ptr(data2) };

        // Simple reclaim function
        unsafe fn reclaim(data: *mut u8) {
            let ptr = data as *mut u64;
            // Safety: ptr is valid and points to u64 data
            unsafe {
                ptr::drop_in_place(ptr);
                crate::crystalline_box::dealloc_raw(ptr);
            }
        }

        // Retire first node (becomes REFS)
        unsafe { collector.retire(header1, reclaim) };

        // Retire second node (becomes SLOT, triggers try_retire)
        unsafe { collector.retire(header2, reclaim) };

        // Flush to ensure all pending retirements are processed
        collector.flush();

        // If we get here without panic/UB, the flow works
    }

    /// Test that exactly mirrors what retire() does but without using retire()
    #[test]
    fn test_manual_retire_mirror() {
        use crate::crystalline_box::CrystallineBox;
        use crate::tls::ThreadLocal;
        use std::cell::UnsafeCell;

        // Create batch storage
        let batches: ThreadLocal<UnsafeCell<Batch>> = ThreadLocal::with_capacity(4);

        // Allocate values and get headers (exactly like test_actual_retire_flow)
        let box1 = CrystallineBox::new(111u64, 0);
        let data1 = box1.into_raw();
        let header1 = unsafe { Header::from_data_ptr(data1) };

        let box2 = CrystallineBox::new(222u64, 0);
        let data2 = box2.into_raw();
        let header2 = unsafe { Header::from_data_ptr(data2) };

        // Define reclaim function (exactly like test_actual_retire_flow)
        unsafe fn reclaim(data: *mut u8) {
            let ptr = data as *mut u64;
            unsafe {
                ptr::drop_in_place(ptr);
                crate::crystalline_box::dealloc_raw(ptr);
            }
        }

        // === Simulate retire(header1) ===
        unsafe {
            let batch = &mut *batches.load().get();

            // Store reclaim function (like line 234)
            (*header1).set_reclaim(reclaim);

            // First node becomes REFS (like lines 239-242)
            batch.refs.store(header1, Ordering::Relaxed);
            (*header1).set_refc(REFC_PROTECT);

            // Store in first (like line 263)
            batch.first.store(header1, Ordering::Relaxed);
        }

        // === Simulate retire(header2) ===
        unsafe {
            let batch = &mut *batches.load().get();

            // Store reclaim function (like line 234)
            (*header2).set_reclaim(reclaim);

            let first = batch.first.load(Ordering::Relaxed);
            let refs = batch.refs.load(Ordering::Relaxed);

            // SLOT node setup (like lines 248-260)
            let refs_birth = (*refs).birth();
            let node_birth = (*header2).birth();
            if refs_birth > node_birth {
                (*refs).set_birth(node_birth);
            }
            (*header2).set_blink(refs);
            (*header2).set_bnext(first);

            // Store in first (like line 263)
            batch.first.store(header2, Ordering::Relaxed);
        }

        // === Simulate try_retire setup (lines 268-272) ===
        unsafe {
            let batch = &mut *batches.load().get();
            let refs = batch.refs.load(Ordering::Relaxed);
            let first = batch.first.load(Ordering::Relaxed);
            (*refs).set_blink(first);
            // Simulate the refc reduction that happens before free_batch is called
            // In real code, this happens via fetch_add with negative active_count
            (*refs).set_refc(0);
        }

        // === Simulate free_batch ===
        unsafe {
            let batch = &*batches.load().get();
            let refs = batch.refs.load(Ordering::Relaxed);
            let mut node = (*refs).blink();

            loop {
                let curr = node;
                node = (*curr).bnext();

                // Use u64 directly instead of going through reclaim_fn
                let data_ptr = Header::data_ptr_from_header::<u64>(curr);
                ptr::drop_in_place(data_ptr);
                crate::crystalline_box::dealloc_raw(data_ptr);

                if node.is_null() {
                    break;
                }
            }
        }
    }

    /// Test with <u8> type parameter to see if that's the issue
    #[test]
    fn test_manual_retire_u8() {
        use crate::crystalline_box::CrystallineBox;
        use crate::tls::ThreadLocal;
        use std::cell::UnsafeCell;

        let batches: ThreadLocal<UnsafeCell<Batch>> = ThreadLocal::with_capacity(4);

        let box1 = CrystallineBox::new(111u64, 0);
        let data1 = box1.into_raw();
        let header1 = unsafe { Header::from_data_ptr(data1) };

        let box2 = CrystallineBox::new(222u64, 0);
        let data2 = box2.into_raw();
        let header2 = unsafe { Header::from_data_ptr(data2) };

        unsafe {
            let batch = &mut *batches.load().get();
            (*header1).set_reclaim(|_| {});
            batch.refs.store(header1, Ordering::Relaxed);
            (*header1).set_refc(REFC_PROTECT);
            batch.first.store(header1, Ordering::Relaxed);
        }

        unsafe {
            let batch = &mut *batches.load().get();
            (*header2).set_reclaim(|_| {});
            let first = batch.first.load(Ordering::Relaxed);
            let refs = batch.refs.load(Ordering::Relaxed);
            (*header2).set_blink(refs);
            (*header2).set_bnext(first);
            batch.first.store(header2, Ordering::Relaxed);
        }

        unsafe {
            let batch = &mut *batches.load().get();
            let refs = batch.refs.load(Ordering::Relaxed);
            let first = batch.first.load(Ordering::Relaxed);
            (*refs).set_blink(first);
            (*refs).set_refc(0); // Reduce refc to 0 like real code does
        }

        // Free using <u8> type parameter
        unsafe {
            let batch = &*batches.load().get();
            let refs = batch.refs.load(Ordering::Relaxed);
            let mut node = (*refs).blink();

            loop {
                let curr = node;
                node = (*curr).bnext();

                // Use u8 (like real code) but call dealloc directly
                let data_ptr = Header::data_ptr_from_header::<u8>(curr) as *mut u64;
                ptr::drop_in_place(data_ptr);
                crate::crystalline_box::dealloc_raw(data_ptr);

                if node.is_null() {
                    break;
                }
            }
        }
    }
}
