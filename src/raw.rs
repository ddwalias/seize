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
//!
//! ## Memory Optimization
//!
//! This implementation uses batch-level metadata storage instead of per-node headers.
//! Each node only stores its birth_era (1 word). All other metadata (reference count,
//! reclaim functions, batch links) is stored in the Batch structure.

use crate::header::Header;
use crate::tls::ThreadLocal;
use crate::utils::CachePadded;

use std::cell::{Cell, UnsafeCell};
use std::num::NonZeroU64;
use std::ptr;
use std::sync::atomic::{self, AtomicPtr, AtomicU64, Ordering};

/// Marker value indicating an inactive thread reservation.
///
/// Uses `usize::MAX` which is never a valid pointer address.
const INVPTR: usize = usize::MAX;

/// Protection addend to prevent premature reclamation during retirement.
///
/// Added to reference count before distributing batch indices to reservation lists,
/// then subtracted after. This prevents the batch from being freed while
/// we're still setting up the reference counts.
const REFC_PROTECT: u64 = 1 << 63;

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
            let head = slot.list.swap(Reservation::INVPTR, Ordering::AcqRel);

            if !head.is_null() && head != Reservation::INVPTR {
                // Safety: head is a valid reservation list of BatchLinks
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

            if list != Reservation::INVPTR && !list.is_null() {
                // Safety: list is a valid reservation list of BatchLinks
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

        // Get birth era from header
        // Safety: header is valid
        let birth_era = unsafe { (*header).birth() };

        // Track minimum birth era
        if birth_era < batch.min_birth_era {
            batch.min_birth_era = birth_era;
        }

        // Add node to the batch
        batch.nodes.push(RetiredNode { header, reclaim });

        // Dynamic batching: try to retire periodically
        if batch.nodes.len() % self.retire_freq == 0 {
            self.try_retire(batch);
        }
    }

    /// Attempt to retire nodes in the batch.
    ///
    /// This is the core retirement algorithm from the paper.
    pub fn try_retire(&self, batch: &mut Batch) {
        // SeqCst fence establishes total order with pin operations
        atomic::fence(Ordering::SeqCst);

        if batch.nodes.is_empty() {
            return;
        }

        // Check if we have enough nodes for active threads
        let thread_count = self.reservations.threads.load(Ordering::Relaxed);
        if batch.nodes.len() <= thread_count {
            return;
        }

        let min_birth = batch.min_birth_era;

        // First pass: count active slots that need links
        let mut slots_needed = 0;
        for reservation in self.reservations.iter() {
            for slot in &reservation.slots {
                // Skip inactive slots
                if slot.list.load(Ordering::Relaxed) == Reservation::INVPTR {
                    continue;
                }

                // Skip slots with era behind batch's minimum birth
                if slot.era.load(Ordering::Relaxed) < min_birth {
                    continue;
                }

                slots_needed += 1;
            }
        }

        // Check if we have enough nodes
        if batch.nodes.len() <= slots_needed {
            return; // Not enough nodes, try later
        }

        // Create a heap-allocated SealedBatch that will survive until ref_count reaches 0
        // Pre-allocate all links to avoid reallocation while getting pointers
        let mut links = Vec::with_capacity(slots_needed);
        let sealed = Box::into_raw(Box::new(SealedBatch {
            nodes: std::mem::take(&mut batch.nodes),
            links: Vec::new(), // Will be replaced below
            ref_count: AtomicU64::new(REFC_PROTECT),
        }));

        // Pre-create all links with the batch pointer
        for _ in 0..slots_needed {
            links.push(BatchLink {
                batch: sealed,
                next: AtomicPtr::new(ptr::null_mut()),
            });
        }

        // Move links into the sealed batch
        // Safety: sealed is valid
        unsafe {
            (*sealed).links = links;
        }

        // Acquire fence pairs with release in slot updates
        atomic::fence(Ordering::Acquire);

        // Second pass: attach links to reservation lists
        let mut link_index = 0;
        let mut active_count: i64 = (REFC_PROTECT as i64).wrapping_neg();

        for reservation in self.reservations.iter() {
            for slot in &reservation.slots {
                // Skip inactive slots
                if slot.list.load(Ordering::Relaxed) == Reservation::INVPTR {
                    continue;
                }

                // Skip slots with era behind batch's minimum birth
                if slot.era.load(Ordering::Relaxed) < min_birth {
                    continue;
                }

                // Check if we have a link available
                if link_index >= slots_needed {
                    break; // No more links
                }

                // Safety: sealed is valid, link_index is in bounds
                let link_ptr = unsafe { (*sealed).links.as_mut_ptr().add(link_index) };
                link_index += 1;

                loop {
                    // Acquire: get current list head
                    let prev = slot.list.load(Ordering::Acquire);

                    // Thread became inactive, skip
                    if prev == Reservation::INVPTR {
                        break;
                    }

                    // Set next pointer for reservation list
                    // Safety: link_ptr is valid
                    unsafe {
                        (*link_ptr).next.store(prev, Ordering::Relaxed);
                    }

                    // Release: publish new head
                    match slot.list.compare_exchange_weak(
                        prev,
                        link_ptr,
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
            }
        }

        // Update reference count
        // Safety: sealed is valid
        let prev = unsafe { (*sealed).ref_count.fetch_add(active_count as u64, Ordering::Release) };
        let new_count = (prev as i64).wrapping_add(active_count);

        if new_count == 0 {
            // All threads have traversed (or no active threads), free the batch
            atomic::fence(Ordering::Acquire);
            // Safety: sealed has refcount 0
            unsafe { self.free_sealed_batch(sealed) };
        }

        // Reset batch for reuse
        batch.min_birth_era = u64::MAX;
    }

    /// Force retirement of current batch.
    pub fn flush(&self) {
        // Safety: batches are only accessed by current thread
        let batch = unsafe { &mut *self.batches.load().get() };

        if !batch.nodes.is_empty() {
            self.try_retire(batch);
        }
    }

    /// Traverse a reservation list, decrementing reference counts.
    ///
    /// # Safety
    ///
    /// `list` must be a valid reservation list head of BatchLinks.
    unsafe fn traverse(&self, mut list: *mut BatchLink) {
        while !list.is_null() {
            let curr = list;

            // Get next before we potentially free this batch
            // Safety: curr is valid
            list = unsafe { (*curr).next.load(Ordering::Relaxed) };

            // Get the sealed batch for this link
            // Safety: curr is valid
            let sealed = unsafe { (*curr).batch };

            // Decrement reference count
            // Safety: sealed is valid
            let ref_count = unsafe { &(*sealed).ref_count };
            if ref_count.fetch_sub(1, Ordering::Release) == 1 {
                // Last reference, acquire to synchronize with other threads
                atomic::fence(Ordering::Acquire);
                // Safety: sealed is valid, has refcount 0
                unsafe { self.free_sealed_batch(sealed) };
            }
        }
    }

    /// Free all nodes in a sealed batch and deallocate the batch itself.
    ///
    /// # Safety
    ///
    /// - `sealed` must be a valid SealedBatch with reference count 0
    /// - All nodes in the batch must be valid
    unsafe fn free_sealed_batch(&self, sealed: *mut SealedBatch) {
        // Safety: sealed is valid
        let batch = unsafe { &mut *sealed };

        // Free all nodes in the batch
        for node in batch.nodes.drain(..) {
            // Call the reclaim function
            // Safety: node.header is valid
            let data_ptr = unsafe { Header::data_ptr_from_header::<u8>(node.header) };
            // Safety: reclaim was set correctly for this data type
            unsafe { (node.reclaim)(data_ptr) };
        }

        // Deallocate the SealedBatch itself
        // Safety: sealed was allocated with Box::new
        drop(unsafe { Box::from_raw(sealed) });
    }

    /// Free all nodes in a batch without deallocating (for Drop).
    ///
    /// # Safety
    ///
    /// - `batch` must be a valid Batch
    /// - All nodes in the batch must be valid
    unsafe fn free_batch(&self, batch: &mut Batch) {
        // Free all nodes in the batch
        for node in batch.nodes.drain(..) {
            // Call the reclaim function
            // Safety: node.header is valid
            let data_ptr = unsafe { Header::data_ptr_from_header::<u8>(node.header) };
            // Safety: reclaim was set correctly for this data type
            unsafe { (node.reclaim)(data_ptr) };
        }

        batch.min_birth_era = u64::MAX;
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

            if !batch.nodes.is_empty() {
                // Safety: we have exclusive access during drop
                unsafe { self.free_batch(batch) };
            }
        }
    }
}

/// Per-slot reservation state.
struct Reservation {
    /// Head of the reservation list (indices into the batch's nodes Vec).
    /// - INVPTR: slot is inactive
    /// - 0: slot is active, list is empty (null represented as 0, valid indices start at 1)
    /// - other: slot is active, value is (batch_ptr, index+1) encoded
    ///
    /// Actually stores a pointer to BatchLink which contains the batch and next index.
    list: AtomicPtr<BatchLink>,

    /// Era this slot last accessed a pointer in.
    era: AtomicU64,

    /// Number of active guards for this slot (for reentrancy).
    guards: Cell<u64>,
}

impl Reservation {
    const INVPTR: *mut BatchLink = INVPTR as *mut BatchLink;
}

impl Default for Reservation {
    fn default() -> Self {
        Self {
            list: AtomicPtr::new(Self::INVPTR),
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

/// A retired node stored in the batch.
struct RetiredNode {
    /// Pointer to the header (and thus data).
    header: *mut Header,
    /// Reclaim function to call when freeing.
    reclaim: unsafe fn(*mut u8),
}

/// A sealed batch that has been submitted for reclamation.
/// This is heap-allocated and lives until ref_count reaches 0.
struct SealedBatch {
    /// Retired nodes in this batch.
    nodes: Vec<RetiredNode>,

    /// Links for the reservation list (one per node that needs a slot).
    links: Vec<BatchLink>,

    /// Reference count for the batch.
    /// Uses REFC_PROTECT during retirement to prevent premature freeing.
    ref_count: AtomicU64,
}

/// A link in the reservation list, pointing to a sealed batch.
/// These are allocated as part of the SealedBatch's links Vec.
struct BatchLink {
    /// Pointer to the sealed batch this link belongs to.
    batch: *mut SealedBatch,
    /// Next link in the reservation list (null if end of list).
    next: AtomicPtr<BatchLink>,
}

/// A batch of nodes waiting to be retired.
///
/// This is the per-thread accumulation buffer. When full, nodes are moved
/// to a SealedBatch for reclamation.
pub struct Batch {
    /// Retired nodes in this batch.
    nodes: Vec<RetiredNode>,

    /// Minimum birth era across all nodes in the batch.
    min_birth_era: u64,
}

impl Default for Batch {
    fn default() -> Self {
        Self {
            nodes: Vec::new(),
            min_birth_era: u64::MAX,
        }
    }
}

// Safety: Batch is only accessed by one thread.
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
        assert_eq!(reservation.list.load(Ordering::Relaxed), Reservation::INVPTR);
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

    /// Test batch Vec-based storage
    #[test]
    fn test_batch_vec_storage() {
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

        unsafe fn reclaim(data: *mut u8) {
            let ptr = data as *mut u64;
            unsafe {
                ptr::drop_in_place(ptr);
                crate::crystalline_box::dealloc_raw(ptr);
            }
        }

        // Store headers in batch Vec
        unsafe {
            let b = &mut *batch.get();
            b.nodes.push(RetiredNode { header: header1, reclaim });
            b.nodes.push(RetiredNode { header: header2, reclaim });
            b.min_birth_era = 0;
        }

        // Verify we can read back the values
        unsafe {
            let b = &*batch.get();
            assert_eq!(b.nodes.len(), 2);

            let data_ptr1 = Header::data_ptr_from_header::<u64>(b.nodes[0].header);
            assert_eq!(*data_ptr1, 11);

            let data_ptr2 = Header::data_ptr_from_header::<u64>(b.nodes[1].header);
            assert_eq!(*data_ptr2, 22);
        }

        // Free nodes
        unsafe {
            let b = &mut *batch.get();
            for node in b.nodes.drain(..) {
                let data_ptr = Header::data_ptr_from_header::<u8>(node.header);
                (node.reclaim)(data_ptr);
            }
            b.min_birth_era = u64::MAX;
        }
    }

    /// Test retire and flush flow with new Vec-based batch
    #[test]
    fn test_retire_and_flush() {
        use crate::crystalline_box::CrystallineBox;

        // Create collector with high retire frequency so try_retire is not triggered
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

        // Retire both nodes
        unsafe {
            collector.retire(header1, reclaim);
            collector.retire(header2, reclaim);
        }

        // Verify batch has nodes
        unsafe {
            let batch = &*collector.batches.load().get();
            assert_eq!(batch.nodes.len(), 2);
        }

        // Flush should process the batch
        collector.flush();

        // If we get here without panic/UB, the flow works
    }

    /// Test actual retire/try_retire flow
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
            unsafe {
                ptr::drop_in_place(ptr);
                crate::crystalline_box::dealloc_raw(ptr);
            }
        }

        // Retire first node
        unsafe { collector.retire(header1, reclaim) };

        // Retire second node (may trigger try_retire)
        unsafe { collector.retire(header2, reclaim) };

        // Flush to ensure all pending retirements are processed
        collector.flush();

        // If we get here without panic/UB, the flow works
    }

    /// Test min_birth_era tracking
    #[test]
    fn test_min_birth_era_tracking() {
        use crate::crystalline_box::CrystallineBox;

        let collector = Collector::<2>::with_config(NonZeroU64::new(1), 100);

        // Allocate with different birth eras
        let era1 = collector.alloc_era();
        let box1 = CrystallineBox::new(111u64, era1);
        let header1 = unsafe { Header::from_data_ptr(box1.into_raw()) };

        let era2 = collector.alloc_era();
        let box2 = CrystallineBox::new(222u64, era2);
        let header2 = unsafe { Header::from_data_ptr(box2.into_raw()) };

        unsafe fn reclaim(data: *mut u8) {
            let ptr = data as *mut u64;
            unsafe {
                ptr::drop_in_place(ptr);
                crate::crystalline_box::dealloc_raw(ptr);
            }
        }

        // Retire in reverse order (newer first)
        unsafe {
            collector.retire(header2, reclaim);
            collector.retire(header1, reclaim);
        }

        // Verify min_birth_era is tracked correctly
        unsafe {
            let batch = &*collector.batches.load().get();
            assert_eq!(batch.min_birth_era, era1.min(era2));
        }

        // Cleanup
        collector.flush();
    }
}
