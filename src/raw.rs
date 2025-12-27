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
//! reclaim functions, batch links) is stored in pooled SealedBatch structures.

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

/// Base size of the first chunk in the slot array.
const CHUNK_BASE_SIZE: usize = 32;

/// Maximum number of slots (chunks) in the slot array.
/// Total capacity = BASE_SIZE * (2^MAX_SLOTS - 1)
/// With BASE=32, MAX_SLOTS=8: capacity = 32 * 255 = 8160 nodes
const MAX_SLOTS: usize = 8;

/// Threshold for trying to retire (number of nodes).
const RETIRE_THRESHOLD: usize = 128;

/// Default number of reservation slots per thread.
pub const DEFAULT_MAX_IDX: usize = 2;

/// Default frequency of try_retire() calls.
const DEFAULT_RETIRE_FREQ: usize = 120;

/// Default frequency of era advancement.
const DEFAULT_EPOCH_FREQ: u64 = 110;

/// Cached slot handle for fast protect operations.
///
/// This caches the TLS lookup result to avoid repeated lookups
/// in the hot path.
pub struct CachedSlot {
    slot: *const Reservation,
    epoch: *const AtomicU64,
    /// Last known epoch value - avoids redundant slot era loads
    last_epoch: Cell<u64>,
}

impl CachedSlot {
    /// Load a pointer with protection using the cached slot.
    #[inline]
    pub fn protect<T>(&self, ptr: &AtomicPtr<T>) -> *mut T {
        // Safety: epoch is valid for the lifetime of the guard
        let epoch = unsafe { &*self.epoch };

        // Load current epoch
        let curr_era = epoch.load(Ordering::Relaxed);

        // Fast path: if epoch hasn't changed since last check, skip slot access
        let last = self.last_epoch.get();
        if curr_era != last {
            // Epoch changed - update slot era BEFORE loading the pointer
            // This ensures try_retire sees our current era before we access any pointers
            // Safety: slot is valid for the lifetime of the guard
            let slot = unsafe { &*self.slot };
            slot.era.store(curr_era, Ordering::SeqCst);
            self.last_epoch.set(curr_era);
        }

        // Load the pointer AFTER era is updated
        ptr.load(Ordering::Acquire)
    }

    /// Get the slot pointer for unpin optimization.
    #[inline]
    pub fn slot_ptr(&self) -> *const Reservation {
        self.slot
    }
}

// Safety: CachedSlot is only used within a single thread (same as Guard)
unsafe impl Send for CachedSlot {}

/// Core collector managing memory reclamation state.
pub struct Collector<const MAX_IDX: usize = DEFAULT_MAX_IDX> {
    /// Global era clock, incremented periodically during allocation.
    /// Cache-padded to avoid false sharing with other fields.
    pub(crate) epoch: CachePadded<AtomicU64>,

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
            epoch: CachePadded::new(AtomicU64::new(1)),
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
            epoch: CachePadded::new(AtomicU64::new(1)),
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
            // First guard for this slot - mark as active AND set current era
            // This ensures try_retire sees our current era even before first protect()
            let curr_epoch = self.epoch.load(Ordering::Relaxed);

            // Use Relaxed stores followed by SeqCst fence
            // This is equivalent to SeqCst store but may compile better
            slot.era.store(curr_epoch, Ordering::Relaxed);
            slot.list.store(ptr::null_mut(), Ordering::Relaxed);
            atomic::fence(Ordering::SeqCst);
        }
    }

    /// Pin a reservation slot and return a cached slot handle.
    ///
    /// The returned handle can be used with `protect_fast` to avoid TLS lookups.
    #[inline]
    pub fn pin_cached(&self, index: usize) -> CachedSlot {
        debug_assert!(index < MAX_IDX, "index out of bounds");

        let reservations = self.reservations.load();
        let slot = &reservations.slots[index] as *const Reservation;

        // Safety: slot is valid for the lifetime of the collector
        let slot_ref = unsafe { &*slot };

        // Increment guard count
        let guards = slot_ref.guards.get();
        slot_ref.guards.set(guards + 1);

        // Get current epoch for cache
        let curr_epoch = self.epoch.load(Ordering::Relaxed);

        if guards == 0 {
            // First guard for this slot - mark as active AND set current era
            // This ensures try_retire sees our current era even before first protect()

            // Use Relaxed stores followed by SeqCst fence
            // This is equivalent to SeqCst store but may compile better
            slot_ref.era.store(curr_epoch, Ordering::Relaxed);
            slot_ref.list.store(ptr::null_mut(), Ordering::Relaxed);
            atomic::fence(Ordering::SeqCst);
        }

        CachedSlot {
            slot,
            epoch: &*self.epoch,
            last_epoch: Cell::new(curr_epoch),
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
            // Last guard for this slot - mark as inactive
            // Fast path: if list is null (empty), just store INVPTR with Release
            // This avoids the more expensive swap in the common case
            let list_val = slot.list.load(Ordering::Relaxed);
            if list_val.is_null() {
                // Empty list - just mark as inactive with Release
                slot.list.store(Reservation::INVPTR, Ordering::Release);
            } else if list_val != Reservation::INVPTR {
                // Non-empty list - need swap to get nodes for traversal
                let head = slot.list.swap(Reservation::INVPTR, Ordering::AcqRel);
                if !head.is_null() && head != Reservation::INVPTR {
                    // Safety: head is a valid reservation list of BatchLinks
                    unsafe { self.traverse(head) };
                }
            }
            // If list_val == INVPTR, we're already inactive (shouldn't happen normally)
        }
    }

    /// Unpin using a cached slot pointer, avoiding TLS lookup.
    ///
    /// # Safety
    ///
    /// The slot pointer must be valid and come from this collector.
    #[inline]
    pub unsafe fn unpin_cached(&self, slot: *const Reservation) {
        // Safety: caller guarantees slot is valid
        let slot = unsafe { &*slot };

        let guards = slot.guards.get();
        slot.guards.set(guards - 1);

        if guards == 1 {
            // Last guard for this slot - mark as inactive
            // Fast path: if list is null (empty), just store INVPTR with Release
            // This avoids the more expensive swap in the common case
            let list_val = slot.list.load(Ordering::Relaxed);
            if list_val.is_null() {
                // Empty list - just mark as inactive with Release
                slot.list.store(Reservation::INVPTR, Ordering::Release);
            } else if list_val != Reservation::INVPTR {
                // Non-empty list - need swap to get nodes for traversal
                let head = slot.list.swap(Reservation::INVPTR, Ordering::AcqRel);
                if !head.is_null() && head != Reservation::INVPTR {
                    // Safety: head is a valid reservation list of BatchLinks
                    unsafe { self.traverse(head) };
                }
            }
            // If list_val == INVPTR, we're already inactive (shouldn't happen normally)
        }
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

        // Add node to the batch using SlotArray
        batch.nodes.push(RetiredNode { header, reclaim });

        // Dynamic batching: try to retire at frequency threshold
        let count = batch.nodes.len;
        if count >= RETIRE_THRESHOLD || count % self.retire_freq == 0 {
            self.try_retire(batch);
        }
    }

    /// Attempt to retire nodes in the batch.
    ///
    /// This is the core retirement algorithm from the paper.
    pub fn try_retire(&self, batch: &mut Batch) {
        // SeqCst fence establishes total order with pin operations
        atomic::fence(Ordering::SeqCst);

        let node_count = batch.nodes.len;
        if node_count == 0 {
            return;
        }

        // Check if we have enough nodes for active threads
        let thread_count = self.reservations.threads.load(Ordering::Relaxed);
        if node_count <= thread_count {
            return;
        }

        let min_birth = batch.min_birth_era;

        // Get or allocate a SealedBatch from the freelist
        let sealed = if !batch.freelist.is_null() {
            // Reuse from freelist
            let s = batch.freelist;
            // Safety: freelist is valid
            unsafe {
                batch.freelist = (*s).next_free;
                (*s).reset();
            }
            s
        } else {
            // Allocate new (this should be rare after warmup)
            Box::into_raw(Box::new(SealedBatch::new()))
        };

        // Copy nodes to sealed batch and pre-allocate links
        // Safety: sealed is valid
        unsafe {
            let sb = &mut *sealed;
            for i in 0..node_count {
                let node = batch.nodes.get(i);
                sb.nodes.push(node);
                // Pre-allocate a link for each node
                sb.links.push(BatchLink {
                    batch: sealed,
                    next: ptr::null_mut(),
                });
            }
            sb.ref_count.store(REFC_PROTECT, Ordering::Relaxed);
        }

        // Acquire fence pairs with release in slot updates
        atomic::fence(Ordering::Acquire);

        // Single pass: attach links to reservation lists
        let mut link_index = 0;
        let mut active_count: i64 = (REFC_PROTECT as i64).wrapping_neg();

        'outer: for reservation in self.reservations.iter() {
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
                if link_index >= node_count {
                    break 'outer; // No more links
                }

                // Safety: sealed is valid, link_index is in bounds
                // Use raw pointer access to avoid aliasing issues with ref_count
                let link_ptr = unsafe {
                    let links_ptr = ptr::addr_of_mut!((*sealed).links);
                    (*links_ptr).get_mut_ptr(link_index)
                };
                link_index += 1;

                loop {
                    // Acquire: get current list head
                    let prev = slot.list.load(Ordering::Acquire);

                    // Thread became inactive, skip
                    if prev == Reservation::INVPTR {
                        break;
                    }

                    // Set next pointer for reservation list
                    // Safety: link_ptr is valid, synchronization through CAS below
                    unsafe {
                        (*link_ptr).next = prev;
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
        // Use raw pointer access to avoid aliasing issues with concurrent traversals
        let prev = unsafe {
            let ref_count_ptr = ptr::addr_of!((*sealed).ref_count);
            (*ref_count_ptr).fetch_add(active_count as u64, Ordering::Release)
        };
        let new_count = (prev as i64).wrapping_add(active_count);

        if new_count == 0 {
            // All threads have traversed (or no active threads), free the batch
            atomic::fence(Ordering::Acquire);
            // Safety: sealed has refcount 0
            unsafe { self.free_sealed_batch(sealed, batch) };
        }

        // Reset batch for reuse
        batch.nodes.clear();
        batch.min_birth_era = u64::MAX;
    }

    /// Force retirement of current batch.
    pub fn flush(&self) {
        // Safety: batches are only accessed by current thread
        let batch = unsafe { &mut *self.batches.load().get() };

        if batch.nodes.len > 0 {
            self.try_retire(batch);
        }
    }

    /// Traverse a reservation list, decrementing reference counts.
    ///
    /// # Safety
    ///
    /// `list` must be a valid reservation list head of BatchLinks.
    unsafe fn traverse(&self, mut list: *mut BatchLink) {
        // Get current thread's batch for freelist access
        let batch = unsafe { &mut *self.batches.load().get() };

        while !list.is_null() {
            let curr = list;

            // Get next before we potentially free this batch
            // Safety: curr is valid, memory synchronized through slot.list swap
            list = unsafe { (*curr).next };

            // Get the sealed batch for this link
            // Safety: curr is valid
            let sealed = unsafe { (*curr).batch };

            // Decrement reference count
            // Safety: sealed is valid
            // Use raw pointer access to avoid aliasing issues with concurrent try_retire
            let ref_count = unsafe { ptr::addr_of!((*sealed).ref_count) };
            if unsafe { (*ref_count).fetch_sub(1, Ordering::Release) } == 1 {
                // Last reference, acquire to synchronize with other threads
                atomic::fence(Ordering::Acquire);
                // Safety: sealed is valid, has refcount 0
                unsafe { self.free_sealed_batch(sealed, batch) };
            }
        }
    }

    /// Free all nodes in a sealed batch and return it to the freelist.
    ///
    /// # Safety
    ///
    /// - `sealed` must be a valid SealedBatch with reference count 0
    /// - All nodes in the batch must be valid
    unsafe fn free_sealed_batch(&self, sealed: *mut SealedBatch, batch: &mut Batch) {
        // Safety: sealed is valid
        let sb = unsafe { &mut *sealed };

        // Free all nodes in the batch
        for i in 0..sb.nodes.len {
            // Safety: i is in bounds
            let node = unsafe { sb.nodes.get(i) };
            // Call the reclaim function
            // Safety: node.header is valid
            let data_ptr = unsafe { Header::data_ptr_from_header::<u8>(node.header) };
            // Safety: reclaim was set correctly for this data type
            unsafe { (node.reclaim)(data_ptr) };
        }

        // Return sealed batch to freelist for reuse
        sb.next_free = batch.freelist;
        batch.freelist = sealed;
    }

    /// Free all nodes in a batch without deallocating (for Drop).
    ///
    /// # Safety
    ///
    /// - `batch` must be a valid Batch
    /// - All nodes in the batch must be valid
    unsafe fn free_batch(&self, batch: &mut Batch) {
        // Free all nodes in the batch
        for i in 0..batch.nodes.len {
            // Safety: i is in bounds
            let node = unsafe { batch.nodes.get(i) };
            // Call the reclaim function
            // Safety: node.header is valid
            let data_ptr = unsafe { Header::data_ptr_from_header::<u8>(node.header) };
            // Safety: reclaim was set correctly for this data type
            unsafe { (node.reclaim)(data_ptr) };
        }

        batch.nodes.clear();
        batch.min_birth_era = u64::MAX;

        // Free all sealed batches in the freelist
        let mut sealed = batch.freelist;
        while !sealed.is_null() {
            let next = unsafe { (*sealed).next_free };
            drop(unsafe { Box::from_raw(sealed) });
            sealed = next;
        }
        batch.freelist = ptr::null_mut();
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

            if batch.nodes.len > 0 || !batch.freelist.is_null() {
                // Safety: we have exclusive access during drop
                unsafe { self.free_batch(batch) };
            }
        }
    }
}

/// Per-slot reservation state.
pub(crate) struct Reservation {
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
#[derive(Clone, Copy)]
struct RetiredNode {
    /// Pointer to the header (and thus data).
    header: *mut Header,
    /// Reclaim function to call when freeing.
    reclaim: unsafe fn(*mut u8),
}

impl Default for RetiredNode {
    fn default() -> Self {
        Self {
            header: ptr::null_mut(),
            reclaim: |_| {},
        }
    }
}

/// A link in the reservation list, pointing to a sealed batch.
#[derive(Clone, Copy)]
struct BatchLink {
    /// Pointer to the sealed batch this link belongs to.
    batch: *mut SealedBatch,
    /// Next link in the reservation list (null if end of list).
    next: *mut BatchLink,
}

impl Default for BatchLink {
    fn default() -> Self {
        Self {
            batch: ptr::null_mut(),
            next: ptr::null_mut(),
        }
    }
}

/// Get the size of chunk at given slot index.
/// Slot 0 = CHUNK_BASE_SIZE, Slot 1 = 2*CHUNK_BASE_SIZE, etc.
#[inline]
const fn chunk_size(slot: usize) -> usize {
    CHUNK_BASE_SIZE << slot
}

/// A slot-based array that grows exponentially.
/// Each slot points to a chunk, with chunk sizes doubling.
/// This allows growth without copying existing data.
struct SlotArray<T> {
    /// Array of pointers to chunks.
    slots: [*mut T; MAX_SLOTS],
    /// Number of allocated slots.
    slot_count: usize,
    /// Total number of elements across all slots.
    len: usize,
}

impl<T: Copy + Default> SlotArray<T> {
    /// Create a new empty slot array.
    const fn new() -> Self {
        Self {
            slots: [ptr::null_mut(); MAX_SLOTS],
            slot_count: 0,
            len: 0,
        }
    }

    /// Get the total capacity of allocated slots.
    #[inline]
    fn capacity(&self) -> usize {
        if self.slot_count == 0 {
            0
        } else {
            // Sum of geometric series: BASE * (2^n - 1)
            CHUNK_BASE_SIZE * ((1 << self.slot_count) - 1)
        }
    }

    /// Push an element, allocating a new chunk if needed.
    #[inline]
    fn push(&mut self, value: T) {
        if self.len >= self.capacity() {
            self.grow();
        }

        // Find which slot and offset within slot
        let (slot, offset) = self.index_to_slot_offset(self.len);

        // Safety: slot is valid and allocated
        unsafe {
            *self.slots[slot].add(offset) = value;
        }
        self.len += 1;
    }

    /// Grow by allocating the next chunk.
    fn grow(&mut self) {
        debug_assert!(self.slot_count < MAX_SLOTS, "SlotArray overflow");

        let new_slot = self.slot_count;
        let size = chunk_size(new_slot);

        // Allocate new chunk
        let layout = std::alloc::Layout::array::<T>(size).unwrap();
        let ptr = unsafe { std::alloc::alloc(layout) as *mut T };

        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }

        // Initialize with defaults
        unsafe {
            for i in 0..size {
                ptr.add(i).write(T::default());
            }
        }

        self.slots[new_slot] = ptr;
        self.slot_count += 1;
    }

    /// Convert a linear index to (slot, offset within slot).
    #[inline]
    fn index_to_slot_offset(&self, index: usize) -> (usize, usize) {
        // Fast path for first chunk
        if index < CHUNK_BASE_SIZE {
            return (0, index);
        }

        // Find which slot contains this index
        // Cumulative capacity at slot s = BASE * (2^(s+1) - 1)
        // We need to find s such that BASE * (2^s - 1) <= index < BASE * (2^(s+1) - 1)
        let adjusted = (index / CHUNK_BASE_SIZE) + 1;
        let slot = (usize::BITS - adjusted.leading_zeros() - 1) as usize;
        let prev_capacity = CHUNK_BASE_SIZE * ((1 << slot) - 1);
        let offset = index - prev_capacity;

        (slot, offset)
    }

    /// Get element at index.
    #[inline]
    unsafe fn get(&self, index: usize) -> T {
        let (slot, offset) = self.index_to_slot_offset(index);
        unsafe { *self.slots[slot].add(offset) }
    }

    /// Get a mutable pointer to element at index.
    #[inline]
    unsafe fn get_mut_ptr(&mut self, index: usize) -> *mut T {
        let (slot, offset) = self.index_to_slot_offset(index);
        unsafe { self.slots[slot].add(offset) }
    }

    /// Clear the array (keeps allocations for reuse).
    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }
}

impl<T> Drop for SlotArray<T> {
    fn drop(&mut self) {
        for i in 0..self.slot_count {
            let size = chunk_size(i);
            let layout = std::alloc::Layout::array::<T>(size).unwrap();
            unsafe {
                std::alloc::dealloc(self.slots[i] as *mut u8, layout);
            }
        }
    }
}

/// A sealed batch that has been submitted for reclamation.
/// Uses slot-based arrays that grow exponentially.
/// Pooled for reuse via next_free pointer.
struct SealedBatch {
    /// Retired nodes in this batch.
    nodes: SlotArray<RetiredNode>,

    /// Links for the reservation list.
    links: SlotArray<BatchLink>,

    /// Reference count for the batch.
    ref_count: AtomicU64,

    /// Next batch in the freelist (when not in use).
    next_free: *mut SealedBatch,
}

impl SealedBatch {
    /// Create a new empty sealed batch.
    fn new() -> Self {
        Self {
            nodes: SlotArray::new(),
            links: SlotArray::new(),
            ref_count: AtomicU64::new(0),
            next_free: ptr::null_mut(),
        }
    }

    /// Reset the batch for reuse (keeps allocations).
    fn reset(&mut self) {
        self.nodes.clear();
        self.links.clear();
        self.ref_count.store(0, Ordering::Relaxed);
    }
}

/// A batch of nodes waiting to be retired.
///
/// This is the per-thread accumulation buffer.
/// Uses a slot-based array that grows exponentially without copying.
pub struct Batch {
    /// Retired nodes in this batch.
    nodes: SlotArray<RetiredNode>,

    /// Minimum birth era across all nodes in the batch.
    min_birth_era: u64,

    /// Freelist of SealedBatches for reuse (thread-local).
    freelist: *mut SealedBatch,
}

impl Default for Batch {
    fn default() -> Self {
        Self {
            nodes: SlotArray::new(),
            min_birth_era: u64::MAX,
            freelist: ptr::null_mut(),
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

    /// Test batch SlotArray storage
    #[test]
    fn test_batch_slot_array_storage() {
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

        // Store headers in batch using push
        unsafe {
            let b = &mut *batch.get();
            b.nodes.push(RetiredNode { header: header1, reclaim });
            b.nodes.push(RetiredNode { header: header2, reclaim });
            b.min_birth_era = 0;
        }

        // Verify we can read back the values
        unsafe {
            let b = &*batch.get();
            assert_eq!(b.nodes.len, 2);

            let data_ptr1 = Header::data_ptr_from_header::<u64>(b.nodes.get(0).header);
            assert_eq!(*data_ptr1, 11);

            let data_ptr2 = Header::data_ptr_from_header::<u64>(b.nodes.get(1).header);
            assert_eq!(*data_ptr2, 22);
        }

        // Free nodes
        unsafe {
            let b = &mut *batch.get();
            for i in 0..b.nodes.len {
                let node = b.nodes.get(i);
                let data_ptr = Header::data_ptr_from_header::<u8>(node.header);
                (node.reclaim)(data_ptr);
            }
            b.nodes.clear();
            b.min_birth_era = u64::MAX;
        }
    }

    /// Test retire and flush flow with SlotArray batch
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
            assert_eq!(batch.nodes.len, 2);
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
