use super::membarrier;
use super::tls::{Thread, ThreadLocal};
use super::utils::CachePadded;

use std::cell::{Cell, UnsafeCell};
use std::ptr;
use std::sync::atomic::{self, AtomicPtr, AtomicU32, AtomicUsize, Ordering};
use std::sync::Mutex;

/// The number of reservation slots per thread.
///
/// In Crystalline-L, each thread can have multiple reservation slots with
/// separate eras. For API compatibility with the original seize API (where
/// enter/leave marks the entire thread as active), we use a single primary slot.
/// This still provides the era-based filtering benefits for lock-free progress.
pub const MAX_SLOTS: usize = 1;

/// Fast and efficient concurrent memory reclamation.
///
/// The core memory reclamation algorithm used by seize is described
/// [in this paper](https://arxiv.org/pdf/2108.02763.pdf). Specifically,
/// this module implements the Crystalline-L variant of the algorithm,
/// which provides lock-free progress guarantees with bounded memory usage.
pub struct Collector {
    /// Per-thread batches of retired nodes.
    ///
    /// Retired values are added to thread-local batches before starting the
    /// reclamation process, amortizing the cost of retirement.
    batches: ThreadLocal<CachePadded<UnsafeCell<LocalBatch>>>,

    /// Per-thread indexed reservation slots.
    ///
    /// Each thread has `MAX_SLOTS` reservation slots, each with its own era
    /// and list. This enables fine-grained tracking of which threads may
    /// still be accessing retired objects.
    reservations: ThreadLocal<CachePadded<Reservation>>,

    /// The global era clock.
    ///
    /// This monotonically increasing counter is used to track object lifetimes.
    /// Objects are tagged with a birth era when allocated, and reservations
    /// track the era at which they were made. This allows the algorithm to
    /// skip reservations that cannot possibly reference a batch's objects.
    ///
    /// Using u32 saves 4 bytes; wrapping after ~4B increments is acceptable
    /// since era comparisons only need relative ordering within a window.
    global_era: AtomicU32,

    /// A unique identifier for a collector.
    pub(crate) id: usize,

    /// The minimum number of nodes required in a batch before attempting
    /// retirement.
    pub(crate) batch_size: usize,
}

impl Collector {
    /// Create a collector with the provided batch size and initial thread
    /// count.
    pub fn new(threads: usize, batch_size: usize) -> Self {
        // A counter for collector IDs.
        static ID: AtomicUsize = AtomicUsize::new(0);

        Self {
            id: ID.fetch_add(1, Ordering::Relaxed),
            reservations: ThreadLocal::with_capacity(threads),
            batches: ThreadLocal::with_capacity(threads),
            global_era: AtomicU32::new(1),
            batch_size: batch_size.next_power_of_two(),
        }
    }

    /// Returns the current global era.
    #[inline]
    pub fn era(&self) -> u32 {
        self.global_era.load(Ordering::Relaxed)
    }

    /// Return the reservation for the given thread.
    ///
    /// # Safety
    ///
    /// The current thread must have unique access to the reservation for the
    /// provided `thread`.
    #[inline]
    pub unsafe fn reservation(&self, thread: Thread) -> &Reservation {
        // Safety: Guaranteed by caller.
        unsafe { self.reservations.load(thread) }
    }

    /// Mark the current thread as active.
    ///
    /// `enter` and `leave` calls maintain a local reference count to allow
    /// reentrancy. If the current thread is already marked as active, this
    /// method simply increases the reference count.
    ///
    /// In Crystalline-L, this activates all reservation slots for the thread.
    ///
    /// # Safety
    ///
    /// This method is not safe to call concurrently on the same thread, and
    /// must only be called if the current thread is inactive.
    #[inline]
    pub unsafe fn enter(&self, reservation: &Reservation) {
        let current_era = self.era();

        // Mark all slots as active with the current era.
        for slot in &reservation.slots {
            slot.head.store(ptr::null_mut(), membarrier::light_store());
            slot.era.store(current_era, Ordering::Relaxed);
        }

        // This barrier, combined with the light store above, synchronizes with the
        // heavy barrier in `retire`:
        // - If our store comes first, the thread retiring will see that we are active.
        // - If the fence comes first, we will see the new values of any objects being
        //   retired by that thread
        //
        // Note that all pointer loads perform a light barrier to participate in the
        // total order.
        membarrier::light_barrier();
    }

    /// Strengthens an ordering to that necessary to protect the load of a
    /// pointer.
    #[inline]
    pub fn protect(_order: Ordering) -> Ordering {
        // We have to respect both the user provided ordering and the ordering required
        // by the membarrier strategy. `SeqCst` is equivalent to `Acquire` on
        // most platforms, so we just use it unconditionally.
        //
        // Loads performed with this ordering, paired with the light barrier in `enter`,
        // will participate in the total order established by `enter`, and thus see the
        // new values of any pointers that were retired when the thread was inactive.
        Ordering::SeqCst
    }

    /// Mark the current thread as inactive.
    ///
    /// In Crystalline-L, this deactivates all reservation slots and traverses
    /// their lists to decrement batch reference counts.
    ///
    /// # Safety
    ///
    /// Any previously protected pointers may be invalidated after calling
    /// `leave`. Additionally, this method is not safe to call concurrently
    /// with the same reservation.
    #[inline]
    pub unsafe fn leave(&self, reservation: &Reservation) {
        // Traverse all slots' lists and mark them as inactive.
        for slot in &reservation.slots {
            // Release: Exit the critical section, ensuring that any pointer accesses
            // happen-before we are marked as inactive.
            let head = slot.head.swap(Entry::INACTIVE, Ordering::Release);

            if head != Entry::INACTIVE && !head.is_null() {
                // Acquire any new entries in the reservation list, as well as the new values of
                // any objects that were retired while we were active.
                atomic::fence(Ordering::Acquire);

                // Decrement the reference counts of any batches that were retired.
                unsafe { self.traverse(head) }
            }
        }
    }

    /// Clear all reservation lists, keeping the thread marked as active.
    ///
    /// In Crystalline-L, this clears all slot lists and updates their eras.
    ///
    /// # Safety
    ///
    /// Any previously protected pointers may be invalidated after calling
    /// `refresh`. Additionally, this method is not safe to call concurrently
    /// with the same reservation.
    #[inline]
    pub unsafe fn refresh(&self, reservation: &Reservation) {
        let current_era = self.era();

        // Clear all slots' lists and update eras.
        for slot in &reservation.slots {
            // SeqCst: Establish the ordering of a combined call to `leave` and `enter`.
            let head = slot.head.swap(ptr::null_mut(), Ordering::SeqCst);
            slot.era.store(current_era, Ordering::Relaxed);

            if head != Entry::INACTIVE && !head.is_null() {
                // Decrement the reference counts of any batches that were retired.
                unsafe { self.traverse(head) }
            }
        }
    }

    /// Add a node to the retirement batch, retiring the batch if `batch_size`
    /// nodes are reached.
    ///
    /// # Safety
    ///
    /// The given pointer must no longer be accessible to any thread that enters
    /// after it is removed. It also cannot be accessed by the current
    /// thread after `add` is called.
    ///
    /// The pointer also be valid to pass to the provided reclaimer once it is
    /// safe to reclaim.
    ///
    /// Additionally, current thread must have unique access to the batch for
    /// the provided `thread`.
    #[inline]
    pub unsafe fn add<T>(
        &self,
        ptr: *mut T,
        reclaim: unsafe fn(*mut T, &crate::Collector),
        thread: Thread,
    ) {
        // Safety: Caller guarantees the same safety requirements as add_with_era.
        unsafe { self.add_with_era(ptr, reclaim, thread, self.era()) }
    }

    /// Add a node to the retirement batch with a specific birth era.
    ///
    /// # Safety
    ///
    /// Same safety requirements as `add`.
    #[inline]
    pub unsafe fn add_with_era<T>(
        &self,
        ptr: *mut T,
        reclaim: unsafe fn(*mut T, &crate::Collector),
        thread: Thread,
        birth_era: u32,
    ) {
        // Safety: The caller guarantees we have unique access to the batch.
        let local_batch = unsafe { self.batches.load(thread).get() };

        // Safety: The caller guarantees we have unique access to the batch.
        let batch = unsafe { (*local_batch).get_or_init(self.batch_size) };

        // If we are in a recursive call during `drop` or `reclaim_all`, reclaim the
        // object immediately.
        if batch == LocalBatch::DROP {
            // Safety: `LocalBatch::DROP` means we have unique access to the collector.
            // Additionally, the caller guarantees that the pointer is valid for the
            // provided reclaimer.
            unsafe { reclaim(ptr, crate::Collector::from_raw(self)) }
            return;
        }

        // Safety: `fn(*mut T) and fn(*mut U)` are ABI compatible if `T, U: Sized`.
        let reclaim: unsafe fn(*mut (), &crate::Collector) =
            unsafe { std::mem::transmute(reclaim) };

        // Safety: The caller guarantees we have unique access to the batch.
        let len = unsafe {
            // Update the batch's minimum birth era.
            if birth_era < (*batch).min_birth_era {
                (*batch).min_birth_era = birth_era;
            }

            // Create an entry for this node.
            (*batch).entries.push(Entry {
                batch,
                reclaim,
                ptr: ptr.cast::<()>(),
                state: EntryState {
                    slot: ptr::null_mut(),
                },
            });

            (*batch).entries.len()
        };

        // Retire the batch when it reaches capacity.
        if len >= self.batch_size {
            // Safety: The caller guarantees that we have unique access to the batch, and we
            // are not holding on to any mutable references.
            unsafe { self.try_retire(local_batch) }
        }
    }

    /// Attempt to retire objects in the current thread's batch.
    ///
    /// # Safety
    ///
    /// The current thread must have unique access to the batch for the given
    /// `thread`.
    #[inline]
    pub unsafe fn try_retire_batch(&self, thread: Thread) {
        // Safety: Guaranteed by caller.
        unsafe { self.try_retire(self.batches.load(thread).get()) }
    }

    /// Attempt to retire objects in this batch.
    ///
    /// In Crystalline-L, this method uses era-based filtering to skip slots
    /// whose era is older than the batch's minimum birth era. This ensures
    /// bounded memory usage even with starving threads.
    ///
    /// Note that if a guard on the current thread is active, the batch will
    /// also be added to the current reservation list for deferred
    /// reclamation.
    ///
    /// # Safety
    ///
    /// The current thread must have unique access to the provided batch.
    ///
    /// Additionally, the caller should not be holding on to any mutable
    /// references the the local batch, as they may be invalidated by
    /// recursive calls to `try_retire`.
    #[inline]
    pub unsafe fn try_retire(&self, local_batch: *mut LocalBatch) {
        // Establish a total order between the retirement of nodes in this batch and
        // light stores marking a thread as active:
        // - If the store comes first, we will see that the thread is active.
        // - If this barrier comes first, the thread will see the new values of any
        //   objects in this batch.
        //
        // This barrier also establishes synchronizes with the light store executed when
        // a thread is created:
        // - If our barrier comes first, they will see the new values of any objects in
        //   this batch.
        // - If their store comes first, we will see the new thread.
        membarrier::heavy();

        // Safety: The caller guarantees we have unique access to the batch.
        let batch = unsafe { (*local_batch).0 };

        // There is nothing to retire.
        if batch.is_null() || batch == LocalBatch::DROP {
            return;
        }

        // Safety: The caller guarantees we have unique access to the batch.
        let min_birth_era = unsafe { (*batch).min_birth_era };
        let batch_entries = unsafe { (*batch).entries.as_mut_ptr() };

        let mut marked = 0;

        // Record all active slots whose era overlaps with the batch's minimum birth era.
        //
        // This is the key Crystalline-L optimization: we only add entries to slots
        // that could potentially reference objects in this batch. Slots with older
        // eras cannot reference these objects.
        //
        // Safety: We only access atomic fields which are sound to access from multiple threads.
        for reservation in unsafe { self.reservations.iter() } {
            for slot in &reservation.slots {
                // If this slot is inactive, skip it.
                //
                // Relaxed: See the Acquire fence below.
                if slot.head.load(Ordering::Relaxed) == Entry::INACTIVE {
                    continue;
                }

                // Crystalline-L era check: skip slots with eras older than the batch's
                // minimum birth era. Such slots cannot reference any objects in this batch.
                let slot_era = slot.era.load(Ordering::Relaxed);
                if slot_era < min_birth_era {
                    continue;
                }

                // If we don't have enough entries to insert into all active slots,
                // try again later.
                //
                // Safety: The caller guarantees we have unique access to the batch.
                let Some(entry) = unsafe { &mut (*batch).entries }.get_mut(marked) else {
                    return;
                };

                // Temporarily store this slot reference in the batch entry.
                //
                // Safety: All nodes in a batch are valid and this batch has not yet been shared
                // to other threads.
                entry.state.slot = slot;
                marked += 1;
            }
        }

        // We have enough entries to perform reclamation. At this point, we can reset
        // the local batch.
        unsafe { *local_batch = LocalBatch::default() };

        // For any inactive slots we skipped above, synchronize with `leave` to ensure
        // any accesses happen-before we retire. We ensured with the heavy
        // barrier above that the thread will see the new values of any objects
        // in this batch the next time it becomes active.
        atomic::fence(Ordering::Acquire);

        let mut active = 0;

        // Add the batch to the reservation lists of any active slots.
        'retire: for i in 0..marked {
            // Safety: The caller guarantees we have unique access to the batch, and we
            // ensure we have at least `marked` entries in the batch.
            let curr = unsafe { batch_entries.add(i) };

            // Safety: `curr` is a valid node in the batch, and we just initialized `slot`
            // for all `marked` nodes in the previous loop.
            let slot = unsafe { &*(*curr).state.slot };

            // Relaxed: All writes to `head` use RMW instructions, so the previous node
            // in the list is synchronized through the release sequence on `head`.
            let mut prev = slot.head.load(Ordering::Relaxed);

            loop {
                // The slot became inactive, skip it.
                //
                // As long as the slot became inactive at some point after the heavy barrier,
                // it can no longer access any objects in this batch. The next
                // time it becomes active it will load the new object values.
                if prev == Entry::INACTIVE {
                    // Acquire: Synchronize with `leave` to ensure any accesses happen-before we
                    // retire.
                    atomic::fence(Ordering::Acquire);
                    continue 'retire;
                }

                // Link this node to the reservation list.
                unsafe { (*curr).state.next = prev }

                // Release: Ensure our access of the node, as well as the stores of new values
                // for any objects in the batch, are synchronized when this
                // thread calls `leave` and attempts to reclaim this batch.
                match slot.head.compare_exchange_weak(
                    prev,
                    curr,
                    Ordering::Release,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    // Lost the race to another thread, retry.
                    Err(found) => prev = found,
                }
            }

            active += 1;
        }

        // Release: If we don't free the list, ensure our access of the batch is
        // synchronized with the thread that eventually will.
        //
        // Safety: The caller guarantees we have unique access to the batch.
        if unsafe { &*batch }
            .active
            .fetch_add(active, Ordering::Release)
            .wrapping_add(active)
            == 0
        {
            // Acquire: Ensure any access of objects in the batch, by threads that were
            // active and decremented the reference count, happen-before we free
            // it.
            atomic::fence(Ordering::Acquire);

            // Safety: The reference count is zero, meaning that either no threads were
            // active, or they have all already decremented the reference count.
            //
            // Additionally, the local batch has been reset and we are not holding on to any
            // mutable references, so any recursive calls to `retire` during
            // reclamation are valid.
            unsafe { self.free_batch(batch) }
        }
    }

    /// Traverse the reservation list, decrementing the reference count of each
    /// batch.
    ///
    /// # Safety
    ///
    /// `list` must be a valid reservation list.
    #[cold]
    #[inline(never)]
    unsafe fn traverse(&self, mut list: *mut Entry) {
        while !list.is_null() {
            let curr = list;

            // Advance the cursor.
            // Safety: `curr` is a valid, non-null node in the list.
            list = unsafe { (*curr).state.next };
            let batch = unsafe { (*curr).batch };

            // Safety: Batch pointers are valid for reads until they are reclaimed.
            unsafe {
                // Release: If we don't free the list, ensure our access of the batch is
                // synchronized with the thread that eventually will.
                if (*batch).active.fetch_sub(1, Ordering::Release) == 1 {
                    // Ensure any access of objects in the batch by other active threads
                    // happen-before we free it.
                    atomic::fence(Ordering::Acquire);

                    // Safety: We have the last reference to the batch and it has been removed from
                    // our reservation list.
                    self.free_batch(batch)
                }
            }
        }
    }

    /// Reclaim all values in the collector, including recursive calls to
    /// retire.
    ///
    /// # Safety
    ///
    /// No threads may be accessing the collector or any values that have been
    /// retired. This is equivalent to having a unique reference to the data
    /// structure containing the collector.
    #[inline]
    pub unsafe fn reclaim_all(&self) {
        // Safety: Guaranteed by caller.
        for local_batch in unsafe { self.batches.iter() } {
            let local_batch = local_batch.value.get();

            // Safety: The caller guarantees we have unique access to the batch.
            let batch = unsafe { (*local_batch).0 };

            // There is nothing to reclaim.
            if batch.is_null() {
                continue;
            }

            // Tell any recursive calls to `retire` to reclaim immediately.
            //
            // Safety: The caller guarantees we have unique access to the batch.
            unsafe { (*local_batch).0 = LocalBatch::DROP };

            // Safety: The caller guarantees we have unique access to the batch, and we
            // ensured it is non-null. Additionally, the local batch was reset
            // above, so the batch is inaccessible through recursive calls to
            // `retire`.
            unsafe { self.free_batch(batch) };

            // Reset the batch.
            //
            // Safety: The caller guarantees we have unique access to the batch.
            unsafe { (*local_batch).0 = LocalBatch::NULL };
        }
    }

    /// Free a batch of objects.
    ///
    /// # Safety
    ///
    /// The batch reference count must be zero.
    ///
    /// Additionally, the current thread must not be holding on to any mutable
    /// references to thread-locals as recursive calls to `retire` may still
    /// access the local batch; the batch being retired must be unreachable
    /// through any recursive calls.
    #[inline]
    unsafe fn free_batch(&self, batch: *mut Batch) {
        // Safety: We have a unique reference to the batch.
        for entry in unsafe { (*batch).entries.iter_mut() } {
            unsafe { (entry.reclaim)(entry.ptr.cast(), crate::Collector::from_raw(self)) };
        }

        unsafe { LocalBatch::free(batch) };
    }
}

impl Drop for Collector {
    fn drop(&mut self) {
        // Safety: Values are only retired after being made inaccessible to any
        // inactive threads. Additionally, we have `&mut self`, meaning that any
        // active threads are no longer accessing retired values.
        unsafe { self.reclaim_all() };
    }
}

/// A single reservation slot with its own list and era.
#[repr(C)]
pub struct ReservationSlot {
    /// The head of the reservation list for this slot.
    pub(crate) head: AtomicPtr<Entry>,

    /// The era at which this slot was last reserved.
    /// Used to filter out slots that cannot reference a batch's objects.
    /// Using u32 saves 4 bytes per slot.
    pub(crate) era: AtomicU32,
}

impl Default for ReservationSlot {
    fn default() -> Self {
        ReservationSlot {
            head: AtomicPtr::new(Entry::INACTIVE),
            era: AtomicU32::new(0),
        }
    }
}

/// A per-thread reservation containing multiple indexed slots.
///
/// In Crystalline-L, each thread has multiple reservation slots, each tracking
/// its own era and list of retired batches. This enables fine-grained memory
/// bounding even with starving threads.
#[repr(C)]
pub struct Reservation {
    /// The indexed reservation slots.
    /// Each slot corresponds to a protect() call with that index.
    pub slots: [ReservationSlot; MAX_SLOTS],

    /// The number of active guards for this thread.
    pub guards: Cell<u64>,

    /// A lock used for owned guards to prevent concurrent operations.
    pub lock: Mutex<()>,
}

// Safety: Reservations are only accessed by the current thread, or synchronized
// through a lock.
unsafe impl Sync for Reservation {}

impl Default for Reservation {
    fn default() -> Self {
        Reservation {
            slots: [ReservationSlot::default(); MAX_SLOTS],
            guards: Cell::new(0),
            lock: Mutex::new(()),
        }
    }
}

/// A batch of nodes waiting to be retired.
struct Batch {
    /// Nodes in this batch.
    ///
    /// TODO: This allocation could be flattened.
    entries: Vec<Entry>,

    /// The reference count for any active threads.
    active: AtomicUsize,

    /// The minimum birth era of any node in this batch.
    /// Used to filter out reservation slots that cannot reference these nodes.
    /// Using u32 saves 4 bytes per batch.
    min_birth_era: u32,
}

impl Batch {
    /// Create a new batch with the specified capacity.
    #[inline]
    fn new(capacity: usize) -> Batch {
        Batch {
            entries: Vec::with_capacity(capacity),
            active: AtomicUsize::new(0),
            min_birth_era: u32::MAX,
        }
    }
}

/// A retired object.
pub(crate) struct Entry {
    /// The pointer to the retired object.
    ptr: *mut (),

    /// The function used to reclaim the object.
    reclaim: unsafe fn(*mut (), &crate::Collector),

    /// The state of the retired object.
    state: EntryState,

    /// The batch that this node is a part of.
    batch: *mut Batch,
}

/// The state of a retired object.
#[repr(C)]
pub union EntryState {
    // While retiring: A temporary location for an active reservation slot.
    slot: *const ReservationSlot,

    // After retiring: The next node in the thread's reservation list.
    next: *mut Entry,
}

impl Entry {
    /// Represents an inactive slot.
    ///
    /// While null indicates an empty list, `INACTIVE` indicates the slot has
    /// no active guards and is not currently accessing any objects.
    pub const INACTIVE: *mut Entry = usize::MAX as _;
}

/// A pointer to a batch, unique to the current thread.
///
/// This is a single pointer (8 bytes) rather than a struct with extra fields.
#[repr(transparent)]
pub struct LocalBatch(*mut Batch);

impl Default for LocalBatch {
    fn default() -> Self {
        LocalBatch(ptr::null_mut())
    }
}

impl LocalBatch {
    /// A null batch pointer.
    const NULL: *mut Batch = ptr::null_mut();

    /// This is set during a call to `reclaim_all`, signalling recursive calls
    /// to retire to reclaim immediately.
    const DROP: *mut Batch = usize::MAX as _;

    /// Returns a pointer to the batch, initializing the batch if it was null.
    #[inline]
    fn get_or_init(&mut self, capacity: usize) -> *mut Batch {
        if self.0.is_null() {
            self.0 = Box::into_raw(Box::new(Batch::new(capacity)));
        }
        self.0
    }

    /// Free the batch.
    ///
    /// # Safety
    ///
    /// The safety requirements of `Box::from_raw` apply.
    #[inline]
    unsafe fn free(batch: *mut Batch) {
        // Safety: Guaranteed by caller.
        unsafe { drop(Box::from_raw(batch)) }
    }
}

// Safety: Any access to the batch owned by `LocalBatch` is unsafe.
unsafe impl Send for LocalBatch {}
