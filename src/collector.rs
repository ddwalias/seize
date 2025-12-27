//! Public API for Crystalline-L memory reclamation.
//!
//! This module provides the user-facing types for safe memory reclamation:
//!
//! - [`Collector`]: The central manager for memory reclamation
//! - [`LocalHandle`]: Per-thread handle for allocation and retirement
//! - [`Guard`]: RAII guard for protecting pointer loads
//!
//! # Example
//!
//! ```ignore
//! use seize::{Collector, CrystallineBox};
//! use std::sync::atomic::{AtomicPtr, Ordering};
//!
//! // Create a collector (typically one per data structure)
//! let collector = Collector::new();
//!
//! // Get a thread-local handle
//! let handle = collector.handle();
//!
//! // Allocate an object (stamps birth era automatically)
//! let boxed = handle.allocate(42u64);
//! let ptr = boxed.into_raw();
//!
//! // Store in an atomic pointer
//! let atomic = AtomicPtr::new(ptr);
//!
//! // Protect loads with a guard
//! let guard = handle.pin(0);
//! let protected = guard.protect(&atomic);
//!
//! // Retire old pointers
//! unsafe { handle.retire(ptr); }
//! ```

use crate::crystalline_box::CrystallineBox;
use crate::header::Header;
use crate::raw;

use std::fmt;
use std::marker::PhantomData;
use std::num::NonZeroU64;
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};

/// Fast, efficient, and robust memory reclamation.
///
/// A `Collector` manages the state for Crystalline-L memory reclamation.
/// Typically, you create one collector per concurrent data structure.
///
/// # Configuration
///
/// The collector can be configured with:
/// - `MAX_IDX`: Number of reservation slots per thread (const generic, default 2)
/// - `epoch_frequency`: How often the global era advances
/// - `retire_frequency`: How often retirement is attempted
///
/// # Example
///
/// ```
/// use seize::Collector;
///
/// // Default configuration with 2 reservation slots
/// let collector: Collector = Collector::new();
///
/// // Custom number of slots
/// let collector4 = Collector::<4>::new();
/// ```
pub struct Collector<const MAX_IDX: usize = { raw::DEFAULT_MAX_IDX }> {
    raw: raw::Collector<MAX_IDX>,
    unique: *mut u8,
}

// Safety: Collector is designed for concurrent use
unsafe impl<const MAX_IDX: usize> Send for Collector<MAX_IDX> {}
unsafe impl<const MAX_IDX: usize> Sync for Collector<MAX_IDX> {}

impl<const MAX_IDX: usize> Collector<MAX_IDX> {
    const DEFAULT_EPOCH_FREQ: NonZeroU64 = NonZeroU64::new(110).unwrap();
    const DEFAULT_RETIRE_FREQ: usize = 120;

    /// Creates a new collector with default settings.
    pub fn new() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(Into::into)
            .unwrap_or(1);

        Self {
            raw: raw::Collector::with_threads(
                cpus,
                Self::DEFAULT_EPOCH_FREQ,
                Self::DEFAULT_RETIRE_FREQ,
            ),
            unique: Box::into_raw(Box::new(0u8)),
        }
    }

    /// Sets the frequency of epoch advancement.
    ///
    /// The epoch advances after this many allocations. Higher values
    /// mean less overhead but potentially higher memory usage.
    ///
    /// Pass `None` to disable epoch tracking entirely (not recommended
    /// as it removes protection against stalled threads).
    ///
    /// Default: 110
    pub fn epoch_frequency(mut self, n: Option<NonZeroU64>) -> Self {
        self.raw.epoch_frequency = n;
        self
    }

    /// Sets the frequency of retirement attempts.
    ///
    /// After this many retirements, `try_retire()` is called to attempt
    /// batch retirement. Higher values mean less overhead but potentially
    /// higher memory usage.
    ///
    /// Default: 120
    pub fn retire_frequency(mut self, n: usize) -> Self {
        self.raw.retire_freq = n;
        self
    }

    /// Get a thread-local handle for allocation and retirement.
    ///
    /// The handle is tied to the current thread and provides methods
    /// for allocating objects, pinning guards, and retiring pointers.
    #[inline]
    pub fn handle(&self) -> LocalHandle<'_, MAX_IDX> {
        LocalHandle {
            collector: self,
            _marker: PhantomData,
        }
    }

    /// Returns true if both references point to the same collector.
    pub fn ptr_eq(this: &Collector<MAX_IDX>, other: &Collector<MAX_IDX>) -> bool {
        ptr::eq(this.unique, other.unique)
    }
}

impl<const MAX_IDX: usize> Drop for Collector<MAX_IDX> {
    fn drop(&mut self) {
        unsafe {
            let _ = Box::from_raw(self.unique);
        }
    }
}

impl<const MAX_IDX: usize> Clone for Collector<MAX_IDX> {
    /// Creates a new independent collector with the same configuration.
    fn clone(&self) -> Self {
        Collector::new()
            .epoch_frequency(self.raw.epoch_frequency)
            .retire_frequency(self.raw.retire_freq)
    }
}

impl<const MAX_IDX: usize> Default for Collector<MAX_IDX> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_IDX: usize> fmt::Debug for Collector<MAX_IDX> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Collector")
            .field("max_idx", &MAX_IDX)
            .field("epoch", &self.raw.epoch.load(Ordering::Relaxed))
            .field("epoch_frequency", &self.raw.epoch_frequency)
            .field("retire_frequency", &self.raw.retire_freq)
            .finish()
    }
}

/// A thread-local handle for allocation and retirement.
///
/// The handle provides access to the collector's functionality:
/// - [`allocate`](Self::allocate): Allocate objects with hidden headers
/// - [`pin`](Self::pin): Create guards for protecting pointer loads
/// - [`retire`](Self::retire): Retire pointers for deferred deallocation
///
/// Handles are lightweight and can be created/dropped freely.
pub struct LocalHandle<'a, const MAX_IDX: usize = { raw::DEFAULT_MAX_IDX }> {
    collector: &'a Collector<MAX_IDX>,
    _marker: PhantomData<*mut ()>, // !Send
}

impl<'a, const MAX_IDX: usize> LocalHandle<'a, MAX_IDX> {
    /// Allocate a value with a hidden header.
    ///
    /// The returned [`CrystallineBox`] owns the allocation and will
    /// deallocate it when dropped. Use [`into_raw`](CrystallineBox::into_raw)
    /// to store the pointer in an atomic.
    ///
    /// The object is stamped with the current era for reclamation tracking.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let handle = collector.handle();
    /// let boxed = handle.allocate(MyNode { data: 42 });
    /// let ptr = boxed.into_raw();
    /// atomic.store(ptr, Ordering::Release);
    /// ```
    #[inline]
    pub fn allocate<T>(&self, value: T) -> CrystallineBox<T> {
        let birth_era = self.collector.raw.alloc_era();
        CrystallineBox::new(value, birth_era)
    }

    /// Pin a reservation slot and return a guard.
    ///
    /// The guard allows safe loading of atomic pointers via [`protect`](Guard::protect).
    /// Pointers loaded through the guard are guaranteed to remain valid until
    /// the guard is dropped.
    ///
    /// # Indexing
    ///
    /// Each thread has `MAX_IDX` reservation slots (default 2). Different
    /// slots can be used to protect different pointers simultaneously.
    ///
    /// # Panics
    ///
    /// Panics if `index >= MAX_IDX`.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let guard = handle.pin(0);
    /// let ptr = guard.protect(&atomic);
    /// // ptr is safe to dereference while guard is alive
    /// ```
    #[inline]
    pub fn pin(&self, index: usize) -> Guard<'a, MAX_IDX> {
        assert!(
            index < MAX_IDX,
            "index {} out of bounds (max {})",
            index,
            MAX_IDX
        );
        let cached_slot = self.collector.raw.pin_cached(index);
        Guard {
            collector: self.collector as *const _,
            index,
            cached_slot: Some(cached_slot),
            _marker: PhantomData,
        }
    }

    /// Retire a pointer for deferred deallocation.
    ///
    /// The object will be deallocated when no threads hold references to it.
    /// This may happen immediately or be deferred until later.
    ///
    /// # Safety
    ///
    /// - The pointer must have been allocated via [`allocate`](Self::allocate)
    /// - The pointer must no longer be accessible to any thread that enters
    ///   after it is removed from the data structure
    /// - The pointer must not have been retired before
    ///
    /// # Example
    ///
    /// ```ignore
    /// // After removing ptr from the data structure:
    /// unsafe { handle.retire(old_ptr); }
    /// ```
    #[inline]
    pub unsafe fn retire<T>(&self, ptr: *mut T) {
        debug_assert!(!ptr.is_null(), "attempted to retire null pointer");

        // Safety: ptr was allocated via allocate()
        let header = unsafe { Header::from_data_ptr(ptr) };

        // Reclaim function that drops T and deallocates
        unsafe fn reclaim<T>(data: *mut u8) {
            let ptr = data as *mut T;
            // Safety: ptr points to valid T that was allocated
            unsafe {
                ptr::drop_in_place(ptr);
                crate::crystalline_box::dealloc_raw(ptr);
            }
        }

        // Safety: header is valid, reclaim is correct for T
        unsafe { self.collector.raw.retire(header, reclaim::<T>) };
    }

    /// Retire a pointer with a custom reclaim function.
    ///
    /// This is useful when you need custom cleanup logic.
    ///
    /// # Safety
    ///
    /// Same as [`retire`](Self::retire), plus:
    /// - The reclaim function must correctly handle the data type
    #[inline]
    pub unsafe fn retire_with<T>(&self, ptr: *mut T, reclaim: unsafe fn(*mut T)) {
        debug_assert!(!ptr.is_null(), "attempted to retire null pointer");

        // Safety: ptr was allocated via allocate()
        let header = unsafe { Header::from_data_ptr(ptr) };

        // Safety: function pointers with same ABI can be transmuted
        let reclaim_wrapper: unsafe fn(*mut u8) = unsafe { std::mem::transmute(reclaim) };

        // Safety: header is valid, reclaim is caller-guaranteed correct
        unsafe { self.collector.raw.retire(header, reclaim_wrapper) };
    }

    /// Flush any pending retirements.
    ///
    /// Forces an attempt to retire the current batch. This is useful
    /// when you want to reclaim memory more eagerly.
    #[inline]
    pub fn flush(&self) {
        self.collector.raw.flush();
    }

    /// Get a reference to the collector.
    #[inline]
    pub fn collector(&self) -> &'a Collector<MAX_IDX> {
        self.collector
    }
}

impl<const MAX_IDX: usize> Clone for LocalHandle<'_, MAX_IDX> {
    fn clone(&self) -> Self {
        Self {
            collector: self.collector,
            _marker: PhantomData,
        }
    }
}

impl<const MAX_IDX: usize> fmt::Debug for LocalHandle<'_, MAX_IDX> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalHandle")
            .field("collector", &self.collector)
            .finish()
    }
}

/// A guard that protects pointer loads.
///
/// While a guard is alive, pointers loaded via [`protect`](Self::protect)
/// are guaranteed to remain valid (not deallocated).
///
/// # Indexing
///
/// Each guard is associated with a reservation slot index. Guards with
/// different indices can coexist and protect different pointers.
///
/// # Drop
///
/// When dropped, the guard releases its reservation and processes any
/// accumulated retirement work.
pub struct Guard<'a, const MAX_IDX: usize = { raw::DEFAULT_MAX_IDX }> {
    // Pointer to collector (null for unprotected guards)
    collector: *const Collector<MAX_IDX>,
    index: usize,
    // Cached slot for fast protect (None for unprotected guards)
    cached_slot: Option<raw::CachedSlot>,
    _marker: PhantomData<(&'a (), *mut ())>, // lifetime + !Send
}

impl<'a, const MAX_IDX: usize> Guard<'a, MAX_IDX> {
    /// Create an unprotected guard.
    ///
    /// Loads through an unprotected guard are not protected and may be
    /// immediately deallocated. This is only safe when you know no other
    /// thread has access to the data structure.
    ///
    /// # Safety
    ///
    /// The caller must ensure that no other thread can retire or access
    /// the pointers loaded through this guard.
    #[inline]
    pub const unsafe fn unprotected() -> Guard<'static, MAX_IDX> {
        Guard {
            collector: ptr::null(),
            index: 0,
            cached_slot: None,
            _marker: PhantomData,
        }
    }

    /// Returns true if this is an unprotected guard.
    #[inline]
    pub fn is_unprotected(&self) -> bool {
        self.collector.is_null()
    }

    /// Protect the load of an atomic pointer.
    ///
    /// The returned pointer is guaranteed to remain valid until this guard
    /// is dropped (or [`refresh`](Self::refresh) is called).
    ///
    /// For unprotected guards, this simply loads the pointer without protection.
    ///
    /// # Example
    ///
    /// ```ignore
    /// let guard = handle.pin(0);
    /// let ptr = guard.protect(&atomic);
    /// if !ptr.is_null() {
    ///     // Safe to dereference
    ///     let value = unsafe { &*ptr };
    /// }
    /// ```
    #[inline]
    pub fn protect<T>(&self, ptr: &AtomicPtr<T>) -> *mut T {
        match &self.cached_slot {
            Some(slot) => slot.protect(ptr),
            None => {
                // Unprotected: just load the pointer
                ptr.load(Ordering::Acquire)
            }
        }
    }

    /// Refresh the guard, releasing previous protections.
    ///
    /// After calling `refresh`, previously protected pointers may be
    /// deallocated. New pointers can be protected after refreshing.
    ///
    /// This is useful for long-running operations that want to release
    /// memory periodically.
    ///
    /// No-op for unprotected guards.
    #[inline]
    pub fn refresh(&mut self) {
        if !self.collector.is_null() {
            // Safety: collector is valid when not null
            unsafe {
                (*self.collector).raw.unpin(self.index);
                (*self.collector).raw.pin(self.index);
            }
        }
    }

    /// Get the reservation slot index for this guard.
    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }

    /// Get a reference to the collector, if this is a protected guard.
    ///
    /// Returns `None` for unprotected guards.
    #[inline]
    pub fn collector(&self) -> Option<&'a Collector<MAX_IDX>> {
        if self.collector.is_null() {
            None
        } else {
            // Safety: collector is valid when not null
            Some(unsafe { &*self.collector })
        }
    }
}

impl<const MAX_IDX: usize> Drop for Guard<'_, MAX_IDX> {
    fn drop(&mut self) {
        if !self.collector.is_null() {
            // Safety: collector is valid when not null
            unsafe {
                match &self.cached_slot {
                    Some(slot) => {
                        // Use cached slot pointer to avoid TLS lookup
                        (*self.collector).raw.unpin_cached(slot.slot_ptr());
                    }
                    None => {
                        (*self.collector).raw.unpin(self.index);
                    }
                }
            }
        }
    }
}

impl<const MAX_IDX: usize> fmt::Debug for Guard<'_, MAX_IDX> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Guard").field("index", &self.index).finish()
    }
}

/// A pointer that can be stored in an atomic and safely loaded.
///
/// This is a convenience wrapper around raw pointers that integrates
/// with the guard system.
pub struct Atomic<T> {
    ptr: AtomicPtr<T>,
}

impl<T> Atomic<T> {
    /// Create a new atomic pointer initialized to null.
    #[inline]
    pub const fn null() -> Self {
        Self {
            ptr: AtomicPtr::new(ptr::null_mut()),
        }
    }

    /// Create a new atomic pointer with the given value.
    #[inline]
    pub const fn new(ptr: *mut T) -> Self {
        Self {
            ptr: AtomicPtr::new(ptr),
        }
    }

    /// Load the pointer with protection from the guard.
    #[inline]
    pub fn load<const MAX_IDX: usize>(&self, guard: &Guard<'_, MAX_IDX>) -> *mut T {
        guard.protect(&self.ptr)
    }

    /// Store a pointer (without protection needed).
    #[inline]
    pub fn store(&self, ptr: *mut T, ordering: Ordering) {
        self.ptr.store(ptr, ordering);
    }

    /// Swap the pointer, returning the old value.
    #[inline]
    pub fn swap(&self, ptr: *mut T, ordering: Ordering) -> *mut T {
        self.ptr.swap(ptr, ordering)
    }

    /// Compare and swap the pointer.
    #[inline]
    pub fn compare_exchange(
        &self,
        current: *mut T,
        new: *mut T,
        success: Ordering,
        failure: Ordering,
    ) -> Result<*mut T, *mut T> {
        self.ptr.compare_exchange(current, new, success, failure)
    }

    /// Compare and swap (weak version).
    #[inline]
    pub fn compare_exchange_weak(
        &self,
        current: *mut T,
        new: *mut T,
        success: Ordering,
        failure: Ordering,
    ) -> Result<*mut T, *mut T> {
        self.ptr
            .compare_exchange_weak(current, new, success, failure)
    }

    /// Get a reference to the inner AtomicPtr.
    #[inline]
    pub fn as_atomic(&self) -> &AtomicPtr<T> {
        &self.ptr
    }
}

impl<T> Default for Atomic<T> {
    fn default() -> Self {
        Self::null()
    }
}

impl<T> fmt::Debug for Atomic<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Atomic")
            .field("ptr", &self.ptr.load(Ordering::Relaxed))
            .finish()
    }
}

impl<T> From<*mut T> for Atomic<T> {
    fn from(ptr: *mut T) -> Self {
        Self::new(ptr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    #[test]
    fn test_collector_creation() {
        let _collector = Collector::<2>::new();
    }

    #[test]
    fn test_handle_allocation() {
        let collector = Collector::<2>::new();
        let handle = collector.handle();

        let boxed = handle.allocate(42u64);
        assert_eq!(*boxed, 42);
    }

    #[test]
    fn test_guard_creation() {
        let collector = Collector::<2>::new();
        let handle = collector.handle();

        let _guard0 = handle.pin(0);
        let _guard1 = handle.pin(1);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn test_guard_out_of_bounds() {
        let collector = Collector::<2>::new();
        let handle = collector.handle();
        let _guard = handle.pin(2); // Should panic
    }

    #[test]
    fn test_protect_and_retire() {
        let collector = Collector::<2>::new();
        let handle = collector.handle();

        let boxed = handle.allocate(42u64);
        let ptr = boxed.into_raw();

        let atomic = AtomicPtr::new(ptr);

        let guard = handle.pin(0);
        let protected = guard.protect(&atomic);
        assert_eq!(protected, ptr);
        assert_eq!(unsafe { *protected }, 42);

        drop(guard);

        unsafe { handle.retire(ptr) };
    }

    #[test]
    fn test_drop_tracking() {
        let counter = Arc::new(AtomicUsize::new(0));

        struct Tracked(Arc<AtomicUsize>);
        impl Drop for Tracked {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let collector = Collector::<2>::new();
        let handle = collector.handle();

        // Allocate and retire
        let boxed = handle.allocate(Tracked(counter.clone()));
        let ptr = boxed.into_raw();
        unsafe { handle.retire(ptr) };

        // Flush to force retirement
        handle.flush();

        // Force deallocation by dropping collector
        drop(collector);

        // Object should be dropped
        assert_eq!(counter.load(Ordering::SeqCst), 1);
    }
}
