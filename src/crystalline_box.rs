//! CrystallineBox - A smart pointer for objects with hidden headers.
//!
//! This module provides `CrystallineBox<T>`, a Box-like smart pointer that
//! allocates objects with a hidden header placed immediately before the data.
//! The header contains only the birth era (1 word / 8 bytes) - all other
//! reclamation metadata is stored in the Batch structure.

use crate::header::Header;

use std::alloc::{self, Layout};
use std::marker::PhantomData;
use std::mem::{self, MaybeUninit};
use std::ops::{Deref, DerefMut};
use std::ptr::{self, NonNull};
use std::{fmt, hash};

/// A smart pointer for objects allocated with a hidden header.
///
/// `CrystallineBox<T>` is similar to `Box<T>`, but allocates extra space before
/// the data for a [`Header`] used by the memory reclamation system.
///
/// # Memory Layout
///
/// ```text
/// +-------------------+
/// | Header (8 bytes)  |  <- Allocation start (birth_era only)
/// +-------------------+
/// | Padding (if any)  |  <- For T's alignment
/// +-------------------+
/// | User Data (T)     |  <- CrystallineBox::ptr points here
/// +-------------------+
/// ```
///
/// # Usage
///
/// ```ignore
/// let collector = Collector::new();
/// let handle = collector.handle();
///
/// // Allocate with the collector (stamps birth era)
/// let boxed = handle.allocate(MyData { value: 42 });
///
/// // Convert to raw pointer for atomic storage
/// let raw = boxed.into_raw();
/// atomic_ptr.store(raw, Ordering::Release);
///
/// // Later, reconstruct and drop
/// unsafe { drop(CrystallineBox::from_raw(raw)); }
/// ```
pub struct CrystallineBox<T> {
    ptr: NonNull<T>,
    _marker: PhantomData<T>,
}

// Safety: CrystallineBox owns its data, same as Box
unsafe impl<T: Send> Send for CrystallineBox<T> {}
unsafe impl<T: Sync> Sync for CrystallineBox<T> {}

impl<T> CrystallineBox<T> {
    /// Allocate a new CrystallineBox with the given value and birth era.
    ///
    /// The birth era is stored in the hidden header and used by the
    /// reclamation algorithm to determine when it's safe to free objects.
    #[inline]
    pub fn new(value: T, birth_era: u64) -> Self {
        let layout = Self::layout();

        // Allocate memory for Header + T
        let allocation = unsafe { alloc::alloc(layout) };
        if allocation.is_null() {
            alloc::handle_alloc_error(layout);
        }

        // Initialize header
        let header = allocation as *mut Header;
        unsafe {
            (*header).init(birth_era);
        }

        // Calculate data pointer
        let data_offset = Header::offset_to_data::<T>();
        let data_ptr = unsafe { allocation.add(data_offset) as *mut T };

        // Initialize data
        unsafe {
            ptr::write(data_ptr, value);
        }

        Self {
            ptr: unsafe { NonNull::new_unchecked(data_ptr) },
            _marker: PhantomData,
        }
    }

    /// Create a CrystallineBox without initializing the value.
    ///
    /// # Safety
    ///
    /// The caller must initialize the value before reading it.
    #[inline]
    pub unsafe fn new_uninit(birth_era: u64) -> CrystallineBox<MaybeUninit<T>> {
        let layout = Layout::new::<Header>()
            .extend(Layout::new::<MaybeUninit<T>>())
            .expect("layout overflow")
            .0
            .pad_to_align();

        // Safety: layout is valid
        let allocation = unsafe { alloc::alloc(layout) };
        if allocation.is_null() {
            alloc::handle_alloc_error(layout);
        }

        let header = allocation as *mut Header;
        // Safety: header is valid, just allocated
        unsafe { (*header).init(birth_era) };

        let data_offset = Header::offset_to_data::<MaybeUninit<T>>();
        // Safety: data_offset is within allocation
        let data_ptr = unsafe { allocation.add(data_offset) as *mut MaybeUninit<T> };

        CrystallineBox {
            // Safety: data_ptr is non-null
            ptr: unsafe { NonNull::new_unchecked(data_ptr) },
            _marker: PhantomData,
        }
    }

    /// Get the layout for allocating Header + T.
    #[inline]
    fn layout() -> Layout {
        Layout::new::<Header>()
            .extend(Layout::new::<T>())
            .expect("layout overflow")
            .0
            .pad_to_align()
    }

    /// Get a reference to the hidden header.
    #[inline]
    pub(crate) fn header(&self) -> &Header {
        unsafe {
            let header_ptr = Header::from_data_ptr(self.ptr.as_ptr());
            &*header_ptr
        }
    }

    /// Consume the box and return the raw pointer to the data.
    ///
    /// The pointer can be stored in an `AtomicPtr` and later reconstructed
    /// with [`from_raw`](Self::from_raw).
    ///
    /// This does not deallocate the memory. The caller is responsible for
    /// either reconstructing the box or manually deallocating.
    #[inline]
    pub fn into_raw(self) -> *mut T {
        let ptr = self.ptr.as_ptr();
        mem::forget(self);
        ptr
    }

    /// Reconstruct a CrystallineBox from a raw pointer.
    ///
    /// # Safety
    ///
    /// - The pointer must have been obtained from [`into_raw`](Self::into_raw)
    ///   on a `CrystallineBox<T>` with the same type T.
    /// - The pointer must not have been freed.
    /// - There must be no other CrystallineBox instances for this allocation.
    #[inline]
    pub unsafe fn from_raw(ptr: *mut T) -> Self {
        debug_assert!(
            !ptr.is_null(),
            "CrystallineBox::from_raw called with null pointer"
        );
        Self {
            // Safety: caller guarantees ptr is non-null and valid
            ptr: unsafe { NonNull::new_unchecked(ptr) },
            _marker: PhantomData,
        }
    }

    /// Get the raw pointer without consuming the box.
    #[inline]
    pub fn as_ptr(&self) -> *mut T {
        self.ptr.as_ptr()
    }

    /// Leak the box, returning a mutable reference.
    ///
    /// The memory will never be freed unless it is later passed to
    /// [`from_raw`](Self::from_raw) and dropped.
    #[inline]
    pub fn leak(b: Self) -> &'static mut T {
        unsafe { &mut *b.into_raw() }
    }
}

impl<T> CrystallineBox<MaybeUninit<T>> {
    /// Assume the value is initialized and convert to CrystallineBox<T>.
    ///
    /// # Safety
    ///
    /// The value must have been properly initialized.
    #[inline]
    pub unsafe fn assume_init(self) -> CrystallineBox<T> {
        let ptr = self.into_raw() as *mut T;
        CrystallineBox {
            // Safety: ptr was non-null from the original box
            ptr: unsafe { NonNull::new_unchecked(ptr) },
            _marker: PhantomData,
        }
    }
}

impl<T> Drop for CrystallineBox<T> {
    fn drop(&mut self) {
        unsafe {
            // Drop the value in place
            ptr::drop_in_place(self.ptr.as_ptr());

            // Calculate header address and deallocate from there
            let header_ptr = Header::from_data_ptr(self.ptr.as_ptr());
            let layout = Self::layout();
            alloc::dealloc(header_ptr as *mut u8, layout);
        }
    }
}

impl<T> Deref for CrystallineBox<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        unsafe { self.ptr.as_ref() }
    }
}

impl<T> DerefMut for CrystallineBox<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        unsafe { self.ptr.as_mut() }
    }
}

impl<T> AsRef<T> for CrystallineBox<T> {
    #[inline]
    fn as_ref(&self) -> &T {
        self
    }
}

impl<T> AsMut<T> for CrystallineBox<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut T {
        self
    }
}

impl<T: fmt::Debug> fmt::Debug for CrystallineBox<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

impl<T: fmt::Display> fmt::Display for CrystallineBox<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&**self, f)
    }
}

impl<T: PartialEq> PartialEq for CrystallineBox<T> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: Eq> Eq for CrystallineBox<T> {}

impl<T: PartialOrd> PartialOrd for CrystallineBox<T> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        (**self).partial_cmp(&**other)
    }
}

impl<T: Ord> Ord for CrystallineBox<T> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (**self).cmp(&**other)
    }
}

impl<T: hash::Hash> hash::Hash for CrystallineBox<T> {
    fn hash<H: hash::Hasher>(&self, state: &mut H) {
        (**self).hash(state)
    }
}

impl<T: Default> Default for CrystallineBox<T> {
    fn default() -> Self {
        Self::new(T::default(), 0)
    }
}

impl<T: Clone> Clone for CrystallineBox<T> {
    fn clone(&self) -> Self {
        let birth_era = self.header().birth();
        Self::new((**self).clone(), birth_era)
    }
}

impl<T> From<T> for CrystallineBox<T> {
    fn from(value: T) -> Self {
        Self::new(value, 0)
    }
}

impl<T> std::borrow::Borrow<T> for CrystallineBox<T> {
    fn borrow(&self) -> &T {
        self
    }
}

impl<T> std::borrow::BorrowMut<T> for CrystallineBox<T> {
    fn borrow_mut(&mut self) -> &mut T {
        self
    }
}

/// Deallocate a CrystallineBox from a raw pointer without running the destructor.
///
/// This is used by the reclamation system when we know T has already been dropped.
///
/// # Safety
///
/// - The pointer must have been obtained from `CrystallineBox::into_raw`.
/// - The value at the pointer must have already been dropped or be safe to leak.
/// - The pointer must not be used after this call.
#[inline]
pub unsafe fn dealloc_raw<T>(ptr: *mut T) {
    // Safety: caller guarantees ptr was from CrystallineBox::into_raw
    let header_ptr = unsafe { Header::from_data_ptr(ptr) };
    let layout = Layout::new::<Header>()
        .extend(Layout::new::<T>())
        .expect("layout overflow")
        .0
        .pad_to_align();
    // Safety: header_ptr is valid and layout matches the allocation
    unsafe { alloc::dealloc(header_ptr as *mut u8, layout) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn test_basic_allocation() {
        let boxed = CrystallineBox::new(42u64, 100);
        assert_eq!(*boxed, 42);
        assert_eq!(boxed.header().birth(), 100);
    }

    #[test]
    fn test_into_raw_from_raw() {
        let boxed = CrystallineBox::new(String::from("hello"), 50);
        let ptr = boxed.into_raw();

        unsafe {
            let recovered = CrystallineBox::from_raw(ptr);
            assert_eq!(*recovered, "hello");
            assert_eq!(recovered.header().birth(), 50);
        }
    }

    #[test]
    fn test_drop_tracking() {
        let counter = Arc::new(AtomicUsize::new(0));
        struct DropTracker(Arc<AtomicUsize>);
        impl Drop for DropTracker {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        {
            let _boxed = CrystallineBox::new(DropTracker(counter.clone()), 0);
        }

        assert_eq!(counter.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn test_deref() {
        struct Data {
            value: i32,
        }

        let boxed = CrystallineBox::new(Data { value: 123 }, 0);
        assert_eq!(boxed.value, 123);
    }

    #[test]
    fn test_deref_mut() {
        let mut boxed = CrystallineBox::new(vec![1, 2, 3], 0);
        boxed.push(4);
        assert_eq!(*boxed, vec![1, 2, 3, 4]);
    }

    #[test]
    fn test_alignment() {
        #[repr(align(64))]
        struct CacheAligned {
            #[allow(dead_code)]
            data: [u8; 64],
        }

        let boxed = CrystallineBox::new(CacheAligned { data: [0; 64] }, 0);

        let ptr = boxed.as_ptr();
        assert_eq!(ptr as usize % 64, 0, "data should be 64-byte aligned");
    }

    #[test]
    fn test_header_access() {
        let boxed = CrystallineBox::new(42u32, 999);

        let header = boxed.header();
        assert_eq!(header.birth(), 999);

        // Header fields can be modified through header reference
        header.set_birth(1000);
        assert_eq!(header.birth(), 1000);
    }

    #[test]
    fn test_zero_sized_type() {
        let boxed = CrystallineBox::new((), 42);
        assert_eq!(*boxed, ());
        assert_eq!(boxed.header().birth(), 42);
    }
}
