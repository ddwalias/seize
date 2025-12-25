//! Common memory reclaimers.
//!
//! Functions in this module can be passed to [`retire_with`](crate::LocalHandle::retire_with)
//! to free allocated memory with custom reclamation logic.
//!
//! Note: Most users should prefer [`retire`](crate::LocalHandle::retire) which automatically
//! handles dropping and deallocating. These functions are provided for advanced use cases.

use crate::crystalline_box;
use std::ptr;

/// Reclaims memory by dropping the value in place and deallocating.
///
/// This is the default reclaim function used by [`retire`](crate::LocalHandle::retire).
///
/// # Safety
///
/// - The pointer must have been allocated via [`allocate`](crate::LocalHandle::allocate)
/// - The type T must match the original allocation type
pub unsafe fn drop_and_dealloc<T>(ptr: *mut T) {
    unsafe {
        ptr::drop_in_place(ptr);
        crystalline_box::dealloc_raw(ptr);
    }
}

/// Reclaims memory by only dropping the value in place, without deallocating.
///
/// This is useful for static allocations or when the memory will be reused.
///
/// # Safety
///
/// - The pointer must point to a valid, initialized value of type T
/// - If the memory was allocated via [`allocate`](crate::LocalHandle::allocate),
///   the caller is responsible for eventually deallocating it
pub unsafe fn drop_in_place<T>(ptr: *mut T) {
    unsafe {
        ptr::drop_in_place(ptr);
    }
}

/// Reclaims memory by only deallocating, without running drop.
///
/// This is useful when the value has already been consumed or moved out.
///
/// # Safety
///
/// - The pointer must have been allocated via [`allocate`](crate::LocalHandle::allocate)
/// - The value must have been consumed or be safe to leak
pub unsafe fn dealloc_only<T>(ptr: *mut T) {
    unsafe {
        crystalline_box::dealloc_raw(ptr);
    }
}

/// Does nothing - a no-op reclaimer.
///
/// This is useful for static allocations that should never be freed.
///
/// # Safety
///
/// The caller is responsible for ensuring the memory is eventually freed
/// if it was dynamically allocated.
pub unsafe fn noop<T>(_ptr: *mut T) {
    // Do nothing
}
