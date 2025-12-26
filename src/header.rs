//! Hidden header for memory reclamation metadata.
//!
//! Each allocated object has a header placed immediately before the user data
//! in memory. This header only contains the birth era - all other reclamation
//! metadata is stored in the Batch structure.

use std::sync::atomic::{AtomicU64, Ordering};

/// Hidden header placed before user data in memory.
///
/// ## Memory Layout
///
/// ```text
/// +-------------------------------------------+
/// | birth_era (8 bytes)                       |  <- Header start
/// +-------------------------------------------+
/// | USER DATA (T)                             |  <- CrystallineBox points here
/// +-------------------------------------------+
/// ```
///
/// The header only contains the birth era (epoch when allocated).
/// All other reclamation metadata (reference count, batch links, reclaim function)
/// is stored in the Batch structure when the object is retired.
#[repr(C)]
pub(crate) struct Header {
    /// Birth era (epoch when allocated).
    birth_era: AtomicU64,
}

impl Header {
    /// Size of the header in bytes.
    pub const SIZE: usize = std::mem::size_of::<Header>();

    /// Alignment of the header.
    #[allow(dead_code)]
    pub const ALIGN: usize = std::mem::align_of::<Header>();

    /// Initialize a new header with the given birth era.
    #[inline]
    pub fn init(&self, birth_era: u64) {
        self.birth_era.store(birth_era, Ordering::Relaxed);
    }

    /// Get the birth era of this node.
    #[inline]
    pub fn birth(&self) -> u64 {
        self.birth_era.load(Ordering::Relaxed)
    }

    /// Set the birth era.
    #[inline]
    #[allow(dead_code)]
    pub fn set_birth(&self, era: u64) {
        self.birth_era.store(era, Ordering::Relaxed);
    }

    // === Pointer Conversion ===

    /// Get the header pointer from a data pointer.
    ///
    /// # Safety
    ///
    /// The data pointer must have been allocated with a header prefix
    /// using the same layout calculation.
    #[inline]
    pub unsafe fn from_data_ptr<T>(data: *mut T) -> *mut Header {
        // Use byte_sub to preserve pointer provenance
        let offset = Self::offset_to_data::<T>();
        unsafe { (data as *mut u8).sub(offset) as *mut Header }
    }

    /// Get the data pointer from a header pointer.
    ///
    /// # Safety
    ///
    /// The header must be valid and properly aligned.
    #[inline]
    #[allow(dead_code)]
    pub unsafe fn to_data_ptr<T>(&self) -> *mut T {
        // Use byte_add to preserve pointer provenance
        let offset = Self::offset_to_data::<T>();
        unsafe { (self as *const Header as *mut u8).add(offset) as *mut T }
    }

    /// Get the data pointer from a raw header pointer.
    ///
    /// This version takes a raw pointer directly to avoid any provenance
    /// issues with dereferencing when working with exposed/recovered pointers.
    ///
    /// # Safety
    ///
    /// The header pointer must be valid and properly aligned.
    #[inline]
    pub unsafe fn data_ptr_from_header<T>(header: *mut Header) -> *mut T {
        let offset = Self::offset_to_data::<T>();
        unsafe { (header as *mut u8).add(offset) as *mut T }
    }

    /// Calculate the offset from header start to data start for type T.
    ///
    /// This accounts for alignment requirements of T.
    #[inline]
    pub const fn offset_to_data<T>() -> usize {
        let header_size = Self::SIZE;
        let data_align = std::mem::align_of::<T>();

        // Round up header size to data alignment
        let remainder = header_size % data_align;
        if remainder == 0 {
            header_size
        } else {
            header_size + (data_align - remainder)
        }
    }

    /// Calculate the total allocation size for Header + T.
    #[inline]
    #[allow(dead_code)]
    pub const fn allocation_size<T>() -> usize {
        Self::offset_to_data::<T>() + std::mem::size_of::<T>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_header_size() {
        // Header should be 1 word = 8 bytes on 64-bit
        assert_eq!(Header::SIZE, 8);
        assert_eq!(Header::ALIGN, 8);
    }

    #[test]
    fn test_offset_calculation() {
        // For u8, header is 8 bytes, u8 align is 1, so offset is 8
        assert_eq!(Header::offset_to_data::<u8>(), 8);

        // For u64, header is 8 bytes, u64 align is 8, offset is 8 (already aligned)
        assert_eq!(Header::offset_to_data::<u64>(), 8);

        // For u128, header is 8 bytes, u128 align is 16, offset is 16 (needs padding)
        assert_eq!(Header::offset_to_data::<u128>(), 16);

        // For a type with 32-byte alignment
        #[repr(align(32))]
        struct Aligned32(#[allow(dead_code)] u8);
        assert_eq!(Header::offset_to_data::<Aligned32>(), 32);

        // For a type with 64-byte alignment (cache line)
        #[repr(align(64))]
        struct Aligned64(#[allow(dead_code)] u8);
        assert_eq!(Header::offset_to_data::<Aligned64>(), 64);
    }
}
