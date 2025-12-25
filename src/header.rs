//! Hidden header for memory reclamation metadata.
//!
//! Each allocated object has a header placed immediately before the user data
//! in memory. This enables zero-allocation retirement and cache-friendly access.

use std::ptr;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

/// Marker value indicating an inactive thread reservation.
///
/// Uses `usize::MAX` which is never a valid pointer address.
pub(crate) const INVPTR: *mut Header = usize::MAX as *mut Header;

/// Protection addend to prevent premature reclamation during retirement.
///
/// Added to reference count before distributing nodes to reservation lists,
/// then subtracted after. This prevents the batch from being freed while
/// we're still setting up the reference counts.
pub(crate) const REFC_PROTECT: u64 = 1 << 63;

/// Hidden header placed before user data in memory.
///
/// The header uses union semantics for its fields - different fields are
/// active during different phases of the object's lifecycle:
///
/// ## Memory Layout
///
/// ```text
/// +-------------------------------------------+
/// | refc_or_bnext (8 bytes)                   |  <- Header start
/// +-------------------------------------------+
/// | birth_or_slot_or_next (8 bytes)           |
/// +-------------------------------------------+
/// | blink (8 bytes)                           |
/// +-------------------------------------------+
/// | USER DATA (T)                             |  <- CrystallineBox points here
/// +-------------------------------------------+
/// ```
///
/// ## Node Types
///
/// - **REFS**: First node retired to a batch. Holds the reference count.
/// - **SLOT**: Subsequent nodes in a batch. Each reserves one slot in a reservation list.
///
/// ## Field Usage by Phase
///
/// | Phase | refc_or_bnext | birth_or_slot_or_next | blink |
/// |-------|---------------|-----------------------|-------|
/// | Allocated | 0 | birth_era | null |
/// | In batch (SLOT) | next in batch | birth_era | -> REFS |
/// | In batch (REFS) | ref_count | min_birth_era | -> first SLOT |
/// | While retiring (SLOT) | next in batch | &Reservation | -> REFS |
/// | In reservation list | (ignored) | next in list | -> REFS |
#[repr(C)]
pub(crate) struct Header {
    /// REFS: Reference count for the batch.
    /// SLOT: Next node in the batch list.
    refc_or_bnext: AtomicU64,

    /// Before retire: Birth era (epoch when allocated).
    /// SLOT while retiring: Pointer to reservation slot.
    /// SLOT after retiring: Next pointer in reservation list.
    birth_or_slot_or_next: AtomicU64,

    /// REFS: Points to first SLOT node in batch.
    /// SLOT: Points to REFS node of this batch.
    blink: AtomicPtr<Header>,

    /// Reclaim function to call when freeing this node.
    /// Stored as a function pointer using AtomicPtr to preserve provenance
    /// for data pointers passed through the function.
    reclaim: AtomicPtr<()>,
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
        self.refc_or_bnext.store(0, Ordering::Relaxed);
        self.birth_or_slot_or_next
            .store(birth_era, Ordering::Relaxed);
        self.blink.store(ptr::null_mut(), Ordering::Relaxed);
        self.reclaim.store(ptr::null_mut(), Ordering::Relaxed);
    }

    // === Birth Era (before retirement) ===

    /// Get the birth era of this node.
    #[inline]
    pub fn birth(&self) -> u64 {
        self.birth_or_slot_or_next.load(Ordering::Relaxed)
    }

    /// Set the birth era (used by REFS to track minimum era in batch).
    #[inline]
    pub fn set_birth(&self, era: u64) {
        self.birth_or_slot_or_next.store(era, Ordering::Relaxed);
    }

    // === Reference Count (REFS node only) ===

    /// Get the reference count (REFS node only).
    #[inline]
    pub fn refc(&self) -> &AtomicU64 {
        &self.refc_or_bnext
    }

    /// Set the reference count (REFS node only).
    #[inline]
    pub fn set_refc(&self, count: u64) {
        self.refc_or_bnext.store(count, Ordering::Relaxed);
    }

    // === Batch Next (SLOT node only) ===

    /// Get the next node in the batch (SLOT node only).
    #[inline]
    pub fn bnext(&self) -> *mut Header {
        let addr = self.refc_or_bnext.load(Ordering::Relaxed) as usize;
        ptr::with_exposed_provenance_mut(addr)
    }

    /// Set the next node in the batch (SLOT node only).
    #[inline]
    pub fn set_bnext(&self, next: *mut Header) {
        // Expose the provenance so it can be recovered in bnext()
        let addr = next.expose_provenance();
        self.refc_or_bnext.store(addr as u64, Ordering::Relaxed);
    }

    // === Batch Link ===

    /// Get the blink pointer.
    /// - REFS: Points to first SLOT node.
    /// - SLOT: Points to REFS node.
    #[inline]
    pub fn blink(&self) -> *mut Header {
        self.blink.load(Ordering::Relaxed)
    }

    /// Set the blink pointer.
    #[inline]
    pub fn set_blink(&self, link: *mut Header) {
        self.blink.store(link, Ordering::Relaxed);
    }

    // === Reservation Slot (SLOT node during retirement) ===

    /// Get the reservation slot pointer (SLOT node during retirement).
    #[inline]
    pub fn slot(&self) -> *const () {
        let addr = self.birth_or_slot_or_next.load(Ordering::Relaxed) as usize;
        ptr::with_exposed_provenance(addr)
    }

    /// Set the reservation slot pointer (SLOT node during retirement).
    #[inline]
    pub fn set_slot(&self, slot: *const ()) {
        // Expose the provenance so it can be recovered in slot()
        let addr = slot.expose_provenance();
        self.birth_or_slot_or_next
            .store(addr as u64, Ordering::Relaxed);
    }

    // === Reservation List Next (SLOT node after retirement) ===

    /// Load the next pointer in reservation list.
    #[inline]
    pub fn load_next(&self, order: Ordering) -> *mut Header {
        let addr = self.birth_or_slot_or_next.load(order) as usize;
        ptr::with_exposed_provenance_mut(addr)
    }

    /// Store the next pointer in reservation list.
    #[inline]
    pub fn store_next(&self, next: *mut Header, order: Ordering) {
        let addr = next.expose_provenance();
        self.birth_or_slot_or_next.store(addr as u64, order);
    }

    /// Compare-and-swap the next pointer in reservation list.
    #[inline]
    #[allow(dead_code)]
    pub fn compare_exchange_next(
        &self,
        current: *mut Header,
        new: *mut Header,
        success: Ordering,
        failure: Ordering,
    ) -> Result<*mut Header, *mut Header> {
        let current_addr = current.expose_provenance() as u64;
        let new_addr = new.expose_provenance() as u64;
        match self
            .birth_or_slot_or_next
            .compare_exchange(current_addr, new_addr, success, failure)
        {
            Ok(addr) => Ok(ptr::with_exposed_provenance_mut(addr as usize)),
            Err(addr) => Err(ptr::with_exposed_provenance_mut(addr as usize)),
        }
    }

    // === Reclaim Function ===

    /// Get the reclaim function pointer.
    #[inline]
    pub fn reclaim_fn(&self) -> unsafe fn(*mut u8) {
        let ptr = self.reclaim.load(Ordering::Relaxed);
        // Safety: we always store valid function pointers via set_reclaim
        unsafe { std::mem::transmute(ptr) }
    }

    /// Set the reclaim function pointer.
    #[inline]
    pub fn set_reclaim(&self, f: unsafe fn(*mut u8)) {
        // Store function pointer as *mut () to preserve provenance
        let ptr = f as *mut ();
        self.reclaim.store(ptr, Ordering::Relaxed);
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
        // Header should be 4 words = 32 bytes on 64-bit
        assert_eq!(Header::SIZE, 32);
        assert_eq!(Header::ALIGN, 8);
    }

    #[test]
    fn test_offset_calculation() {
        // For u8, header is 32 bytes, u8 align is 1, so offset is 32
        assert_eq!(Header::offset_to_data::<u8>(), 32);

        // For u64, header is 32 bytes, u64 align is 8, offset is 32 (already aligned)
        assert_eq!(Header::offset_to_data::<u64>(), 32);

        // For u128, header is 32 bytes, u128 align is 16, offset is 32 (already aligned)
        assert_eq!(Header::offset_to_data::<u128>(), 32);

        // For a type with 32-byte alignment
        #[repr(align(32))]
        struct Aligned32(#[allow(dead_code)] u8);
        assert_eq!(Header::offset_to_data::<Aligned32>(), 32);

        // For a type with 64-byte alignment (cache line)
        #[repr(align(64))]
        struct Aligned64(#[allow(dead_code)] u8);
        assert_eq!(Header::offset_to_data::<Aligned64>(), 64);
    }

    #[test]
    fn test_invptr() {
        assert_eq!(INVPTR as usize, usize::MAX);
    }
}
