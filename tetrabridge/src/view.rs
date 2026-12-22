use core::marker::PhantomData;
use core::ops::Range;

use cubecl::server::Handle;

use crate::{AllocationId, Context, Error, Scalar};

/// Borrowed read-only view over a contiguous typed range of a CubeCL GPU allocation.
#[derive(Debug)]
pub struct BufferView<'a, T: Scalar> {
    _context: &'a Context,
    _handle: &'a Handle,
    _marker: PhantomData<&'a [T]>,
}

impl<T: Scalar> Clone for BufferView<'_, T> {
    fn clone(&self) -> Self {
        Self {
            _context: self._context,
            _handle: self._handle,
            _marker: PhantomData,
        }
    }
}

impl<'a, T: Scalar> BufferView<'a, T> {
    /// Construct a borrowed read-only view from an owner's root CubeCL handle.
    ///
    /// # Safety
    /// - `handle` must be an un-offset root handle that remains live on `context`'s server for `'a`.
    /// - `allocation_id` must identify the root allocation across all aliases.
    /// - No concurrent writer (host or pending GPU work) may mutate `0..logical_len` for `'a`.
    pub unsafe fn from_handle(
        _context: &'a Context,
        _handle: &'a Handle,
        _allocation_id: AllocationId,
        _logical_len: usize,
        _capacity: usize,
    ) -> Result<Self, Error> {
        todo!("implemented in M1.T3")
    }

    #[must_use]
    pub fn len(&self) -> usize {
        todo!("implemented in M1.T3")
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        todo!("implemented in M1.T3")
    }

    #[must_use]
    pub fn offset(&self) -> usize {
        todo!("implemented in M1.T3")
    }

    #[must_use]
    pub fn allocation_id(&self) -> AllocationId {
        todo!("implemented in M1.T3")
    }

    #[must_use]
    pub fn context(&self) -> &Context {
        todo!("implemented in M1.T3")
    }

    pub fn slice(&self, _range: Range<usize>) -> Result<Self, Error> {
        todo!("implemented in M1.T3")
    }

    pub fn subview(&self, _offset: usize, _len: usize) -> Result<Self, Error> {
        todo!("implemented in M1.T3")
    }

    pub fn binding(&self) -> Result<BufferBinding<'_, T>, Error> {
        todo!("implemented in M1.T3")
    }
}

/// Borrowed writable view over a contiguous typed range of a CubeCL GPU allocation.
///
/// Writable views are neither `Copy` nor `Clone`.
#[derive(Debug)]
pub struct BufferViewMut<'a, T: Scalar> {
    _context: &'a Context,
    _handle: &'a Handle,
    _marker: PhantomData<&'a mut [T]>,
}

impl<'a, T: Scalar> BufferViewMut<'a, T> {
    /// Construct a borrowed writable view from an owner's root CubeCL handle.
    ///
    /// # Safety
    /// - `handle` must be an un-offset root handle that remains live on `context`'s server for `'a`.
    /// - `allocation_id` must identify the root allocation across all aliases.
    /// - The owner must guarantee exclusive access across all aliases (including
    ///   pending GPU work) for `'a`.
    pub unsafe fn from_handle(
        _context: &'a Context,
        _handle: &'a mut Handle,
        _allocation_id: AllocationId,
        _logical_len: usize,
        _capacity: usize,
    ) -> Result<Self, Error> {
        todo!("implemented in M1.T3")
    }

    #[must_use]
    pub fn len(&self) -> usize {
        todo!("implemented in M1.T3")
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        todo!("implemented in M1.T3")
    }

    #[must_use]
    pub fn offset(&self) -> usize {
        todo!("implemented in M1.T3")
    }

    #[must_use]
    pub fn allocation_id(&self) -> AllocationId {
        todo!("implemented in M1.T3")
    }

    #[must_use]
    pub fn context(&self) -> &Context {
        todo!("implemented in M1.T3")
    }

    #[must_use]
    pub fn reborrow(&mut self) -> BufferViewMut<'_, T> {
        todo!("implemented in M1.T3")
    }

    #[must_use]
    pub fn as_read(&self) -> BufferView<'_, T> {
        todo!("implemented in M1.T3")
    }

    pub fn slice_mut(&mut self, _range: Range<usize>) -> Result<BufferViewMut<'_, T>, Error> {
        todo!("implemented in M1.T3")
    }

    pub fn binding_mut(&mut self) -> Result<BufferBinding<'_, T>, Error> {
        todo!("implemented in M1.T3")
    }
}

/// Checked root-handle binding exported to a CubeCL kernel adapter.
#[derive(Debug)]
pub struct BufferBinding<'a, T: Scalar> {
    _handle: &'a Handle,
    _marker: PhantomData<&'a [T]>,
}

impl<'a, T: Scalar> BufferBinding<'a, T> {
    #[must_use]
    pub fn handle(&self) -> &'a Handle {
        todo!("implemented in M1.T3")
    }

    #[must_use]
    pub fn binding_len(&self) -> usize {
        todo!("implemented in M1.T3")
    }

    #[must_use]
    pub fn offset(&self) -> usize {
        todo!("implemented in M1.T3")
    }
}

/// Validate that `src` and `dst` belong to `ctx` and do not conflict on overlapping writes.
pub fn validate_pair<T: Scalar>(
    _ctx: &Context,
    _src: &BufferView<'_, T>,
    _dst: &BufferViewMut<'_, T>,
) -> Result<(), Error> {
    todo!("implemented in M1.T4")
}
