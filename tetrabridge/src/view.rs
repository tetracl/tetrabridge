use core::marker::PhantomData;
use core::ops::Range;

use cubecl::server::Handle;

use crate::element::{byte_len, narrow_index};
use crate::{AllocationId, Context, Error, Scalar};

/// What a readable and a writable view have in common: a checked range of one allocation.
///
/// Invariant: `offset + len <= capacity`, and `capacity` elements fit in the used part of
/// `handle`, which starts at byte 0.
#[derive(Debug, Clone, Copy)]
struct Span<'a> {
    context: &'a Context,
    handle: &'a Handle,
    allocation_id: AllocationId,
    /// First element, counted from the start of the allocation.
    offset: usize,
    len: usize,
    /// Elements of the allocation, with physical padding.
    capacity: usize,
}

impl<'a> Span<'a> {
    fn root<T: Scalar>(
        context: &'a Context,
        handle: &'a Handle,
        allocation_id: AllocationId,
        logical_len: usize,
        capacity: usize,
    ) -> Result<Self, Error> {
        context.ensure_not_failed()?;
        if handle.service != context.client().service_id() {
            return Err(Error::WrongContext);
        }
        if handle.offset_start.unwrap_or(0) != 0 {
            return Err(Error::UnsupportedBinding(
                "the handle starts inside its allocation; pass the root handle".into(),
            ));
        }
        // CubeCL rounds an allocation up and marks the excess as an offset at the end, also on
        // a root handle. The offset is a public field, so it may exceed the size.
        let usable = handle.size().saturating_sub(handle.offset_end.unwrap_or(0));
        let bytes = byte_len::<T>(capacity)?;
        if u64::try_from(bytes).map_err(|_| Error::Overflow)? > usable {
            let limit = usable / T::BYTE_SIZE as u64;
            return Err(Error::OutOfBounds {
                offset: 0,
                len: capacity,
                limit: usize::try_from(limit).unwrap_or(usize::MAX),
            });
        }
        if logical_len > capacity {
            return Err(Error::OutOfBounds {
                offset: 0,
                len: logical_len,
                limit: capacity,
            });
        }
        Ok(Self {
            context,
            handle,
            allocation_id,
            offset: 0,
            len: logical_len,
            capacity,
        })
    }

    /// The part `range` of this span, with `range` counted from the start of the span.
    fn slice(&self, range: Range<usize>) -> Result<Self, Error> {
        // Absolute indices first, so that an overflow is never reported as a bounds error.
        let offset = self
            .offset
            .checked_add(range.start)
            .ok_or(Error::Overflow)?;
        let len = range.end.checked_sub(range.start).ok_or(Error::Overflow)?;
        let end = offset.checked_add(len).ok_or(Error::Overflow)?;
        let limit = self.offset + self.len;
        if end > limit {
            return Err(Error::OutOfBounds { offset, len, limit });
        }
        Ok(Self {
            offset,
            len,
            ..*self
        })
    }

    /// Whether both spans have an element of one allocation in common.
    fn overlaps(&self, other: &Span<'_>) -> bool {
        self.allocation_id == other.allocation_id
            && self.offset.max(other.offset)
                < (self.offset + self.len).min(other.offset + other.len)
    }

    fn binding<T: Scalar>(&self) -> Result<BufferBinding<'a, T>, Error> {
        self.context.ensure_usable_here()?;
        let binding_len = (self.offset + self.len).max(1);
        if binding_len > self.capacity {
            return Err(Error::UnsupportedBinding(
                "an empty binding needs at least one backing element".into(),
            ));
        }
        Ok(BufferBinding {
            handle: self.handle,
            binding_len,
            offset: self.offset,
            len: self.len,
            _marker: PhantomData,
        })
    }
}

/// Borrowed read-only view over a contiguous typed range of a CubeCL GPU allocation.
#[derive(Debug)]
pub struct BufferView<'a, T: Scalar> {
    span: Span<'a>,
    _marker: PhantomData<&'a [T]>,
}

impl<T: Scalar> Clone for BufferView<'_, T> {
    fn clone(&self) -> Self {
        Self::from_span(self.span)
    }
}

impl<'a, T: Scalar> BufferView<'a, T> {
    /// Construct a borrowed read-only view from an owner's root CubeCL handle.
    ///
    /// `logical_len` is the number of elements the owner makes available, `capacity` the number
    /// of elements in the allocation, padding included.
    ///
    /// # Safety
    /// - `handle` must be the root handle of an allocation that stays live for `'a`.
    /// - The allocation and all pending work on it must belong to `context` or a clone of it, and
    ///   to its one ordered stream. Being on the same device is not enough.
    /// - `allocation_id` must identify the root allocation across all aliases.
    /// - The first `logical_len` elements must hold valid values of type `T` when they are read.
    /// - No writer (host or pending GPU work, through any alias) may change an element from the
    ///   launch or access that reads it through this view, or through any view or binding derived
    ///   from it, until that read has completed. Other elements may be written meanwhile.
    ///
    /// # Errors
    /// - [`Error::RuntimeFailure`] if a completion on `context` has failed.
    /// - [`Error::WrongContext`] if `handle` belongs to another device than `context`. A handle
    ///   of another context on the same device is not detected.
    /// - [`Error::UnsupportedBinding`] if `handle` starts inside its allocation. CubeCL returns
    ///   such handles when it packs several tensors into one allocation.
    /// - [`Error::Overflow`] if the size of `capacity` elements in bytes overflows.
    /// - [`Error::OutOfBounds`] unless `logical_len <= capacity` and `capacity` elements fit in
    ///   the used part of `handle`, which excludes the bytes CubeCL adds for alignment.
    pub unsafe fn from_handle(
        context: &'a Context,
        handle: &'a Handle,
        allocation_id: AllocationId,
        logical_len: usize,
        capacity: usize,
    ) -> Result<Self, Error> {
        Span::root::<T>(context, handle, allocation_id, logical_len, capacity).map(Self::from_span)
    }

    fn from_span(span: Span<'a>) -> Self {
        Self {
            span,
            _marker: PhantomData,
        }
    }

    /// Number of elements in the view. Padding is never counted.
    #[must_use]
    pub fn len(&self) -> usize {
        self.span.len
    }

    /// Return whether the view has no elements, so that it launches no work.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.span.len == 0
    }

    /// First element of the view, counted from the start of the allocation.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.span.offset
    }

    /// Identifier of the root allocation.
    #[must_use]
    pub fn allocation_id(&self) -> AllocationId {
        self.span.allocation_id
    }

    /// Context the allocation belongs to.
    #[must_use]
    pub fn context(&self) -> &Context {
        self.span.context
    }

    /// Return the part `range` of this view, counted from the start of this view.
    ///
    /// An empty range at the end is valid.
    ///
    /// # Errors
    /// - [`Error::Overflow`] if an index overflows or `range` ends before it starts.
    /// - [`Error::OutOfBounds`] if `range` ends past the end of this view.
    pub fn slice(&self, range: Range<usize>) -> Result<Self, Error> {
        self.span.slice(range).map(Self::from_span)
    }

    /// Export the root handle and the position of the view in it, for a kernel launch.
    ///
    /// # Errors
    /// - [`Error::RuntimeFailure`] if a completion on the context has failed, or on a thread other
    ///   than the one that made the context.
    /// - [`Error::UnsupportedBinding`] if the view is empty and its allocation has no element.
    pub fn binding(&self) -> Result<BufferBinding<'_, T>, Error> {
        self.span.binding()
    }
}

/// Borrowed writable view over a contiguous typed range of a CubeCL GPU allocation.
///
/// Writable views are neither `Copy` nor `Clone`.
#[derive(Debug)]
pub struct BufferViewMut<'a, T: Scalar> {
    span: Span<'a>,
    _marker: PhantomData<&'a mut [T]>,
}

impl<'a, T: Scalar> BufferViewMut<'a, T> {
    /// Construct a borrowed writable view from an owner's root CubeCL handle.
    ///
    /// `logical_len` is the number of elements the owner makes available, `capacity` the number
    /// of elements in the allocation, padding included.
    ///
    /// # Safety
    /// - `handle` must be the root handle of an allocation that stays live for `'a`.
    /// - The allocation and all pending work on it must belong to `context` or a clone of it, and
    ///   to its one ordered stream. Being on the same device is not enough.
    /// - `allocation_id` must identify the root allocation across all aliases.
    /// - The elements read through this view must hold valid values of type `T`.
    /// - Before any kernel launch or memory access through this view, or through any view or
    ///   binding derived from it, the owner must guarantee exclusive access to the elements
    ///   accessed, across all aliases and pending GPU work, until the access has completed. Other
    ///   elements may be in use meanwhile. The borrow of `handle` does not exclude a clone of it.
    ///
    /// # Errors
    /// As for [`BufferView::from_handle`].
    pub unsafe fn from_handle(
        context: &'a Context,
        handle: &'a mut Handle,
        allocation_id: AllocationId,
        logical_len: usize,
        capacity: usize,
    ) -> Result<Self, Error> {
        Span::root::<T>(context, handle, allocation_id, logical_len, capacity).map(Self::from_span)
    }

    fn from_span(span: Span<'a>) -> Self {
        Self {
            span,
            _marker: PhantomData,
        }
    }

    /// Number of elements in the view. Padding is never counted.
    #[must_use]
    pub fn len(&self) -> usize {
        self.span.len
    }

    /// Return whether the view has no elements, so that it launches no work.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.span.len == 0
    }

    /// First element of the view, counted from the start of the allocation.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.span.offset
    }

    /// Identifier of the root allocation.
    #[must_use]
    pub fn allocation_id(&self) -> AllocationId {
        self.span.allocation_id
    }

    /// Context the allocation belongs to.
    #[must_use]
    pub fn context(&self) -> &Context {
        self.span.context
    }

    /// Borrow the same range again for a shorter time.
    #[must_use]
    pub fn reborrow(&mut self) -> BufferViewMut<'_, T> {
        BufferViewMut::from_span(self.span)
    }

    /// Borrow the same range for reading. This view cannot be written meanwhile.
    #[must_use]
    pub fn as_read(&self) -> BufferView<'_, T> {
        BufferView::from_span(self.span)
    }

    /// Return the part `range` of this view, counted from the start of this view.
    ///
    /// The range is never rounded up to a vector boundary. An empty range at the end is valid.
    ///
    /// # Errors
    /// As for [`BufferView::slice`].
    pub fn slice_mut(&mut self, range: Range<usize>) -> Result<BufferViewMut<'_, T>, Error> {
        self.span.slice(range).map(BufferViewMut::from_span)
    }

    /// Export the root handle and the position of the view in it, for a kernel launch.
    ///
    /// # Errors
    /// As for [`BufferView::binding`].
    pub fn binding_mut(&mut self) -> Result<BufferBinding<'_, T>, Error> {
        self.span.binding()
    }
}

/// Checked root-handle binding exported to a CubeCL kernel adapter.
///
/// Element `i` of the view is element [`offset`](Self::offset)` + i` of [`handle`](Self::handle),
/// and the kernel needs the first [`binding_len`](Self::binding_len) elements of the handle.
///
/// The adapter must launch on the thread that made the context. This is checked when the binding
/// is made, not when it is used, see [`Context`].
///
/// The adapter must keep the kernel inside the view: it launches over [`len`](Self::len) elements,
/// none if the view is empty, and passes the offset and that length to the kernel. Nothing else
/// does this. CubeCL takes the length of a buffer from the used size of the handle, whatever
/// length the buffer argument was given. An adapter can shorten its clone of the handle by
/// `size_in_used() - binding_len * BYTE_SIZE` bytes with `Handle::offset_end`, so that the kernel
/// sees `binding_len` as the length of the buffer. Do not take this for protection on any backend:
/// with CubeCL 0.11.4 on Metal and CUDA, a kernel still writes past that length, also in a checked
/// launch.
#[derive(Debug)]
pub struct BufferBinding<'a, T: Scalar> {
    handle: &'a Handle,
    binding_len: usize,
    offset: usize,
    len: usize,
    _marker: PhantomData<&'a [T]>,
}

impl<'a, T: Scalar> BufferBinding<'a, T> {
    /// Root handle of the allocation. It starts at element 0 and may end in padding.
    #[must_use]
    pub fn handle(&self) -> &'a Handle {
        self.handle
    }

    /// Number of elements to bind, counted from the start of the allocation.
    ///
    /// The binding ends where the view ends, and does not reach padding or later elements. The
    /// one exception is an empty view at offset 0: it binds one element, which no kernel may
    /// access.
    #[must_use]
    pub fn binding_len(&self) -> usize {
        self.binding_len
    }

    /// First element of the view, counted from the start of the allocation.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Number of elements in the view: how many a kernel may access, from the offset on.
    ///
    /// Do not compute it from the binding length, which counts one element for an empty view at
    /// offset 0.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Return whether the view has no elements, so that it launches no work.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// [`offset`](Self::offset) as the kernel index type `I`.
    ///
    /// Succeeds only if [`binding_len`](Self::binding_len) fits in `I` too, so that no index
    /// into the binding overflows in the kernel.
    ///
    /// # Errors
    /// [`Error::Overflow`] if the offset or the binding length does not fit in `I`.
    pub fn offset_as<I: TryFrom<usize>>(&self) -> Result<I, Error> {
        narrow_index::<I>(self.binding_len)?;
        narrow_index(self.offset)
    }
}

/// Check that a kernel on `ctx` may read `src` and write `dst`, before it is launched.
///
/// Adjacent ranges, empty ranges and ranges of different allocations never conflict. The
/// allocation is recognised by its [`AllocationId`], so all aliases must carry the same one.
///
/// This checks one pair only. It says nothing about other views of the same allocation or
/// about pending work: exclusive access for the writer stays an obligation of the owner, see
/// [`BufferViewMut::from_handle`].
///
/// # Errors
/// - [`Error::WrongContext`] if `src` or `dst` belongs to a context not compatible with `ctx`.
/// - [`Error::RuntimeFailure`] if a completion on the context has failed, or on a thread other
///   than the one that made the context.
/// - [`Error::ConflictingAccess`] if the ranges overlap in one allocation.
pub fn validate_pair<T: Scalar>(
    ctx: &Context,
    src: &BufferView<'_, T>,
    dst: &BufferViewMut<'_, T>,
) -> Result<(), Error> {
    if !ctx.compatible_with(src.context()) || !ctx.compatible_with(dst.context()) {
        return Err(Error::WrongContext);
    }
    ctx.ensure_usable_here()?;
    if src.span.overlaps(&dst.span) {
        return Err(Error::ConflictingAccess);
    }
    Ok(())
}
