//! Host contract tests of the borrowed views (design section 5).

mod common;

use common::{SyncOutcome, stub_client, stub_client_with_control};
use cubecl::server::Handle;
use cubecl_environment::stream::StreamId;
use tetrabridge::{AllocationId, BufferView, BufferViewMut, Context, Error, Scalar};

fn context() -> Context {
    Context::from_cubecl(stub_client())
}

fn view<'a, T: Scalar>(
    ctx: &'a Context,
    handle: &'a Handle,
    logical_len: usize,
    capacity: usize,
) -> Result<BufferView<'a, T>, Error> {
    // SAFETY: the stub server has no memory and runs no kernel, so nothing is ever accessed.
    unsafe { BufferView::from_handle(ctx, handle, AllocationId::new(), logical_len, capacity) }
}

fn view_mut<'a, T: Scalar>(
    ctx: &'a Context,
    handle: &'a mut Handle,
    logical_len: usize,
    capacity: usize,
) -> Result<BufferViewMut<'a, T>, Error> {
    // SAFETY: the stub server has no memory and runs no kernel, so nothing is ever accessed.
    unsafe { BufferViewMut::from_handle(ctx, handle, AllocationId::new(), logical_len, capacity) }
}

/// Identity of the memory a handle refers to.
fn memory_id(handle: &Handle) -> impl PartialEq + std::fmt::Debug + use<> {
    handle.clone().binding().memory.id()
}

fn bounds(offset: usize, len: usize, limit: usize) -> Error {
    Error::OutOfBounds { offset, len, limit }
}

/// `(binding_len, offset)` of the binding of a view.
fn extent<T: Scalar>(view: &BufferView<'_, T>) -> (usize, usize) {
    let binding = view.binding().unwrap();
    (binding.binding_len(), binding.offset())
}

fn check_byte_extent<T: Scalar>() {
    let ctx = context();
    let bytes = 16 * T::BYTE_SIZE;
    let exact = ctx.client().empty(bytes);
    let one_byte_short = ctx.client().empty(bytes - 1);
    assert_eq!(view::<T>(&ctx, &exact, 16, 16).unwrap().len(), 16);
    assert_eq!(
        view::<T>(&ctx, &exact, 16, 17).unwrap_err(),
        bounds(0, 17, 16)
    );
    assert_eq!(
        view::<T>(&ctx, &one_byte_short, 15, 16).unwrap_err(),
        bounds(0, 16, 15)
    );
    let mut writable = exact.clone();
    assert_eq!(
        view_mut::<T>(&ctx, &mut writable, 0, 17).unwrap_err(),
        bounds(0, 17, 16)
    );
    // The byte size of the capacity overflows although the capacity does not.
    assert_eq!(
        view::<T>(&ctx, &exact, 0, usize::MAX / T::BYTE_SIZE + 1).unwrap_err(),
        Error::Overflow
    );
}

#[test]
fn byte_extent_is_checked_against_the_handle() {
    check_byte_extent::<f32>();
    check_byte_extent::<f64>();
    check_byte_extent::<u32>();
}

#[test]
fn logical_length_must_fit_in_the_capacity() {
    let ctx = context();
    let mut handle = ctx.client().empty(16 * f32::BYTE_SIZE);
    assert_eq!(
        view::<f32>(&ctx, &handle, 13, 12).unwrap_err(),
        bounds(0, 13, 12)
    );
    assert_eq!(
        view_mut::<f32>(&ctx, &mut handle, 13, 12).unwrap_err(),
        bounds(0, 13, 12)
    );
}

#[test]
fn a_handle_of_another_device_is_refused() {
    let (ctx, other) = (context(), context());
    let mut foreign = other.client().empty(16 * f32::BYTE_SIZE);
    assert_eq!(
        view::<f32>(&ctx, &foreign, 16, 16).unwrap_err(),
        Error::WrongContext
    );
    assert_eq!(
        view_mut::<f32>(&ctx, &mut foreign, 16, 16).unwrap_err(),
        Error::WrongContext
    );
}

#[test]
fn a_handle_that_starts_inside_the_allocation_is_refused() {
    let ctx = context();
    let handle = ctx.client().empty(16 * f32::BYTE_SIZE).offset_start(4);
    let err = view::<f32>(&ctx, &handle, 1, 1).unwrap_err();
    assert!(matches!(err, Error::UnsupportedBinding(_)), "got {err:?}");
}

#[test]
fn the_unused_end_of_a_handle_does_not_count_as_capacity() {
    let ctx = context();
    let handle = ctx.client().empty(16 * f32::BYTE_SIZE).offset_end(8);
    assert!(view::<f32>(&ctx, &handle, 14, 14).is_ok());
    assert_eq!(
        view::<f32>(&ctx, &handle, 14, 15).unwrap_err(),
        bounds(0, 15, 14)
    );
    // The offsets of a handle are public fields, so they can be nonsense.
    let nonsense = handle.offset_end(1 << 20);
    assert_eq!(
        view::<f32>(&ctx, &nonsense, 0, 1).unwrap_err(),
        bounds(0, 1, 0)
    );
}

#[test]
fn slices_accumulate_the_offset_and_stay_inside_their_parent() {
    let ctx = context();
    let handle = ctx.client().empty(112 * f32::BYTE_SIZE);
    let root = view::<f32>(&ctx, &handle, 101, 112).unwrap();

    let nested = root.slice(3..50).unwrap().slice(2..20).unwrap();
    assert_eq!((nested.offset(), nested.len()), (5, 18));
    assert_eq!(nested.allocation_id(), root.allocation_id());
    assert!(nested.context().compatible_with(&ctx));

    // Inside the allocation, but outside the parent. The indices are absolute.
    assert_eq!(nested.slice(0..19).unwrap_err(), bounds(5, 19, 23));
    assert_eq!(nested.slice(19..19).unwrap_err(), bounds(24, 0, 23));
}

#[test]
fn reversed_and_overflowing_ranges_are_refused() {
    let ctx = context();
    let mut handle = ctx.client().empty(16 * f32::BYTE_SIZE);
    let (start, end) = (5, 4);
    let mut root = view_mut::<f32>(&ctx, &mut handle, 16, 16).unwrap();
    assert_eq!(root.slice_mut(start..end).unwrap_err(), Error::Overflow);
    assert_eq!(
        root.as_read().slice(start..end).unwrap_err(),
        Error::Overflow
    );
    let mut shifted = root.slice_mut(1..16).unwrap();
    assert_eq!(
        shifted.slice_mut(usize::MAX..usize::MAX).unwrap_err(),
        Error::Overflow
    );
}

#[test]
fn empty_views_at_the_end_are_valid() {
    let ctx = context();
    let mut handle = ctx.client().empty(112 * f32::BYTE_SIZE);
    let mut root = view_mut::<f32>(&ctx, &mut handle, 101, 112).unwrap();
    let end = root.slice_mut(101..101).unwrap();
    assert!(end.is_empty());
    assert_eq!((end.offset(), end.len()), (101, 0));
    assert_eq!(extent(&end.as_read()), (101, 101));
}

#[test]
fn bindings_export_the_root_and_end_where_the_view_ends() {
    let ctx = context();
    let mut handle = ctx.client().empty(112 * f32::BYTE_SIZE);
    let memory = memory_id(&handle);
    let mut root = view_mut::<f32>(&ctx, &mut handle, 101, 112).unwrap();
    assert_eq!(extent(&root.as_read()), (101, 0));

    // Offset 3 and length 17 end at 20, which is not rounded up to 32.
    let mut part = root.slice_mut(3..20).unwrap();
    assert_eq!(extent(&part.as_read()), (20, 3));
    let binding = part.binding_mut().unwrap();
    assert_eq!((binding.binding_len(), binding.offset()), (20, 3));
    assert_eq!(binding.len(), 17);
    assert_eq!(memory_id(binding.handle()), memory);
    assert_eq!(binding.handle().size_in_used(), 112 * 4);
    assert_eq!(binding.handle().offset_start, Some(0));
}

#[test]
fn an_empty_binding_needs_one_backing_element() {
    let ctx = context();
    let one = ctx.client().empty(f64::BYTE_SIZE);
    let backed = view::<f64>(&ctx, &one, 0, 1).unwrap();
    assert_eq!(extent(&backed), (1, 0));
    // Only the length tells it from a view of the one element.
    let full = view::<f64>(&ctx, &one, 1, 1).unwrap();
    assert_eq!(extent(&full), (1, 0));
    let (backed, full) = (backed.binding().unwrap(), full.binding().unwrap());
    assert_eq!((backed.len(), backed.is_empty()), (0, true));
    assert_eq!((full.len(), full.is_empty()), (1, false));

    let mut none = ctx.client().empty(0);
    let err = view::<f64>(&ctx, &none, 0, 0)
        .unwrap()
        .binding()
        .unwrap_err();
    assert!(matches!(err, Error::UnsupportedBinding(_)), "got {err:?}");
    let mut unbacked = view_mut::<f64>(&ctx, &mut none, 0, 0).unwrap();
    let err = unbacked.binding_mut().unwrap_err();
    assert!(matches!(err, Error::UnsupportedBinding(_)), "got {err:?}");
}

#[test]
fn offsets_are_narrowed_only_if_the_whole_binding_fits() {
    let ctx = context();
    let handle = ctx.client().empty(300 * f32::BYTE_SIZE);
    let root = view::<f32>(&ctx, &handle, 300, 300).unwrap();

    let fits = root.slice(3..255).unwrap();
    assert_eq!(fits.binding().unwrap().offset_as::<u8>(), Ok(3));
    assert_eq!(fits.binding().unwrap().offset_as::<u32>(), Ok(3));
    let end_too_large = root.slice(3..256).unwrap();
    assert_eq!(
        end_too_large.binding().unwrap().offset_as::<u8>(),
        Err(Error::Overflow)
    );
}

#[test]
fn reborrowed_views_keep_the_range() {
    let ctx = context();
    let mut handle = ctx.client().empty(16 * u32::BYTE_SIZE);
    let mut root = view_mut::<u32>(&ctx, &mut handle, 16, 16).unwrap();
    let id = root.allocation_id();
    let mut part = root.slice_mut(4..9).unwrap();
    {
        let again = part.reborrow();
        assert_eq!((again.offset(), again.len()), (4, 5));
        assert_eq!(again.allocation_id(), id);
        assert!(again.context().compatible_with(&ctx));
    }
    assert_eq!((part.as_read().offset(), part.as_read().len()), (4, 5));
    assert_eq!(part.as_read().clone().allocation_id(), id);
}

#[test]
fn a_failed_context_gives_no_root_views_and_no_bindings() {
    let (client, control) = stub_client_with_control();
    let ctx = Context::from_cubecl(client);
    let handle = ctx.client().empty(16 * f32::BYTE_SIZE);
    let mut writable = ctx.client().empty(16 * f32::BYTE_SIZE);
    let before = view::<f32>(&ctx, &handle, 16, 16).unwrap();
    let mut before_mut = view_mut::<f32>(&ctx, &mut writable, 16, 16).unwrap();
    control.next_sync(SyncOutcome::Fail);
    let failure = ctx.sync().unwrap_err();

    assert_eq!(before.binding().unwrap_err(), failure);
    assert_eq!(before_mut.binding_mut().unwrap_err(), failure);
    assert_eq!(view::<f32>(&ctx, &handle, 16, 16).unwrap_err(), failure);
}

#[test]
fn bindings_from_another_thread_are_refused_and_do_not_poison() {
    let ctx = context();
    let handle = ctx.client().empty(64);
    let mut dst = ctx.client().empty(64);
    let read = view::<f32>(&ctx, &handle, 16, 16).unwrap();
    let mut write = view_mut::<f32>(&ctx, &mut dst, 16, 16).unwrap();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            assert_eq!(read.binding().unwrap_err(), Error::WrongThread);
            assert_eq!(write.binding_mut().unwrap_err(), Error::WrongThread);
        });
    });
    assert!(read.binding().is_ok());
    assert!(write.binding_mut().is_ok());
    assert_eq!(ctx.sync(), Ok(()));
}

#[test]
fn bindings_on_another_stream_are_refused_and_do_not_poison() {
    let (client, control) = stub_client_with_control();
    let ctx = Context::from_cubecl(client);
    let handle = ctx.client().empty(64);
    let mut dst = ctx.client().empty(64);
    let read = view::<f32>(&ctx, &handle, 16, 16).unwrap();
    let mut write = view_mut::<f32>(&ctx, &mut dst, 16, 16).unwrap();
    StreamId::allocate().executes(|| {
        assert_eq!(read.binding().unwrap_err(), Error::WrongStream);
        assert_eq!(write.binding_mut().unwrap_err(), Error::WrongStream);
    });
    assert_eq!(control.calls(ctx.client()), []);
    assert!(read.binding().is_ok());
    assert!(write.binding_mut().is_ok());
    assert_eq!(ctx.sync(), Ok(()));
}

fn check_kernel_handles<T: Scalar>() {
    let size = T::BYTE_SIZE;
    let ctx = context();
    for capacity in [101, 112] {
        let handle = ctx.client().empty(capacity * size);
        let mut output = ctx.client().empty(capacity * size);
        let root = view::<T>(&ctx, &handle, 101, capacity).unwrap();
        let mut root_mut = view_mut::<T>(&ctx, &mut output, 101, capacity).unwrap();
        // A whole view, one inside, and empty ones at the start, inside and at the end.
        for (range, elements) in [
            (0..101, 101),
            (3..20, 20),
            (0..0, 1),
            (5..5, 5),
            (101..101, 101),
        ] {
            let part = root.slice(range.clone()).unwrap();
            let mut part_mut = root_mut.slice_mut(range).unwrap();
            let (read, write) = (part.binding().unwrap(), part_mut.binding_mut().unwrap());
            for (kernel, root, binding_len) in [
                (read.kernel_handle(), read.handle(), read.binding_len()),
                (write.kernel_handle(), write.handle(), write.binding_len()),
            ] {
                assert_eq!(binding_len, elements);
                assert_eq!(kernel.size_in_used(), (elements * size) as u64);
                assert_eq!(memory_id(&kernel), memory_id(root));
                assert_eq!(kernel.offset_start, Some(0));
                // The root handle itself keeps its length.
                assert_eq!(root.size_in_used(), (capacity * size) as u64);
            }
        }
    }
}

#[test]
fn kernel_handles_end_where_the_binding_ends() {
    check_kernel_handles::<f32>();
    check_kernel_handles::<f64>();
    check_kernel_handles::<u32>();
}
