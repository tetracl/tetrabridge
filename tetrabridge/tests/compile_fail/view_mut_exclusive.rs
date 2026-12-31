//! While a view derived from a writable view is in use, the writable view is not.
use cubecl::server::Handle;
use tetrabridge::{AllocationId, BufferView, BufferViewMut, Context};

#[allow(dead_code)]
fn reborrow(mut view: BufferViewMut<'_, f32>) {
    let again = view.reborrow();
    let _ = view.binding_mut();
    let _ = again.len();
}

#[allow(dead_code)]
fn downgrade(mut view: BufferViewMut<'_, f32>) {
    let read = view.as_read();
    let _ = view.binding_mut();
    let _ = read.len();
}

#[allow(dead_code)]
fn two_slices(mut view: BufferViewMut<'_, f32>) {
    let low = view.slice_mut(0..8).unwrap();
    let high = view.slice_mut(8..16).unwrap();
    let _ = (low.len(), high.len());
}

#[allow(dead_code)]
fn two_bindings(mut view: BufferViewMut<'_, f32>) {
    let first = view.binding_mut().unwrap();
    let second = view.binding_mut().unwrap();
    let _ = (first.offset(), second.offset());
}

#[allow(dead_code)]
fn two_views_of_one_handle(ctx: &Context, mut handle: Handle, id: AllocationId) {
    // SAFETY: compile-fail test; never executed.
    let writable =
        unsafe { BufferViewMut::<f32>::from_handle(ctx, &mut handle, id, 16, 16) }.unwrap();
    // SAFETY: compile-fail test; never executed.
    let read = unsafe { BufferView::<f32>::from_handle(ctx, &handle, id, 16, 16) }.unwrap();
    let _ = (writable.len(), read.len());
}

fn main() {}
