//! The owner cannot drop or move the handle while a view, a slice of it or a binding is in use.
use cubecl::server::Handle;
use tetrabridge::{AllocationId, BufferView, Context};

#[allow(dead_code)]
fn view(ctx: &Context, handle: Handle) {
    // SAFETY: compile-fail test; never executed.
    let view =
        unsafe { BufferView::<f32>::from_handle(ctx, &handle, AllocationId::new(), 16, 16) }
            .unwrap();
    let part = view.slice(0..8).unwrap();
    drop(view);
    drop(handle);
    let _ = part.len();
}

#[allow(dead_code)]
fn binding(ctx: &Context, handle: Handle) {
    // SAFETY: compile-fail test; never executed.
    let view =
        unsafe { BufferView::<f32>::from_handle(ctx, &handle, AllocationId::new(), 16, 16) }
            .unwrap();
    let binding = view.binding().unwrap();
    drop(handle);
    let _ = binding.offset();
}

fn main() {}
