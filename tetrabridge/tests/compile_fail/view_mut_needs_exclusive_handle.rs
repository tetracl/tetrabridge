//! A shared borrow of the handle is not enough for a writable view.
use cubecl::server::Handle;
use tetrabridge::{AllocationId, BufferViewMut, Context};

#[allow(dead_code)]
fn shared_borrow(ctx: &Context, handle: &Handle, id: AllocationId) {
    // SAFETY: compile-fail test; never executed.
    let _ = unsafe { BufferViewMut::<f32>::from_handle(ctx, handle, id, 16, 16) };
}

fn main() {}
