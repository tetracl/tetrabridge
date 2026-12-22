use cubecl::server::Handle;
use tetrabridge::{AllocationId, BufferView, Context};

#[allow(dead_code)]
fn escaping_view(ctx: &Context, handle: Handle) -> BufferView<'_, f32> {
    // SAFETY: compile-fail test; never executed.
    unsafe { BufferView::from_handle(ctx, &handle, AllocationId::new(), 16, 16) }.unwrap()
}

fn main() {}
