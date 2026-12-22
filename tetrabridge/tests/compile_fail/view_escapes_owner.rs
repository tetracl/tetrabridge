use cubecl::server::Handle;
use tetrabridge::{AllocationId, BufferView, Context};

fn escaping_view(ctx: &Context, make_handle: impl FnOnce() -> Handle) -> BufferView<'_, f32> {
    let handle = make_handle();
    // SAFETY: compile-fail test; never executed.
    unsafe { BufferView::from_handle(ctx, &handle, AllocationId::new(), 16, 16) }.unwrap()
}

fn main() {
    let _ = escaping_view;
}
