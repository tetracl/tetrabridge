use cubecl::server::Handle;
use tetrabridge::{AllocationId, BufferViewMut, Context};

#[allow(dead_code)]
fn escaping_view(ctx: &Context, mut handle: Handle) -> BufferViewMut<'_, f32> {
    // SAFETY: compile-fail test; never executed.
    unsafe { BufferViewMut::from_handle(ctx, &mut handle, AllocationId::new(), 16, 16) }.unwrap()
}

fn main() {}
