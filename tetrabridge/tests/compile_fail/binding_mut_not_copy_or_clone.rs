//! A copy of a binding for writing would be a second output of the same view.

use tetrabridge::BufferBindingMut;

fn needs_copy<T: Copy>() {}
fn needs_clone<T: Clone>() {}

fn main() {
    needs_copy::<BufferBindingMut<'static, f32>>();
    needs_clone::<BufferBindingMut<'static, f32>>();
}
