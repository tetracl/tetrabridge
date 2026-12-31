//! Neither binding type can be moved to another thread or shared with one.

use tetrabridge::{BufferBinding, BufferBindingMut};

fn send<T: Send>() {}
fn sync<T: Sync>() {}

fn main() {
    send::<BufferBinding<'static, f32>>();
    sync::<BufferBinding<'static, f32>>();
    send::<BufferBindingMut<'static, f32>>();
    sync::<BufferBindingMut<'static, f32>>();
}
