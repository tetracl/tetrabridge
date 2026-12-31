//! A view derived from a borrowed writable view does not get the lifetime of the owner.
use tetrabridge::{BufferView, BufferViewMut};

#[allow(dead_code)]
fn reborrow<'a>(view: &mut BufferViewMut<'a, f32>) -> BufferViewMut<'a, f32> {
    view.reborrow()
}

#[allow(dead_code)]
fn downgrade<'a>(view: &BufferViewMut<'a, f32>) -> BufferView<'a, f32> {
    view.as_read()
}

#[allow(dead_code)]
fn slice<'a>(view: &mut BufferViewMut<'a, f32>) -> BufferViewMut<'a, f32> {
    view.slice_mut(0..8).unwrap()
}

fn main() {}
