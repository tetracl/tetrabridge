use tetrabridge::BufferViewMut;

fn needs_copy<T: Copy>(_: T) {}
fn needs_clone<T: Clone>(_: T) {}

#[allow(dead_code)]
fn copy(view: BufferViewMut<'_, f32>) {
    needs_copy(view);
}

#[allow(dead_code)]
fn clone(view: BufferViewMut<'_, f32>) {
    needs_clone(view);
}

fn main() {}
