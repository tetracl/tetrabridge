//! A binding for reading is no output, and a binding for writing is no input.

use tetrabridge::{BufferBinding, BufferBindingMut};

fn read(_: BufferBinding<'_, f32>) {}
fn write(_: BufferBindingMut<'_, f32>) {}

fn read_as_output(input: BufferBinding<'_, f32>) {
    write(input);
}

fn write_as_input(output: BufferBindingMut<'_, f32>) {
    read(output);
}

fn read_into_output(input: BufferBinding<'_, f32>) {
    write(input.into());
}

fn write_into_input(output: BufferBindingMut<'_, f32>) {
    read(output.into());
}

fn main() {}
