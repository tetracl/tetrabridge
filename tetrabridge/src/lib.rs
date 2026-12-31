//! Zero-copy exchange of borrowed CubeCL GPU buffer ranges within a single process.

mod context;
mod element;
mod error;
mod view;

pub use context::{AllocationId, Context};
pub use element::Scalar;
pub use error::Error;
pub use view::{BufferBinding, BufferBindingMut, BufferView, BufferViewMut, validate_pair};
