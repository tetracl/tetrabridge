//! Tetraleaf as the consumer: its column gather on borrowed ranges, with columns of one value.

use tetrabridge::{BufferView, BufferViewMut, Context, Error, Scalar};
use tetraleaf_kernels::movement::gather_columns_borrowed;
pub use tetraleaf_kernels::{Counters, DeviceElement};
use tetraleaf_kernels::{Device, IndexBuffer, KernelError, MAX_ELEMENTS};

/// A Tetraleaf device on a context of the producer, and the indices of a reversal.
///
/// Use it on the thread of the context. Only [`reverse`](Self::reverse) checks that.
pub struct Adapter {
    device: Device,
    indices: IndexBuffer,
}

impl Adapter {
    /// Attach Tetraleaf to `ctx`, ready to reverse 0 elements.
    ///
    /// # Errors
    /// [`Error::RuntimeFailure`] if Tetraleaf does not accept the context.
    pub fn attach(ctx: &Context) -> Result<Self, Error> {
        let mut device = Device::from_context(ctx).map_err(error)?;
        let indices = device.upload_indices(&[]).map_err(error)?;
        Ok(Self { device, indices })
    }

    /// Upload the indices that reverse `n` elements, before anything is measured.
    ///
    /// # Errors
    /// - [`Error::Overflow`] if `n` exceeds Tetraleaf's [`MAX_ELEMENTS`].
    /// - [`Error::RuntimeFailure`] if the upload fails.
    pub fn prepare_reverse(&mut self, n: usize) -> Result<(), Error> {
        if n > MAX_ELEMENTS {
            return Err(Error::Overflow);
        }
        let indices: Vec<u32> = (0..n as u32).rev().collect();
        self.indices = self.device.upload_indices(&indices).map_err(error)?;
        Ok(())
    }

    /// Write `src` backwards into `dst`, without waiting.
    ///
    /// # Errors
    /// Nothing is launched then.
    /// - The error of Tetrabridge if it refuses the views, such as [`Error::WrongContext`] for a
    ///   view of another context.
    /// - [`Error::UnsupportedBinding`] if a view does not have the length that was prepared, or if
    ///   the device does not support `T`.
    /// - [`Error::Overflow`] for a range that ends beyond Tetraleaf's [`MAX_ELEMENTS`].
    pub fn reverse<T: Scalar + DeviceElement>(
        &mut self,
        src: BufferView<'_, T>,
        dst: BufferViewMut<'_, T>,
    ) -> Result<(), Error> {
        let prepared = self.indices.len();
        if src.len() != prepared || dst.len() != prepared {
            return Err(Error::UnsupportedBinding(format!(
                "views of {} and {} elements for a reversal of {prepared}",
                src.len(),
                dst.len()
            )));
        }
        gather_columns_borrowed(&mut self.device, 1, src, self.indices.as_slice(), dst)
            .map_err(error)
    }

    /// What Tetraleaf has counted on its device since [`attach`](Self::attach).
    #[must_use]
    pub fn counters(&self) -> Counters {
        self.device.counters()
    }
}

/// Tetraleaf's error as one of Tetrabridge. Its `WrongDevice` is a view of another context here,
/// because the device and the indices of an [`Adapter`] always belong together.
fn error(error: KernelError) -> Error {
    match error {
        KernelError::WrongDevice => Error::WrongContext,
        KernelError::Borrowed(error) => error,
        KernelError::TooLarge { .. } => Error::Overflow,
        KernelError::UnsupportedPrecision { .. } => Error::UnsupportedBinding(error.to_string()),
        other => Error::RuntimeFailure(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use tetraleaf_kernels::{BackendKind, Precision};

    use super::*;

    #[test]
    fn each_refusal_keeps_its_kind() {
        let too_large = KernelError::TooLarge {
            what: "a range",
            len: MAX_ELEMENTS + 1,
        };
        let precision = KernelError::UnsupportedPrecision {
            backend: BackendKind::Metal,
            precision: Precision::F64,
        };
        let device = KernelError::Device { reason: "x".into() };
        assert_eq!(error(KernelError::WrongDevice), Error::WrongContext);
        assert_eq!(
            error(KernelError::Borrowed(Error::ConflictingAccess)),
            Error::ConflictingAccess
        );
        assert_eq!(error(too_large), Error::Overflow);
        assert!(matches!(error(precision), Error::UnsupportedBinding(_)));
        assert!(matches!(error(device), Error::RuntimeFailure(_)));
    }
}
