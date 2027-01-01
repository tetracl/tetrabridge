//! Tetraleaf as the consumer: its column gather on borrowed ranges, with columns of one value.

use tetrabridge::{BufferView, BufferViewMut, Context, Error, Scalar};
use tetraleaf_kernels::movement::gather_columns_borrowed;
pub use tetraleaf_kernels::{Counters, DeviceElement};
use tetraleaf_kernels::{Device, IndexBuffer, KernelError};

/// A Tetraleaf device on a context of the producer, and the indices of a reversal.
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
    /// - [`Error::Overflow`] if `n` does not fit an index.
    /// - [`Error::RuntimeFailure`] if the upload fails.
    pub fn prepare_reverse(&mut self, n: usize) -> Result<(), Error> {
        let n = u32::try_from(n).map_err(|_| Error::Overflow)?;
        let indices: Vec<u32> = (0..n).rev().collect();
        self.indices = self.device.upload_indices(&indices).map_err(error)?;
        Ok(())
    }

    /// Write `src` backwards into `dst`, without waiting.
    ///
    /// # Errors
    /// Nothing is launched then.
    /// - The error of Tetrabridge if it refuses the views, such as [`Error::WrongContext`] for a
    ///   view of another context.
    /// - [`Error::RuntimeFailure`] for any other refusal of Tetraleaf.
    ///
    /// # Panics
    /// In Tetraleaf, before a launch, if the views do not have the length that was prepared.
    pub fn reverse<T: Scalar + DeviceElement>(
        &mut self,
        src: BufferView<'_, T>,
        dst: BufferViewMut<'_, T>,
    ) -> Result<(), Error> {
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
        other => Error::RuntimeFailure(other.to_string()),
    }
}
