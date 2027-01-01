//! Tetraleaf as the consumer.
//!
//! A stub: M2.T1 connects `tetraleaf-kernels`, once its adapter exists (tetracl/tetraleaf#497).

use tetrabridge::{BufferView, BufferViewMut, Context, Error};

use crate::producer::Element;

/// A Tetraleaf device on a context of the producer.
pub struct Adapter {
    _stub: (),
}

/// What Tetraleaf counts on its device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counters {
    pub launches: u64,
    pub uploads: u64,
    pub downloads: u64,
}

impl Adapter {
    /// Attach Tetraleaf to `ctx`.
    ///
    /// # Errors
    /// Always, until M2.T1.
    pub fn attach(_ctx: &Context) -> Result<Self, Error> {
        Err(pending())
    }

    /// Upload the indices that reverse `n` elements, before anything is measured.
    ///
    /// # Errors
    /// Always, until M2.T1.
    pub fn prepare_reverse(&mut self, _n: usize) -> Result<(), Error> {
        Err(pending())
    }

    /// Write `src` backwards into `dst`, without waiting.
    ///
    /// # Errors
    /// Always, until M2.T1. Then [`Error::WrongContext`] for a view of another context, whatever
    /// Tetraleaf calls that.
    pub fn reverse<T: Element>(
        &mut self,
        _src: BufferView<'_, T>,
        _dst: BufferViewMut<'_, T>,
    ) -> Result<(), Error> {
        Err(pending())
    }

    #[must_use]
    pub fn counters(&self) -> Counters {
        Counters {
            launches: 0,
            uploads: 0,
            downloads: 0,
        }
    }
}

fn pending() -> Error {
    Error::UnsupportedBinding("Tetraleaf is not connected before M2.T1".into())
}
