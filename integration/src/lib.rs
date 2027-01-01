//! The exchange of design section 6, in a workspace of its own: a producer owns two allocations, a
//! consumer reverses one into the other, and the producer uses the result on the device.
//!
//! - [`producer`]: allocations with guards, and the kernels that fill, double and read them.
//! - [`allocations`]: what CubeCL allocates while a task runs.
//! - [`counting`]: the transfers and launches of all participants.
//! - [`tetraleaf`]: the consumer.
//! - [`device`]: the GPU that the tests use.
//! - [`record`]: what a run was made with.

pub mod allocations;
pub mod counting;
pub mod device;
pub mod producer;
pub mod record;
pub mod tetraleaf;

use tetrabridge::{BufferView, BufferViewMut, Context, Error};

use producer::{Buffer, Element, lend};

/// The lengths of the exchange in design section 6.
pub const LENGTHS: [usize; 6] = [0, 1, 15, 16, 17, 101];

/// Evaluate an expression for each test type of the device, design section 3, under the name `$t`.
#[macro_export]
macro_rules! for_each_type {
    ($t:ident => $check:expr) => {{
        type $t = f32;
        $check;
    }
    {
        type $t = u32;
        $check;
    }
    #[cfg(feature = "cuda")]
    {
        type $t = f64;
        $check;
    }};
}

/// The exchange for every test type of design section 3, with Tetraleaf as the consumer.
///
/// # Errors
/// The first error of the producer or the consumer. A wrong value is [`Error::RuntimeFailure`].
pub fn round_trip(ctx: &Context, n: usize) -> Result<(), Error> {
    let mut adapter = tetraleaf::Adapter::attach(ctx)?;
    adapter.prepare_reverse(n)?;
    // SAFETY: `Adapter::reverse` passes the handles to one launch on this thread and keeps none,
    // and Tetraleaf's gather stays inside the views.
    for_each_type!(T => unsafe {
        round_trip_with::<T>(ctx, n, |src, dst| adapter.reverse(src, dst))
    }?);
    Ok(())
}

/// Produce `i + 1`, let `reverse` write it backwards into a second allocation, double that on the
/// device, and compare each bit with `2 * (n - i)`. Exact and padded storage, `n` elements each.
///
/// # Safety
/// `reverse` must be a consumer that [`lend`] allows.
///
/// # Errors
/// As for [`round_trip`].
pub unsafe fn round_trip_with<T: Element>(
    ctx: &Context,
    n: usize,
    mut reverse: impl FnMut(BufferView<'_, T>, BufferViewMut<'_, T>) -> Result<(), Error>,
) -> Result<(), Error> {
    for capacity in [n.max(1), n.max(1).next_multiple_of(16)] {
        let mut src = Buffer::<T>::guarded(ctx, n, capacity)?;
        let mut dst = Buffer::<T>::guarded(ctx, n, capacity)?;
        src.write_sequence(0..n)?;
        // SAFETY: the caller vouches for `reverse`.
        unsafe { lend(&src, &mut dst, &mut reverse) }?;
        dst.double(0..n)?;

        let mut expected = vec![T::from_int(producer::GUARD); capacity];
        for (i, value) in expected[..n].iter_mut().enumerate() {
            *value = T::from_int(2 * (n - i) as i64);
        }
        if dst.read_bits()? != T::as_bytes(&expected) {
            return Err(Error::RuntimeFailure(format!(
                "wrong values after the round trip of {n} elements with capacity {capacity}"
            )));
        }
    }
    Ok(())
}
