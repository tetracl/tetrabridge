use crate::Error;

mod sealed {
    pub trait Sealed {}
}

/// Sealed trait for scalar element types supported by `tetrabridge` views.
///
/// Implemented for `f32`, `f64` and `u32` only, with no implicit conversion between them.
///
/// Other crates cannot implement it:
///
/// ```compile_fail,E0277
/// #[derive(Clone, Copy)]
/// struct Foreign(u32);
///
/// impl tetrabridge::Scalar for Foreign {
///     const BYTE_SIZE: usize = 4;
/// }
/// ```
pub trait Scalar: sealed::Sealed + Copy + Send + Sync + 'static {
    /// Exact size of one scalar element in bytes.
    const BYTE_SIZE: usize;
}

macro_rules! impl_scalar {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}
            impl Scalar for $ty {
                const BYTE_SIZE: usize = core::mem::size_of::<$ty>();
            }
        )+
    };
}

impl_scalar!(f32, f64, u32);

/// Size in bytes of `elements` scalars of type `T`, or [`Error::Overflow`].
#[cfg_attr(not(test), expect(dead_code, reason = "used by the views from M1.T3"))]
pub(crate) fn byte_len<T: Scalar>(elements: usize) -> Result<usize, Error> {
    elements.checked_mul(T::BYTE_SIZE).ok_or(Error::Overflow)
}

/// Narrow an element offset or length to the kernel index type `I`, or [`Error::Overflow`].
#[cfg_attr(not(test), expect(dead_code, reason = "used by the views from M1.T3"))]
pub(crate) fn narrow_index<I: TryFrom<usize>>(index: usize) -> Result<I, Error> {
    I::try_from(index).map_err(|_| Error::Overflow)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_byte_len<T: Scalar>(size: usize) {
        assert_eq!(T::BYTE_SIZE, size);
        assert_eq!(byte_len::<T>(0), Ok(0));
        assert_eq!(byte_len::<T>(1), Ok(size));
        assert_eq!(byte_len::<T>(101), Ok(101 * size));

        let largest = usize::MAX / size;
        assert_eq!(byte_len::<T>(largest), Ok(largest * size));
        assert_eq!(byte_len::<T>(largest + 1), Err(Error::Overflow));
        assert_eq!(byte_len::<T>(usize::MAX), Err(Error::Overflow));
    }

    #[test]
    fn byte_len_is_exact_and_checked() {
        check_byte_len::<f32>(4);
        check_byte_len::<f64>(8);
        check_byte_len::<u32>(4);
    }

    #[test]
    fn narrow_index_is_exact_and_checked() {
        assert_eq!(narrow_index::<u32>(0), Ok(0));
        assert_eq!(narrow_index::<u32>(101), Ok(101));
        assert_eq!(narrow_index::<u32>(u32::MAX as usize), Ok(u32::MAX));
        assert_eq!(
            narrow_index::<i32>(i32::MAX as usize + 1),
            Err(Error::Overflow)
        );
        assert_eq!(narrow_index::<u32>(usize::MAX), Err(Error::Overflow));
        assert_eq!(narrow_index::<usize>(usize::MAX), Ok(usize::MAX));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn narrow_index_rejects_the_first_value_past_u32() {
        assert_eq!(
            narrow_index::<u32>(u32::MAX as usize + 1),
            Err(Error::Overflow)
        );
    }
}
