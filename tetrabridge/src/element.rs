mod sealed {
    pub trait Sealed {}
}

/// Sealed trait for scalar element types supported by `tetrabridge` views.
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
