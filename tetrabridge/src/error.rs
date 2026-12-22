use core::fmt;

/// Errors returned before launching work or mutating a destination.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Two resources do not share a compatible [`Context`](crate::Context).
    WrongContext,
    /// A requested range exceeds logical length or backing capacity.
    OutOfBounds {
        offset: usize,
        len: usize,
        limit: usize,
    },
    /// Element or byte arithmetic overflowed.
    Overflow,
    /// Overlapping accesses to the same allocation with at least one writer.
    ConflictingAccess,
    /// The supplied CubeCL handle or binding cannot be represented safely.
    UnsupportedBinding(String),
    /// The underlying CubeCL runtime failed or is in a failed-completion state.
    RuntimeFailure(String),
}

impl fmt::Display for Error {
    fn fmt(&self, _f: &mut fmt::Formatter<'_>) -> fmt::Result {
        todo!("implemented in M1.T1")
    }
}

impl std::error::Error for Error {}
