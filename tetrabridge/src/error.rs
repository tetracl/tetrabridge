use core::fmt;

/// Errors returned before launching work or mutating a destination.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Two resources do not share a compatible [`Context`](crate::Context).
    WrongContext,
    /// A binding, a pair check or a synchronisation was requested on a thread other than the one
    /// that made the [`Context`](crate::Context). Nothing was launched or waited for, and the
    /// context stays usable on its own thread.
    WrongThread,
    /// A binding, a pair check or a synchronisation was requested while another CubeCL stream was
    /// current than when the [`Context`](crate::Context) was made, for example inside a scoped
    /// override. Nothing was launched or waited for, and the context stays usable on its own
    /// stream.
    WrongStream,
    /// A requested range exceeds logical length or backing capacity.
    ///
    /// Indices are elements counted from the start of the allocation, not of a subview.
    OutOfBounds {
        /// First element of the requested range.
        offset: usize,
        /// Number of elements requested.
        len: usize,
        /// First element past the available range.
        limit: usize,
    },
    /// Element or byte arithmetic overflowed, an index does not fit its narrower type, or a range
    /// ends before it starts.
    Overflow,
    /// Overlapping accesses to the same allocation with at least one writer.
    ConflictingAccess,
    /// The supplied CubeCL handle or binding cannot be represented safely.
    UnsupportedBinding(String),
    /// The length of a view does not fit the operation.
    ///
    /// An adapter reports the first view that does not fit, the input before the output. If the
    /// operation has no length of its own, the input sets it. [`validate_pair`](crate::validate_pair)
    /// does not compare the lengths, because a kernel may have an input and an output of different
    /// lengths.
    WrongLength {
        /// Number of elements that the operation needs.
        expected: usize,
        /// Number of elements in the view.
        actual: usize,
    },
    /// The underlying CubeCL runtime failed or is in a failed-completion state.
    RuntimeFailure(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WrongContext => f.write_str("resources do not share a compatible context"),
            Self::WrongThread => f.write_str(
                "a context makes bindings, checks pairs and synchronises only on the thread that \
                 made it",
            ),
            Self::WrongStream => f.write_str(
                "the current CubeCL stream is not the one on which the context was made",
            ),
            Self::OutOfBounds { offset, len, limit } => write!(
                f,
                "range of {len} elements at offset {offset} exceeds the limit at element {limit}"
            ),
            Self::Overflow => {
                f.write_str("element or byte arithmetic leaves the range of its integer type")
            }
            Self::ConflictingAccess => {
                f.write_str("overlapping accesses to one allocation with at least one writer")
            }
            Self::UnsupportedBinding(reason) => write!(f, "unsupported binding: {reason}"),
            Self::WrongLength { expected, actual } => write!(
                f,
                "view of {actual} elements for an operation that needs {expected}"
            ),
            Self::RuntimeFailure(reason) => write!(f, "CubeCL runtime failure: {reason}"),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_of_each() -> [Error; 9] {
        [
            Error::WrongContext,
            Error::WrongThread,
            Error::WrongStream,
            Error::OutOfBounds {
                offset: 3,
                len: 99,
                limit: 101,
            },
            Error::Overflow,
            Error::ConflictingAccess,
            Error::UnsupportedBinding("host buffer".into()),
            Error::WrongLength {
                expected: 17,
                actual: 20,
            },
            Error::RuntimeFailure("device lost".into()),
        ]
    }

    #[test]
    fn variants_and_messages_are_distinct() {
        let errors = one_of_each();
        for (i, a) in errors.iter().enumerate() {
            assert!(!a.to_string().is_empty());
            for b in &errors[i + 1..] {
                assert_ne!(a, b);
                assert_ne!(a.to_string(), b.to_string());
            }
        }
    }

    #[test]
    fn messages_carry_the_details() {
        let [_, _, _, bounds, _, _, binding, length, runtime] = one_of_each();
        assert_eq!(
            bounds.to_string(),
            "range of 99 elements at offset 3 exceeds the limit at element 101"
        );
        assert!(binding.to_string().ends_with(": host buffer"));
        assert_eq!(
            length.to_string(),
            "view of 20 elements for an operation that needs 17"
        );
        assert!(runtime.to_string().ends_with(": device lost"));
    }

    #[test]
    fn out_of_bounds_message_does_not_overflow() {
        let err = Error::OutOfBounds {
            offset: usize::MAX,
            len: usize::MAX,
            limit: 0,
        };
        assert!(err.to_string().contains(&usize::MAX.to_string()));
    }

    #[test]
    fn is_a_thread_safe_std_error() {
        fn check<E: std::error::Error + Send + Sync + 'static>() {}
        check::<Error>();
    }
}
