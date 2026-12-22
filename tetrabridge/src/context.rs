use core::fmt;

use cubecl::client::Client;

use crate::Error;

/// Process-unique identifier for a root GPU allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AllocationId(u64);

impl AllocationId {
    /// Allocate a new process-unique allocation identifier.
    #[allow(clippy::new_without_default)]
    #[must_use]
    pub fn new() -> Self {
        todo!("implemented in M1.T2")
    }
}

/// Explicitly shared CubeCL execution context within a single process.
#[derive(Clone)]
pub struct Context {
    _client: Client,
}

impl fmt::Debug for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context").finish_non_exhaustive()
    }
}

impl Context {
    /// Wrap a CubeCL client in a new context with a fresh identity token.
    #[must_use]
    pub fn from_cubecl(_client: Client) -> Self {
        todo!("implemented in M1.T2")
    }

    /// Borrow the underlying CubeCL client.
    #[must_use]
    pub fn client(&self) -> &Client {
        todo!("implemented in M1.T2")
    }

    /// Return whether `self` and `other` share the same context identity token.
    #[must_use]
    pub fn compatible_with(&self, _other: &Self) -> bool {
        todo!("implemented in M1.T2")
    }

    /// Wait for submitted work on this context's ordered stream to complete.
    pub fn sync(&self) -> Result<(), Error> {
        todo!("implemented in M1.T2")
    }
}
