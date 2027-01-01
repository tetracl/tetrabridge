use core::any::Any;
use core::fmt;
use core::panic::AssertUnwindSafe;
use core::sync::atomic::{AtomicU64, Ordering};
use std::panic::catch_unwind;
use std::sync::{Arc, OnceLock};
use std::thread::{self, ThreadId};

use cubecl::client::Client;
use cubecl::future::reader::read_sync;

use crate::Error;

/// Process-unique identifier for a root GPU allocation.
///
/// The owner creates one ID per root allocation and hands the same ID to every alias. The ID
/// comes from a process-wide counter, never from an address or a device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AllocationId(u64);

impl AllocationId {
    /// Allocate a new process-unique allocation identifier.
    #[allow(clippy::new_without_default)]
    #[must_use]
    pub fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        // Only uniqueness matters, so no ordering with other memory is needed.
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// Explicitly shared CubeCL execution context within a single process.
///
/// Clones share one identity. Two contexts made by separate calls of
/// [`from_cubecl`](Self::from_cubecl) are never compatible, not even on the same device.
///
/// A context belongs to the thread that made it: that thread submits all work, on one CubeCL
/// stream. By default CubeCL gives each thread its own stream, and [`sync`](Self::sync) covers
/// the stream it is called on only. `sync`, [`validate_pair`](crate::validate_pair) and the
/// methods that make a binding of a view therefore refuse other threads, and a binding cannot be
/// moved to one. The launch itself is not checked: a handle taken from a binding can be moved, and
/// [`client`](Self::client) submits from any thread. `sync` then reports success without covering
/// that work.
///
/// The stream is not checked either. All of these calls succeed, and `sync` covers the wrong
/// stream, if the stream changes on the same thread:
/// through a scoped override such as CubeCL's `Stream::enter`, through `Client::set_stream`, or
/// between tasks under the `per-task` stream policy. Do not use these with a context.
#[derive(Clone)]
pub struct Context {
    client: Client,
    shared: Arc<Shared>,
}

/// What all clones of a context have in common.
struct Shared {
    /// Process-unique identity.
    token: u64,
    submitter: ThreadId,
    /// Why a completion failed. Set once and never cleared.
    failure: OnceLock<String>,
}

impl fmt::Debug for Context {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("token", &self.shared.token)
            .field("failure", &self.shared.failure.get())
            .finish_non_exhaustive()
    }
}

impl Context {
    /// Wrap a CubeCL client in a new context with a fresh identity token.
    ///
    /// Call this on the thread that will submit the work.
    #[must_use]
    pub fn from_cubecl(client: Client) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self {
            client,
            shared: Arc::new(Shared {
                token: NEXT.fetch_add(1, Ordering::Relaxed),
                submitter: thread::current().id(),
                failure: OnceLock::new(),
            }),
        }
    }

    /// Borrow the underlying CubeCL client.
    #[must_use]
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Return whether `self` and `other` share the same context identity token.
    #[must_use]
    pub fn compatible_with(&self, other: &Self) -> bool {
        self.shared.token == other.shared.token
    }

    /// Wait for submitted work on this context's ordered stream to complete.
    ///
    /// Downloads no data. Success means that the work is finished and the device reported no
    /// fault. CubeCL does not report a kernel that failed to launch here, but on the buffers
    /// the kernel never wrote. After a successful `sync`, their owner asks for them with
    /// `Client::sync_buffers`, before anything else writes the same range: a later write hides the
    /// failure.
    ///
    /// # Errors
    ///
    /// - [`Error::RuntimeFailure`] if the completion failed. Any error or panic of CubeCL's `sync`
    ///   counts. The borrowed ranges may still be in use, so the context and all its clones stay
    ///   failed: every later call returns the first failure without waiting. To go on, the owner
    ///   establishes that the device is safe to use and makes a new context. The new one fails
    ///   again if the fault persists: CubeCL's Metal runtime keeps it for the stream, and after a
    ///   fault in a kernel CUDA refuses the device until the process ends.
    /// - [`Error::WrongThread`] if the call came from a thread other than the one that made the
    ///   context. Nothing was waited for, and the context stays usable.
    pub fn sync(&self) -> Result<(), Error> {
        self.ensure_usable_here()?;
        // CubeCL raises a panic of its device thread again here. The completion failed then too.
        let failure = match catch_unwind(AssertUnwindSafe(|| read_sync(self.client.sync()))) {
            Ok(Ok(())) => return self.ensure_not_failed(),
            Ok(Err(err)) => err.to_string(),
            Err(payload) => panic_message(payload.as_ref()),
        };
        // If a failure is already recorded, the first one stays.
        let _ = self.shared.failure.set(failure);
        self.ensure_not_failed()
    }

    /// Check that no completion has failed and that this thread may submit work.
    pub(crate) fn ensure_usable_here(&self) -> Result<(), Error> {
        self.ensure_not_failed()?;
        if thread::current().id() != self.shared.submitter {
            return Err(Error::WrongThread);
        }
        Ok(())
    }

    /// Return the recorded failure if a completion on this context has failed.
    pub(crate) fn ensure_not_failed(&self) -> Result<(), Error> {
        match self.shared.failure.get() {
            Some(reason) => Err(Error::RuntimeFailure(reason.clone())),
            None => Ok(()),
        }
    }
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    let message = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("no message");
    format!("the CubeCL server panicked: {message}")
}
