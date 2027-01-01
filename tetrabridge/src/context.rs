use core::any::Any;
use core::fmt;
use core::panic::AssertUnwindSafe;
use core::sync::atomic::{AtomicU64, Ordering};
use std::panic::catch_unwind;
use std::sync::{Arc, OnceLock};
use std::thread::{self, ThreadId};

use cubecl::client::Client;
use cubecl::future::reader::read_sync;
use cubecl_environment::stream::StreamId;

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
/// A context belongs to the thread that made it, and to the CubeCL stream that was current there.
/// By default CubeCL gives each thread its own stream, and [`sync`](Self::sync) covers one stream
/// only. `sync`, [`validate_pair`](crate::validate_pair) and the methods that make a binding of a
/// view therefore refuse other threads with [`Error::WrongThread`], and a binding cannot be moved
/// to one. They refuse another current stream with [`Error::WrongStream`]. The stream changes on
/// the same thread inside a scoped override such as CubeCL's `Stream::enter`, and between tasks
/// under the `per-task` stream policy.
///
/// # What is not checked
///
/// The launch itself. A handle taken from a binding can be moved, and [`client`](Self::client)
/// submits from any thread and inside an override. Unless the client was given to the context with
/// a fixed stream, that work is on another stream, and a later `sync` reports success without
/// covering it.
///
/// # Work from other threads
///
/// An adapter that submits from other threads does so through its own clone of the client, which it
/// fixes with `Client::set_stream` to the stream that `sync` covers:
///
/// - It takes the stream from a handle that [`client`](Self::client) made (`Handle::stream`), on the
///   thread of the context, right after a successful `sync`. It does not take the current stream,
///   which is another one if the client was given to the context with a fixed stream.
/// - It keeps the rules for access of [`BufferView::from_handle`](crate::BufferView::from_handle)
///   and [`BufferViewMut::from_handle`](crate::BufferViewMut::from_handle) for the work of all
///   threads together.
/// - `sync` covers a launch through this clone if the launch call returned before `sync` was called.
/// - `Client::memory_persistent_allocation` and `Client::memory_dedicated_allocation` ignore the
///   fixed stream and use the current one, so they have no effect on what the clone allocates from
///   another thread.
///
/// Do not use `Client::set_stream` on a clone in any other way. Nothing finds a clone that is not
/// fixed, or is fixed to another stream: `sync` succeeds and misses its work, and a read after it
/// can return the old data of a buffer that this work still writes.
#[derive(Clone)]
pub struct Context {
    client: Client,
    shared: Arc<Shared>,
}

/// What all clones of a context have in common.
struct Shared {
    /// Process-unique identity.
    token: u64,
    /// The thread and the stream that were current when the context was made.
    thread: ThreadId,
    stream: StreamId,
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
    /// Call this on the thread that will make the bindings and wait for the work, and outside any
    /// scoped stream override: the context belongs to the thread and the stream that are current
    /// now.
    #[must_use]
    pub fn from_cubecl(client: Client) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self {
            client,
            shared: Arc::new(Shared {
                token: NEXT.fetch_add(1, Ordering::Relaxed),
                thread: thread::current().id(),
                stream: StreamId::current(),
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
    /// - [`Error::WrongStream`] if another stream is current than when the context was made. Nothing
    ///   was waited for, and the context stays usable.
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

    /// Check that no completion has failed and that this is the thread and the stream of the context.
    pub(crate) fn ensure_usable_here(&self) -> Result<(), Error> {
        self.ensure_not_failed()?;
        if thread::current().id() != self.shared.thread {
            return Err(Error::WrongThread);
        }
        if StreamId::current() != self.shared.stream {
            return Err(Error::WrongStream);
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
