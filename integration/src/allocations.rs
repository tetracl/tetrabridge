//! What CubeCL allocates on the device while a task runs.

use cubecl::config::memory::PersistentMemory;
use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig};
use cubecl::{MemoryPoolReport, MemoryScope};
use tetrabridge::{Context, Error};

/// Device buffers that a task allocated, the ones it has dropped again included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Allocated {
    pub buffers: u64,
    /// Their size, with the padding CubeCL adds.
    pub bytes: u64,
}

/// Run `task` and report the device buffers it allocated on the stream of `ctx`.
///
/// During the task CubeCL serves every allocation of the stream from its persistent pool. That
/// pool keeps a buffer that was dropped, so a temporary buffer is counted too.
///
/// A launch with slices and scalars only, as in this crate, allocates nothing itself. With CubeCL
/// 0.11.4 on CUDA, a kernel that takes tensors with their shapes needs a small buffer for these, and
/// so does every launch on a card older than Volta.
///
/// Not seen: work on another thread, host memory, and a task that chooses CubeCL's allocation mode
/// itself. After a panic in the task the stream keeps the allocation mode, so do not go on with it.
///
/// # Errors
/// - Those of [`Context::sync`].
/// - [`Error::RuntimeFailure`] if the count would mean nothing:
///   - The pool holds a free buffer, for example from a task that was found to allocate. The task
///     could use it unseen. Measure on a new thread, whose stream has pools of its own.
///   - Buffers were removed from the pool, before or during the task. `Client::memory_cleanup` does
///     that, and CUDA when an allocation fails.
///   - The configuration of CubeCL switches the pool off.
pub fn allocated_during<R: Send>(
    ctx: &Context,
    task: impl FnOnce() -> R + Send,
) -> Result<(R, Allocated), Error> {
    let config = CubeClRuntimeConfig::get();
    if matches!(config.memory.persistent_memory, PersistentMemory::Disabled) {
        return Err(Error::RuntimeFailure(
            "the persistent pool is switched off in the configuration of CubeCL".into(),
        ));
    }
    ctx.sync()?;
    let before = persistent_pool(ctx)?;
    if before.pages != before.usage.number_allocs {
        return Err(Error::RuntimeFailure(
            "a free buffer in the persistent pool would hide an allocation".into(),
        ));
    }
    let output = ctx.client().memory_persistent_allocation((), |()| task());
    ctx.sync()?;
    let after = persistent_pool(ctx)?;
    let allocated = Allocated {
        buffers: after.pages - before.pages,
        bytes: after.usage.bytes_reserved - before.usage.bytes_reserved,
    };
    Ok((output, allocated))
}

/// The state of the pool, if it still has every buffer it ever had.
fn persistent_pool(ctx: &Context) -> Result<MemoryPoolReport, Error> {
    let report = ctx.client().memory_report(MemoryScope::CurrentStream);
    match <[_; 1]>::try_from(report.streams) {
        Ok([stream]) if stream.pools.persistent.pages < stream.pools.persistent.pages_peak => {
            Err(Error::RuntimeFailure(
                "buffers were removed from the persistent pool, so they cannot be counted".into(),
            ))
        }
        Ok([stream]) => Ok(stream.pools.persistent),
        Err(streams) => Err(Error::RuntimeFailure(format!(
            "CubeCL reported the memory of {} streams instead of one",
            streams.len()
        ))),
    }
}
