//! Transfers and launches of all participants, counted in a server around CubeCL's own
//! (design section 6).
//!
//! Every participant submits through the client of its [`Context`], so a [`Counting`] server behind
//! that client sees the work of all of them. Use
//! [`counting_gpu_context`](crate::device::counting_gpu_context) and [`counted_during`].
//!
//! Not counted:
//! - Direct calls of Metal or CUDA.
//! - Access to a raw buffer with `Client::get_resource`. A participant that asks for it by the type
//!   of CubeCL's server is refused, so it cannot be measured here.
//! - Arguments of a launch are no writes: the scalars and the lengths of its buffers. Their size is
//!   in [`Counts::largest_arguments`].
//! - On CUDA a launch with a dynamic cube count reads that count back. This is no read either, but
//!   one of [`Counts::dynamic_launches`].
//! - Launches that CubeCL replays from a captured graph.
//! - A read by `Client::read_lazy` whose bytes are first used after the task. CubeCL starts it then.

use std::any::TypeId;
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};

use cubecl::bytes::Bytes;
use cubecl::dry_run::LaunchMode;
use cubecl::ir::ElemType;
use cubecl::profile::ProfileDuration;
use cubecl::server::{
    BufferBinding, CopyDescriptor, CubeCount, Handle, KernelArguments, ProfileError,
    ProfilingToken, ReduceOperation, Server, ServerCommunication, ServerError, ServerStorage,
    ServerUtilities,
};
use cubecl::{CubeKernel, MemoryAllocationMode, StreamMemoryReport};
use cubecl_common::device::{
    DeviceId, DeviceService, DeviceServiceStage, ServerUtilitiesHandle, ServiceId,
};
use cubecl_environment::{future::DynFut, stream::StreamId};
use cubecl_runtime::id::GraphId;
use cubecl_runtime::logging::ServerLogger;
use cubecl_runtime::memory_management::ManagedMemoryHandle;
use cubecl_runtime::runtime::Runtime;
use cubecl_runtime::storage::{ComputeStorage, ManagedResource};
use tetrabridge::{Context, Error};

/// What reached a [`Counting`] server.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Buffers that were downloaded to the host.
    pub reads: u64,
    /// Buffers that were uploaded from the host.
    pub writes: u64,
    /// Kernel launches, the dynamic ones included.
    pub launches: u64,
    /// Launches that take their cube count from a buffer.
    pub dynamic_launches: u64,
    /// Bytes of scalars and lengths in the launch that had the most.
    pub largest_arguments: usize,
}

type Shared = Arc<Mutex<Counts>>;

/// The counts of each [`Counting`] server of this process. CubeCL makes the servers itself and hands
/// none out.
static SERVERS: LazyLock<Mutex<HashMap<ServiceId, Shared>>> = LazyLock::new(Mutex::default);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Run `task` and report what reached the server of `ctx` meanwhile, from any context or thread.
///
/// Waits before and after the task: CubeCL queues uploads and launches, and the server sees them
/// later. Work that the task submits on another stream or thread is counted only if the task waits
/// for it. Run one task at a time.
///
/// # Errors
/// - Those of [`Context::sync`].
/// - [`Error::RuntimeFailure`] if the server of `ctx` does not count. Zero would mean nothing then.
pub fn counted_during<R>(ctx: &Context, task: impl FnOnce() -> R) -> Result<(R, Counts), Error> {
    let server = lock(&SERVERS).get(&ctx.client().service_id()).cloned();
    let counts = server.ok_or_else(|| {
        Error::RuntimeFailure("the server of this context does not count transfers".into())
    })?;
    ctx.sync()?;
    *lock(&counts) = Counts::default();
    let output = task();
    ctx.sync()?;
    let counted = *lock(&counts);
    Ok((output, counted))
}

/// The server of `R` with [`Counts`]. Make a client on it with `Client::load`.
///
/// It passes every call on unchanged. That includes the methods for which the traits have a default:
/// without them here, a call would end in the default and not reach the server of `R`. The compiler
/// does not find a missing one, so read the four traits again at each update of CubeCL.
pub struct Counting<R: Runtime> {
    server: R::Server,
    counts: Shared,
}

impl<R: Runtime> fmt::Debug for Counting<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Counting").field(&self.server).finish()
    }
}

impl<R: Runtime> DeviceService for Counting<R> {
    fn init(device: DeviceId) -> Self {
        let server = R::Server::init(device);
        let counts = Shared::default();
        let service = TypeId::of::<Self>();
        lock(&SERVERS).insert(ServiceId { device, service }, counts.clone());
        Self { server, counts }
    }

    fn utilities(&self) -> ServerUtilitiesHandle {
        DeviceService::utilities(&self.server)
    }

    fn stage() -> DeviceServiceStage {
        R::Server::stage()
    }
}

impl<R: Runtime> ServerCommunication for Counting<R> {
    fn sync_collective(&mut self, stream: StreamId) -> Result<(), ServerError> {
        self.server.sync_collective(stream)
    }

    fn comm_init(&mut self, devices: Vec<DeviceId>) -> Result<(), ServerError> {
        self.server.comm_init(devices)
    }

    fn all_reduce(
        &mut self,
        src: BufferBinding,
        dst: BufferBinding,
        dtype: ElemType,
        stream: StreamId,
        op: ReduceOperation,
        devices: Vec<DeviceId>,
    ) -> Result<(), ServerError> {
        self.server.all_reduce(src, dst, dtype, stream, op, devices)
    }

    fn send(
        &mut self,
        src: CopyDescriptor,
        dtype: ElemType,
        stream: StreamId,
        to: DeviceId,
    ) -> Result<(), ServerError> {
        self.server.send(src, dtype, stream, to)
    }

    fn recv(
        &mut self,
        dst: Handle,
        dtype: ElemType,
        stream: StreamId,
        from: DeviceId,
    ) -> Result<(), ServerError> {
        self.server.recv(dst, dtype, stream, from)
    }
}

impl<R: Runtime> Server for Counting<R> {
    fn read(
        &mut self,
        buffers: Vec<CopyDescriptor>,
        stream: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        lock(&self.counts).reads += buffers.len() as u64;
        self.server.read(buffers, stream)
    }

    fn write(&mut self, buffers: Vec<(CopyDescriptor, Bytes)>, stream: StreamId) {
        lock(&self.counts).writes += buffers.len() as u64;
        self.server.write(buffers, stream);
    }

    unsafe fn launch(
        &mut self,
        kernel: Box<dyn CubeKernel>,
        count: CubeCount,
        arguments: KernelArguments,
        stream: StreamId,
        mode: LaunchMode,
    ) {
        {
            let mut counts = lock(&self.counts);
            counts.launches += 1;
            counts.dynamic_launches += u64::from(matches!(count, CubeCount::Dynamic(_)));
            let size = size_of_val(arguments.info.data.as_slice());
            counts.largest_arguments = counts.largest_arguments.max(size);
        }
        // SAFETY: the caller keeps the contract of `launch`, and the arguments are unchanged.
        unsafe { self.server.launch(kernel, count, arguments, stream, mode) };
    }

    fn initialize_memory(
        &mut self,
        memory: ManagedMemoryHandle,
        size: u64,
        stream: StreamId,
    ) -> Result<(), ServerError> {
        self.server.initialize_memory(memory, size, stream)
    }

    fn staging(&mut self, sizes: &[usize], stream: StreamId) -> Result<Vec<Bytes>, ServerError> {
        self.server.staging(sizes, stream)
    }

    fn logger(&self) -> Arc<ServerLogger> {
        self.server.logger()
    }

    fn utilities(&self) -> Arc<ServerUtilities> {
        Server::utilities(&self.server)
    }

    fn sync(
        &mut self,
        buffers: Vec<BufferBinding>,
        stream: StreamId,
    ) -> DynFut<Result<(), ServerError>> {
        self.server.sync(buffers, stream)
    }

    fn check(&mut self, buffers: Vec<BufferBinding>, stream: StreamId) -> Result<(), ServerError> {
        self.server.check(buffers, stream)
    }

    fn flush(&mut self, stream: StreamId) -> Result<(), ServerError> {
        self.server.flush(stream)
    }

    fn graph_prepare(&mut self, stream: StreamId) -> Result<(), ServerError> {
        self.server.graph_prepare(stream)
    }

    fn begin_capture(&mut self, stream: StreamId) -> Result<(), ServerError> {
        self.server.begin_capture(stream)
    }

    fn end_capture(&mut self, stream: StreamId) -> Result<GraphId, ServerError> {
        self.server.end_capture(stream)
    }

    fn replay(&mut self, graph: GraphId, stream: StreamId) -> Result<(), ServerError> {
        self.server.replay(graph, stream)
    }

    fn graph_destroy(&mut self, graph: GraphId, stream: StreamId) {
        self.server.graph_destroy(graph, stream);
    }

    fn memory_report(&mut self, stream: StreamId) -> Option<StreamMemoryReport> {
        self.server.memory_report(stream)
    }

    fn stream_ids(&self) -> Vec<StreamId> {
        self.server.stream_ids()
    }

    fn memory_cleanup(&mut self, stream: StreamId) -> Result<(), ServerError> {
        self.server.memory_cleanup(stream)
    }

    fn start_profile(&mut self, stream: StreamId) -> Result<ProfilingToken, ServerError> {
        self.server.start_profile(stream)
    }

    fn end_profile(
        &mut self,
        stream: StreamId,
        token: ProfilingToken,
    ) -> Result<ProfileDuration, ProfileError> {
        self.server.end_profile(stream, token)
    }

    fn abandon_profile(&mut self, stream: StreamId, token: ProfilingToken) {
        self.server.abandon_profile(stream, token);
    }

    fn allocation_mode(&mut self, mode: MemoryAllocationMode, stream: StreamId) {
        self.server.allocation_mode(mode, stream);
    }
}

impl<R: Runtime> ServerStorage for Counting<R> {
    type Storage = <R::Server as ServerStorage>::Storage;

    fn get_resource(
        &mut self,
        buffer: BufferBinding,
        stream: StreamId,
    ) -> Result<ManagedResource<<Self::Storage as ComputeStorage>::Resource>, ServerError> {
        self.server.get_resource(buffer, stream)
    }
}
