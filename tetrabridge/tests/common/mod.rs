#![allow(dead_code)]

use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::{Arc, Mutex};
use std::task::Poll;
use std::time::Duration;

use cubecl::bytes::Bytes;
use cubecl::client::Client;
use cubecl::dry_run::LaunchMode;
use cubecl::ir::{
    DeviceIdentity, DeviceProperties, HardwareProperties, MemoryDeviceProperties, TargetProperties,
    features::Features,
};
use cubecl::profile::{ProfileDuration, TimingMethod};
use cubecl::server::{
    BufferBinding, CopyDescriptor, CubeCount, Handle, IoError, KernelArguments, MemoryLayout,
    MemoryLayoutDescriptor, MemoryLayoutPolicy, ProfileError, ProfilingToken, Server,
    ServerCommunication, ServerError, ServerStorage, ServerUtilities,
};
use cubecl::zspace::Strides;
use cubecl::{CubeKernel, MemoryAllocationMode, StreamMemoryReport};
use cubecl_common::device::{DeviceId, DeviceService, ServerUtilitiesHandle, ServiceId};
use cubecl_environment::{backtrace::BackTrace, future::DynFut, stream::StreamId};
use cubecl_runtime::logging::ServerLogger;
use cubecl_runtime::memory_management::ManagedMemoryHandle;
use cubecl_runtime::storage::{
    ComputeStorage, ManagedResource, StorageHandle, StorageId, StorageUtilization,
};

static NEXT_STUB_DEVICE: AtomicU16 = AtomicU16::new(1);

/// Create an isolated host-only CubeCL `Client` backed by `StubServer` (no `cubecl-cpu`).
///
/// Mock limits: `empty` returns independent handles per descriptor, `read` returns empty
/// bytes (do not call `Client::read_one` on stub handles), and `launch` runs nothing and is
/// only recorded.
pub fn stub_client() -> Client {
    stub_client_with_control().0
}

/// Like [`stub_client`], with a control to script `sync` and to see what reached the server.
pub fn stub_client_with_control() -> (Client, Arc<StubControl>) {
    let device_id = DeviceId::new(0x7F00, NEXT_STUB_DEVICE.fetch_add(1, Ordering::Relaxed));
    let server = StubServer::new(device_id);
    let control = server.control.clone();
    (Client::init(device_id, server), control)
}

/// How the next `sync` of a [`StubServer`] ends.
#[derive(Debug, Clone, Copy, Default)]
pub enum SyncOutcome {
    #[default]
    Complete,
    /// Complete on another thread, some time after the call.
    CompleteLater,
    Fail,
    Panic,
}

/// Script and record of a [`StubServer`].
#[derive(Debug, Default)]
pub struct StubControl {
    next_sync: Mutex<SyncOutcome>,
    calls: Mutex<Vec<(&'static str, StreamId)>>,
    completed_later: AtomicBool,
}

impl StubControl {
    /// Set how the next `sync` ends. Later ones complete again.
    pub fn next_sync(&self, outcome: SyncOutcome) {
        *self.next_sync.lock().unwrap() = outcome;
    }

    /// The `sync`, `read`, `write` and `launch` calls that reached the server, with their streams.
    ///
    /// CubeCL queues launches and writes, so this first drains the queue of `client`, which must
    /// be a client of the same server. The flush itself is not recorded, nor are allocations.
    pub fn calls(&self, client: &Client) -> Vec<(&'static str, StreamId)> {
        client.flush().expect("stub flush succeeds");
        self.calls.lock().unwrap().clone()
    }

    /// Whether a `CompleteLater` sync has completed.
    pub fn completed_later(&self) -> bool {
        self.completed_later.load(Ordering::SeqCst)
    }

    fn record(&self, call: &'static str, stream: StreamId) {
        self.calls.lock().unwrap().push((call, stream));
    }
}

/// Alignment of allocations in bytes, as on native Metal.
const STUB_ALIGNMENT: u64 = 256;

#[derive(Debug)]
struct StubLayoutPolicy;

impl MemoryLayoutPolicy for StubLayoutPolicy {
    fn apply(
        &self,
        service: ServiceId,
        stream_id: StreamId,
        descriptors: &[MemoryLayoutDescriptor],
    ) -> (Handle, Vec<MemoryLayout>) {
        let mut total = 0u64;
        let layouts = descriptors
            .iter()
            .map(|d| {
                let elems = d.shape.iter().try_fold(1usize, |a, &x| a.checked_mul(x));
                let bytes = elems
                    .and_then(|n| n.checked_mul(d.elem_size))
                    .expect("stub layout size overflow") as u64;
                total = total.saturating_add(bytes);
                let mut strides = vec![1usize; d.shape.len()];
                for i in (0..d.shape.len().saturating_sub(1)).rev() {
                    strides[i] = strides[i + 1] * d.shape[i + 1];
                }
                // As in CubeCL's own policy, the size is rounded up and the excess is an offset
                // at the end.
                let size = bytes.next_multiple_of(STUB_ALIGNMENT);
                let handle = Handle::new(service, stream_id, size)
                    .offset_start(0)
                    .offset_end(size - bytes);
                MemoryLayout::new(handle, Strides::new(&strides))
            })
            .collect();
        (Handle::new(service, stream_id, total), layouts)
    }
}

#[derive(Debug)]
pub struct StubStorage;

impl ComputeStorage for StubStorage {
    type Resource = ();
    fn alignment(&self) -> usize {
        16
    }
    fn get(&mut self, _: &StorageHandle) -> Result<(), IoError> {
        Ok(())
    }
    fn alloc(&mut self, size: u64) -> Result<StorageHandle, IoError> {
        Ok(StorageHandle::new(
            StorageId::new(),
            StorageUtilization { offset: 0, size },
        ))
    }
    fn dealloc(&mut self, _: StorageId) {}
    fn flush(&mut self) {}
    fn bytes_allocated(&self) -> u64 {
        0
    }
}

#[derive(Debug)]
pub struct StubServer {
    utilities: Arc<ServerUtilities>,
    control: Arc<StubControl>,
}

impl StubServer {
    fn new(device_id: DeviceId) -> Self {
        let hardware = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            plane_size_min: 32,
            plane_size_max: 32,
            max_bindings: 16,
            max_shared_memory_size: 16 * 1024,
            max_cube_count: (65535, 65535, 65535),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 64),
            num_streaming_multiprocessors: None,
            num_cpu_cores: None,
            last_level_cache_size: None,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            max_vector_size: 4,
            cube_mma_reserved_shared_memory: 0,
        };
        let props = DeviceProperties::new(
            Features::default(),
            MemoryDeviceProperties::new(1 << 30, 16),
            hardware,
            TimingMethod::System,
            DeviceIdentity::default(),
        );
        let (utilities, _captures) = ServerUtilities::init(
            ServiceId::of::<Self>(device_id),
            "tetrabridge-stub",
            props,
            TargetProperties::default(),
            Arc::new(ServerLogger::default()),
            StubLayoutPolicy,
        );
        Self {
            utilities: Arc::new(utilities),
            control: Arc::default(),
        }
    }
}

impl DeviceService for StubServer {
    fn init(device_id: DeviceId) -> Self {
        Self::new(device_id)
    }
    fn utilities(&self) -> ServerUtilitiesHandle {
        self.utilities.clone()
    }
}

impl ServerCommunication for StubServer {}

impl Server for StubServer {
    fn initialize_memory(
        &mut self,
        _: ManagedMemoryHandle,
        _: u64,
        _: StreamId,
    ) -> Result<(), ServerError> {
        Ok(())
    }
    fn logger(&self) -> Arc<ServerLogger> {
        self.utilities.logger.clone()
    }
    fn utilities(&self) -> Arc<ServerUtilities> {
        self.utilities.clone()
    }
    fn read(
        &mut self,
        _: Vec<CopyDescriptor>,
        stream: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        self.control.record("read", stream);
        Box::pin(core::future::ready(Ok(Vec::new())))
    }
    fn write(&mut self, _: Vec<(CopyDescriptor, Bytes)>, stream: StreamId) {
        self.control.record("write", stream);
    }
    fn sync(&mut self, _: Vec<BufferBinding>, stream: StreamId) -> DynFut<Result<(), ServerError>> {
        self.control.record("sync", stream);
        let outcome = std::mem::take(&mut *self.control.next_sync.lock().unwrap());
        let result = match outcome {
            SyncOutcome::Complete => Ok(()),
            SyncOutcome::CompleteLater => {
                let control = self.control.clone();
                let mut started = false;
                return Box::pin(core::future::poll_fn(move |cx| {
                    if control.completed_later() {
                        return Poll::Ready(Ok(()));
                    }
                    if !std::mem::replace(&mut started, true) {
                        let (control, waker) = (control.clone(), cx.waker().clone());
                        std::thread::spawn(move || {
                            std::thread::sleep(Duration::from_millis(50));
                            control.completed_later.store(true, Ordering::SeqCst);
                            waker.wake();
                        });
                    }
                    Poll::Pending
                }));
            }
            SyncOutcome::Fail => Err(ServerError::Generic {
                reason: "stub device lost".into(),
                backtrace: BackTrace::capture(),
            }),
            SyncOutcome::Panic => panic!("stub server panicked"),
        };
        Box::pin(core::future::ready(result))
    }
    fn check(&mut self, _: Vec<BufferBinding>, _: StreamId) -> Result<(), ServerError> {
        Ok(())
    }
    unsafe fn launch(
        &mut self,
        _: Box<dyn CubeKernel>,
        _: CubeCount,
        _: KernelArguments,
        stream: StreamId,
        _: LaunchMode,
    ) {
        self.control.record("launch", stream);
    }
    fn flush(&mut self, _: StreamId) -> Result<(), ServerError> {
        Ok(())
    }
    fn memory_report(&mut self, _: StreamId) -> Option<StreamMemoryReport> {
        None
    }
    fn memory_cleanup(&mut self, _: StreamId) -> Result<(), ServerError> {
        Ok(())
    }
    fn start_profile(&mut self, _: StreamId) -> Result<ProfilingToken, ServerError> {
        Ok(ProfilingToken { id: 0 })
    }
    fn end_profile(
        &mut self,
        _: StreamId,
        _: ProfilingToken,
    ) -> Result<ProfileDuration, ProfileError> {
        Err(ProfileError::NotMeasured {
            backtrace: BackTrace::capture(),
        })
    }
    fn allocation_mode(&mut self, _: MemoryAllocationMode, _: StreamId) {}
}

impl ServerStorage for StubServer {
    type Storage = StubStorage;
    fn get_resource(
        &mut self,
        _: BufferBinding,
        _: StreamId,
    ) -> Result<ManagedResource<()>, ServerError> {
        Err(ServerError::Io(IoError::UnsupportedIoOperation {
            backtrace: BackTrace::capture(),
        }))
    }
}
