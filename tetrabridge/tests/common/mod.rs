#![allow(dead_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};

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
pub fn stub_client() -> Client {
    stub_client_with_sync_flag().0
}

/// Create an isolated host-only CubeCL `Client` with a flag to inject `sync` failures.
pub fn stub_client_with_sync_flag() -> (Client, Arc<AtomicBool>) {
    let device_id = DeviceId::new(0x7F00, NEXT_STUB_DEVICE.fetch_add(1, Ordering::Relaxed));
    let fail_sync = Arc::new(AtomicBool::new(false));
    let server = StubServer::new(device_id, Arc::clone(&fail_sync));
    (Client::init(device_id, server), fail_sync)
}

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
                let bytes = (d.shape.iter().product::<usize>() * d.elem_size) as u64;
                total = total.saturating_add(bytes);
                let mut strides = vec![1usize; d.shape.len()];
                for i in (0..d.shape.len().saturating_sub(1)).rev() {
                    strides[i] = strides[i + 1] * d.shape[i + 1];
                }
                MemoryLayout::new(
                    Handle::new(service, stream_id, bytes),
                    Strides::new(&strides),
                )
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
    fail_sync: Arc<AtomicBool>,
}

impl StubServer {
    fn new(device_id: DeviceId, fail_sync: Arc<AtomicBool>) -> Self {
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
            fail_sync,
        }
    }
}

impl DeviceService for StubServer {
    fn init(device_id: DeviceId) -> Self {
        Self::new(device_id, Arc::new(AtomicBool::new(false)))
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
        _: StreamId,
    ) -> DynFut<Result<Vec<Bytes>, ServerError>> {
        Box::pin(core::future::ready(Ok(Vec::new())))
    }
    fn write(&mut self, _: Vec<(CopyDescriptor, Bytes)>, _: StreamId) {}
    fn sync(&mut self, _: Vec<BufferBinding>, _: StreamId) -> DynFut<Result<(), ServerError>> {
        if self.fail_sync.load(Ordering::Acquire) {
            Box::pin(core::future::ready(Err(ServerError::Generic {
                reason: "injected stub sync failure".into(),
                backtrace: BackTrace::capture(),
            })))
        } else {
            Box::pin(core::future::ready(Ok(())))
        }
    }
    fn check(&mut self, _: Vec<BufferBinding>, _: StreamId) -> Result<(), ServerError> {
        Ok(())
    }
    unsafe fn launch(
        &mut self,
        _: Box<dyn CubeKernel>,
        _: CubeCount,
        _: KernelArguments,
        _: StreamId,
        _: LaunchMode,
    ) {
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
