//! The GPU that the tests use.

use std::sync::{Mutex, MutexGuard, PoisonError};

use cubecl::client::Client;
use tetrabridge::Context;

#[cfg(any(feature = "metal", feature = "cuda"))]
use crate::counting::Counting;
use crate::record;

/// Let one test at a time use the GPU.
pub fn exclusive_gpu() -> MutexGuard<'static, ()> {
    static GPU: Mutex<()> = Mutex::new(());
    GPU.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A new context on the first CUDA device or the default Metal device. The first one of a process
/// also prints what the run was made with.
///
/// # Panics
/// - Without the feature `metal` or `cuda`, or without a GPU: a missing GPU is never a pass.
/// - If git cannot tell the revision of this checkout.
#[must_use]
pub fn gpu_context() -> Context {
    let ctx = Context::from_cubecl(gpu_client());
    record::print_once(&ctx);
    ctx
}

/// As [`gpu_context`], on a server that counts, see [`counted_during`](crate::counting::counted_during).
///
/// # Panics
/// As [`gpu_context`].
#[must_use]
pub fn counting_gpu_context() -> Context {
    let client = gpu_client();
    #[cfg(feature = "cuda")]
    type Server = Counting<cubecl::cuda::CudaRuntime>;
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    type Server = Counting<cubecl::metal::MetalRuntime>;
    #[cfg(any(feature = "metal", feature = "cuda"))]
    let client = Client::load::<Server>(client.service_id().device);
    let ctx = Context::from_cubecl(client);
    record::print_once(&ctx);
    ctx
}

fn gpu_client() -> Client {
    #[cfg(feature = "cuda")]
    {
        cubecl::Device::cuda(0)
            .expect("CUDA feature enabled, but CUDA device 0 is unavailable")
            .client()
    }
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    {
        use cubecl::device::MetalDevice;
        // The default device opens on any machine and panics inside CubeCL when it is used
        // without a GPU, so look for a GPU first.
        cubecl::Device::metal(MetalDevice::IntegratedGpu(0))
            .or_else(|_| cubecl::Device::metal(MetalDevice::DiscreteGpu(0)))
            .and_then(|_| cubecl::Device::metal(MetalDevice::DefaultDevice))
            .expect("native Metal runtime is not linked, or no Metal GPU is available")
            .client()
    }
    #[cfg(not(any(feature = "metal", feature = "cuda")))]
    {
        panic!("enable --features metal or --features cuda to run GPU tests");
    }
}
