//! The GPU that the tests use.

use std::sync::{Mutex, MutexGuard, PoisonError};

use cubecl::client::Client;

/// Let one test at a time use the GPU.
pub fn exclusive_gpu() -> MutexGuard<'static, ()> {
    static GPU: Mutex<()> = Mutex::new(());
    GPU.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A client of the first CUDA device or the default Metal device.
///
/// # Panics
/// Without the feature `metal` or `cuda`, or without a GPU: a missing GPU is never a pass.
#[must_use]
pub fn gpu_client() -> Client {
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
