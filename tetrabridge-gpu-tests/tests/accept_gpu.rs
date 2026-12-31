use tetrabridge::Context;

fn gpu_client() -> cubecl::client::Client {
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

#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn m1_context_identity_same_gpu() {
    let ctx = Context::from_cubecl(gpu_client());
    let cloned = ctx.clone();
    let independent = Context::from_cubecl(gpu_client());

    assert!(ctx.compatible_with(&cloned));
    assert!(cloned.compatible_with(&ctx));
    assert!(!ctx.compatible_with(&independent));
    assert!(!independent.compatible_with(&ctx));
    cloned.sync().expect("sync on the device");
}

/// The feature `metal` runs on CubeCL's native Metal runtime, as in the consumers,
/// and not on Metal through wgpu.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
#[test]
fn metal_is_the_native_runtime() {
    let client = gpu_client();
    assert_eq!(client.name(), "metal");
    cubecl::future::reader::read_sync(client.sync()).expect("sync on the Metal device");
}
