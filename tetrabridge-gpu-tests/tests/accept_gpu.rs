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
        cubecl::Device::metal_msl(cubecl::device::WgpuDeviceKind::default())
            .expect("Metal feature enabled, but Metal adapter is unavailable")
            .client()
    }
    #[cfg(not(any(feature = "metal", feature = "cuda")))]
    {
        panic!("enable --features metal or --features cuda to run GPU tests");
    }
}

#[test]
#[ignore = "pending M1.T2"]
fn m1_context_identity_same_gpu() {
    let ctx = Context::from_cubecl(gpu_client());
    let cloned = ctx.clone();
    let independent = Context::from_cubecl(gpu_client());

    assert!(ctx.compatible_with(&cloned));
    assert!(cloned.compatible_with(&ctx));
    assert!(!ctx.compatible_with(&independent));
    assert!(!independent.compatible_with(&ctx));
}
