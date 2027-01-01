use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;
use std::sync::{Mutex, MutexGuard, PoisonError, mpsc};
use std::time::{Duration, Instant};
use tetrabridge::{AllocationId, BufferView, BufferViewMut, Context, Error, Scalar, validate_pair};

/// Let one test at a time use the GPU, so that no other test disturbs a time measurement.
fn exclusive_gpu() -> MutexGuard<'static, ()> {
    static GPU: Mutex<()> = Mutex::new(());
    GPU.lock().unwrap_or_else(PoisonError::into_inner)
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

#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn m1_context_identity_same_gpu() {
    let _gpu = exclusive_gpu();
    let ctx = Context::from_cubecl(gpu_client());
    let cloned = ctx.clone();
    let independent = Context::from_cubecl(gpu_client());

    assert!(ctx.compatible_with(&cloned));
    assert!(cloned.compatible_with(&ctx));
    assert!(!ctx.compatible_with(&independent));
    assert!(!independent.compatible_with(&ctx));

    // On the same device, so only the identity tells the contexts apart.
    assert_eq!(ctx.client().service_id(), independent.client().service_id());
    let (own, foreign) = (ctx.client().empty(64), independent.client().empty(64));
    let mut dst = ctx.client().empty(64);
    // SAFETY: all are root handles of their contexts, and no kernel is launched.
    let (own, foreign, dst) = unsafe {
        (
            BufferView::<u32>::from_handle(&ctx, &own, AllocationId::new(), 16, 16).unwrap(),
            BufferView::<u32>::from_handle(&independent, &foreign, AllocationId::new(), 16, 16)
                .unwrap(),
            BufferViewMut::<u32>::from_handle(&cloned, &mut dst, AllocationId::new(), 16, 16)
                .unwrap(),
        )
    };
    assert_eq!(validate_pair(&ctx, &own, &dst), Ok(()));
    assert_eq!(
        validate_pair(&ctx, &foreign, &dst),
        Err(Error::WrongContext)
    );
    cloned.sync().expect("sync on the device");
}

fn check_real_allocations<T: Scalar>(ctx: &Context) {
    for len in [0usize, 1, 15, 16, 17, 101] {
        let (exact, padded) = (len.max(1), len.max(1).next_multiple_of(16));
        for capacity in [exact, padded] {
            let mut handle = ctx.client().empty(capacity * T::BYTE_SIZE);
            let id = AllocationId::new();
            // SAFETY: the handle is a root handle of `ctx`, nothing else uses it, and no kernel
            // is launched, so no element is read or written.
            unsafe {
                let view = BufferView::<T>::from_handle(ctx, &handle, id, len, capacity).unwrap();
                assert_eq!(view.len(), len);
                assert_eq!(view.binding().unwrap().binding_len(), len.max(1));
                // The device rounds the allocation up, but the excess is not capacity.
                assert_eq!(
                    BufferView::<T>::from_handle(ctx, &handle, id, len, capacity + 1).unwrap_err(),
                    Error::OutOfBounds {
                        offset: 0,
                        len: capacity + 1,
                        limit: capacity
                    }
                );
                let view = BufferViewMut::<T>::from_handle(ctx, &mut handle, id, len, capacity);
                assert_eq!(view.unwrap().len(), len);
            }
        }
    }
}

#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn views_accept_real_exact_and_padded_allocations() {
    let _gpu = exclusive_gpu();
    let ctx = Context::from_cubecl(gpu_client());
    check_real_allocations::<f32>(&ctx);
    check_real_allocations::<u32>(&ctx);
    #[cfg(feature = "cuda")]
    check_real_allocations::<f64>(&ctx);
}

/// The feature `metal` runs on CubeCL's native Metal runtime, as in the consumers,
/// and not on Metal through wgpu.
#[cfg(all(feature = "metal", not(feature = "cuda")))]
#[test]
fn metal_is_the_native_runtime() {
    let _gpu = exclusive_gpu();
    let client = gpu_client();
    assert_eq!(client.name(), "metal");
    cubecl::future::reader::read_sync(client.sync()).expect("sync on the Metal device");
}

/// Copy `len` elements between two ranges, each given by its offset in the bound root.
///
/// Elements past the end of a bound buffer are left out, so a binding that is too short shows.
/// CubeCL does not refuse them by itself.
#[cube(launch)]
fn copy_range<N: Numeric>(src: &[N], dst: &mut [N], src_offset: u32, dst_offset: u32, len: u32) {
    let from = src_offset as usize + ABSOLUTE_POS;
    let to = dst_offset as usize + ABSOLUTE_POS;
    if ABSOLUTE_POS < len as usize && from < src.len() && to < dst.len() {
        dst[to] = src[from];
    }
}

/// Run [`copy_range`] the way a consumer does: validate, bind, launch, wait.
fn copy_on_device<T: Scalar + Numeric>(
    ctx: &Context,
    src: &BufferView<'_, T>,
    dst: &mut BufferViewMut<'_, T>,
) -> Result<(), Error> {
    validate_pair(ctx, src, dst)?;
    let (src, dst) = (src.binding()?, dst.binding_mut()?);
    assert_eq!(src.len(), dst.len());
    if dst.is_empty() {
        return Ok(());
    }
    let len = u32::try_from(dst.len()).unwrap();
    // SAFETY: both handles are live and exactly as long as their bindings, and the kernel stays
    // inside the ranges that `validate_pair` has accepted.
    let (src_arg, dst_arg) = unsafe {
        (
            BufferArg::from_raw_parts(src.kernel_handle(), src.binding_len()),
            BufferArg::from_raw_parts(dst.kernel_handle(), dst.binding_len()),
        )
    };
    copy_range::launch::<T>(
        ctx.client(),
        CubeCount::Static(len.div_ceil(16), 1, 1),
        CubeDim::new_1d(16),
        src_arg,
        dst_arg,
        src.offset_as()?,
        dst.offset_as()?,
        len,
    );
    ctx.sync()
}

/// Bytes of an allocation on the device, so that a comparison has no tolerance.
fn read_bits(ctx: &Context, handle: &Handle) -> Vec<u8> {
    ctx.client().check([handle]).expect("the kernel ran");
    ctx.client().read_one(handle.clone()).unwrap().to_vec()
}

fn check_kernel_writes_only_the_view<T: Scalar + Numeric + CubeElement>(ctx: &Context) {
    let value = |i: usize| T::from_int(i as i64 + 1);
    let guard = T::from_int(777);
    let (from, to) = (1, 3);
    for len in [0usize, 1, 15, 16, 17, 101] {
        let logical = to + len;
        for capacity in [logical, logical.next_multiple_of(16)] {
            let values: Vec<T> = (0..capacity).map(value).collect();
            let mut expected = vec![guard; capacity];
            let src = ctx.client().create_from_slice(T::as_bytes(&values));
            let mut dst = ctx.client().create_from_slice(T::as_bytes(&expected));
            expected[to..to + len].copy_from_slice(&values[from..from + len]);
            // SAFETY: both are root handles of `ctx` with initialised elements, and only this
            // test uses them, one operation at a time.
            let (src, mut dst_root) = unsafe {
                let (a, b) = (AllocationId::new(), AllocationId::new());
                (
                    BufferView::<T>::from_handle(ctx, &src, a, logical, capacity).unwrap(),
                    BufferViewMut::<T>::from_handle(ctx, &mut dst, b, logical, capacity).unwrap(),
                )
            };
            copy_on_device(
                ctx,
                &src.slice(from..from + len).unwrap(),
                &mut dst_root.slice_mut(to..to + len).unwrap(),
            )
            .unwrap();
            assert_eq!(
                read_bits(ctx, &dst),
                T::as_bytes(&expected),
                "length {len}, capacity {capacity}"
            );
        }
    }
}

/// Two handles of one allocation: an overlap is refused and changes nothing, adjacent ranges work.
fn check_aliases<T: Scalar + Numeric + CubeElement>(ctx: &Context) {
    let mut expected: Vec<T> = (0..32).map(|i| T::from_int(i + 1)).collect();
    let handle = ctx.client().create_from_slice(T::as_bytes(&expected));
    let mut alias = handle.clone();
    let id = AllocationId::new();
    // SAFETY: both handles are the root of one allocation of `ctx` with one ID. The reader covers
    // elements 0..16 only, and the kernel writes 16..32. The test waits for the kernel before it
    // reads the whole allocation.
    let (src, mut dst) = unsafe {
        (
            BufferView::<T>::from_handle(ctx, &handle, id, 16, 32).unwrap(),
            BufferViewMut::<T>::from_handle(ctx, &mut alias, id, 32, 32).unwrap(),
        )
    };
    assert_eq!(
        copy_on_device(ctx, &src, &mut dst.slice_mut(15..31).unwrap()),
        Err(Error::ConflictingAccess)
    );
    assert_eq!(read_bits(ctx, &handle), T::as_bytes(&expected));

    copy_on_device(ctx, &src, &mut dst.slice_mut(16..32).unwrap()).unwrap();
    expected.copy_within(0..16, 16);
    assert_eq!(read_bits(ctx, &handle), T::as_bytes(&expected));
}

#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn a_kernel_writes_exactly_the_bound_view() {
    let _gpu = exclusive_gpu();
    let ctx = Context::from_cubecl(gpu_client());
    check_kernel_writes_only_the_view::<f32>(&ctx);
    check_kernel_writes_only_the_view::<u32>(&ctx);
    #[cfg(feature = "cuda")]
    check_kernel_writes_only_the_view::<f64>(&ctx);
}

#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn aliases_of_one_allocation_are_kept_apart() {
    let _gpu = exclusive_gpu();
    let ctx = Context::from_cubecl(gpu_client());
    check_aliases::<f32>(&ctx);
    check_aliases::<u32>(&ctx);
    #[cfg(feature = "cuda")]
    check_aliases::<f64>(&ctx);
}

/// Keep the device busy for a time that grows with `rounds`.
#[cube(launch)]
fn spin(out: &mut [u32], rounds: u32) {
    let mut x = out[ABSOLUTE_POS];
    for i in 0..rounds {
        x = x * 1664525u32 + i;
    }
    out[ABSOLUTE_POS] = x;
}

/// Launch [`spin`] through `client` on a buffer of 64 elements.
fn launch_spin(client: &Client, handle: &Handle, rounds: u32) {
    // SAFETY: the handle is live and has 64 elements, one for each unit of the kernel.
    let out = unsafe { BufferArg::from_raw_parts(handle.clone(), 64) };
    let count = CubeCount::Static(1, 1, 1);
    spin::launch(client, count, CubeDim::new_1d(64), out, rounds);
}

/// The time of a read of `handle`, which waits for the kernels that write it.
fn time_of_read(ctx: &Context, handle: &Handle) -> Duration {
    let start = Instant::now();
    read_bits(ctx, handle);
    start.elapsed()
}

/// Rounds for which [`spin`] runs at least 200 ms, and the time of a read that waits for it.
fn long_kernel(ctx: &Context, handle: &Handle) -> (u32, Duration) {
    // The first launch also compiles the kernel.
    launch_spin(ctx.client(), handle, 1);
    time_of_read(ctx, handle);
    let long = Duration::from_millis(200);
    (20..31)
        .map(|power| {
            // The shorter of two times, because a delay from outside makes a time longer.
            let times = [(); 2].map(|()| {
                launch_spin(ctx.client(), handle, 1 << power);
                time_of_read(ctx, handle)
            });
            (1 << power, times[0].min(times[1]))
        })
        .find(|(_, time)| *time >= long)
        .expect("a kernel that runs long enough")
}

/// The time of `Context::sync` and of a read after it, against a read that has to wait itself.
#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn sync_waits_for_the_kernel() {
    let _gpu = exclusive_gpu();
    let ctx = Context::from_cubecl(gpu_client());
    let handle = ctx.client().create_from_slice(u32::as_bytes(&[1; 64]));
    let (rounds, waiting_read) = long_kernel(&ctx, &handle);

    launch_spin(ctx.client(), &handle, rounds);
    let start = Instant::now();
    ctx.sync().unwrap();
    let sync = start.elapsed();
    let read = time_of_read(&ctx, &handle);
    assert!(
        sync >= waiting_read / 2 && read <= waiting_read / 4,
        "sync took {sync:?} and the read after it {read:?}, a read without sync {waiting_read:?}"
    );
}

/// Launch a kernel through `client` on another thread. Return the time of `Context::sync`, and then
/// the time for which `client` itself still has to wait on that thread.
fn sync_after_launch_elsewhere(ctx: &Context, client: &Client, rounds: u32) -> [Duration; 2] {
    let handle = ctx.client().create_from_slice(u32::as_bytes(&[1; 64]));
    ctx.sync().unwrap();
    // Channels and no barriers: if one side panics, the other one does not wait for ever.
    let (launched, wait_launched) = mpsc::channel();
    let (measured, wait_measured) = mpsc::channel::<()>();
    let handle = &handle;
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || {
            let wait = || cubecl::future::reader::read_sync(client.sync()).unwrap();
            // The first work on a stream also creates it, so that is done before the measurement.
            launch_spin(client, handle, 1);
            wait();
            launch_spin(client, handle, rounds);
            launched.send(()).unwrap();
            // The thread runs on, so nothing is submitted only because it ends.
            let _ = wait_measured.recv();
            let start = Instant::now();
            wait();
            start.elapsed()
        });
        wait_launched.recv().unwrap();
        let start = Instant::now();
        let result = ctx.sync();
        let sync = start.elapsed();
        drop(measured);
        result.unwrap();
        [sync, worker.join().unwrap()]
    })
}

/// `Context::sync` waits for a kernel of another thread, if the client of that thread keeps to the
/// stream of the context. Without that it succeeds while the kernel still runs.
#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn sync_waits_for_another_thread_on_the_stream_of_the_context() {
    let _gpu = exclusive_gpu();
    let ctx = Context::from_cubecl(gpu_client());
    let handle = ctx.client().create_from_slice(u32::as_bytes(&[1; 64]));
    let (rounds, kernel) = long_kernel(&ctx, &handle);

    ctx.sync().unwrap();
    let plain = ctx.client().clone();
    let mut fixed = plain.clone();
    // SAFETY: the stream is the one of the context, of which this client is a clone. The test
    // launches one kernel at a time, and waits for it.
    unsafe { fixed.set_stream(handle.stream) };
    let [sync, rest] = sync_after_launch_elsewhere(&ctx, &fixed, rounds);
    assert!(
        sync >= kernel / 2 && rest <= kernel / 4,
        "fixed: sync took {sync:?}, and {rest:?} were left of a kernel of {kernel:?}"
    );
    // One success shows that `sync` does not wait here. A delay from outside can hide it, so there
    // are three tries.
    let mut tries = Vec::new();
    let missed = (0..3).any(|_| {
        let [sync, rest] = sync_after_launch_elsewhere(&ctx, &plain, rounds);
        tries.push((sync, rest));
        sync <= kernel / 4 && rest >= kernel / 2
    });
    assert!(
        missed,
        "not fixed: times of sync and what was left of a kernel of {kernel:?}: {tries:?}. If an \
         update of CubeCL changed this, correct the docs of `Context` and this test"
    );
}

/// Read far outside `src`. This changes no memory.
#[cfg(feature = "cuda")]
#[cube(launch_unchecked)]
fn read_far_outside(src: &[u32], out: &mut [u32], mega_elements: u32) {
    out[ABSOLUTE_POS] = src[mega_elements as usize * 1048576 + ABSOLUTE_POS];
}

/// A real fault: the kernel reads an address that is not mapped.
///
/// The fault ends the use of the device in the whole process, so this test runs itself again in
/// a process of its own. There is no such test for Metal. The same read returns zeros there, and a
/// kernel that runs until the system stops it could freeze the display.
#[cfg(feature = "cuda")]
#[test]
fn a_device_fault_is_reported_and_blocks_reuse() {
    let _gpu = exclusive_gpu();
    const CHILD: &str = "TETRABRIDGE_TEST_FAULT";
    if std::env::var_os(CHILD).is_none() {
        let name = "a_device_fault_is_reported_and_blocks_reuse";
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .env(CHILD, "1")
            .output()
            .unwrap();
        let output = String::from_utf8_lossy(&child.stdout);
        assert!(
            child.status.success() && output.contains("1 passed"),
            "{}\n{output}\n{}",
            child.status,
            String::from_utf8_lossy(&child.stderr)
        );
        return;
    }

    let ctx = Context::from_cubecl(gpu_client());
    let src = ctx.client().create_from_slice(u32::as_bytes(&[5; 64]));
    let out = ctx.client().create_from_slice(u32::as_bytes(&[1; 64]));
    // SAFETY: a root handle of `ctx` that nothing writes.
    let view = unsafe { BufferView::<u32>::from_handle(&ctx, &src, AllocationId::new(), 64, 64) };
    let view = view.unwrap();
    assert_eq!(ctx.sync(), Ok(()));
    assert!(view.binding().is_ok());
    // SAFETY: none for the read, which is meant to fault. The kernel writes inside `out` only, and
    // this process does nothing else on the device.
    unsafe {
        read_far_outside::launch_unchecked(
            ctx.client(),
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(64),
            BufferArg::from_raw_parts(src.clone(), 64),
            BufferArg::from_raw_parts(out, 64),
            1000,
        );
    }
    let failure = ctx.sync().unwrap_err();
    // CUDA_ERROR_ILLEGAL_ADDRESS, so it is this fault and not another failure.
    let illegal_address =
        |error: &Error| matches!(error, Error::RuntimeFailure(why) if why.contains("status 700"));
    assert!(illegal_address(&failure), "{failure:?}");
    assert_eq!(ctx.sync(), Err(failure.clone()));
    assert_eq!(view.binding().unwrap_err(), failure);
    // The device is lost and not only the stream, so a new context on another thread, which has a
    // stream of its own, does not help.
    let client = ctx.client().clone();
    let fresh = std::thread::spawn(|| Context::from_cubecl(client).sync());
    let fresh = fresh.join().unwrap().unwrap_err();
    assert!(illegal_address(&fresh), "{fresh:?}");
}

/// Write the length of the buffer to one element per unit, whatever that length is.
#[cube(launch, launch_unchecked)]
fn write_length(out: &mut [u32]) {
    out[ABSOLUTE_POS] = out.len() as u32;
}

/// Bind the first 16 of 64 elements with a shortened handle, launch 64 units, and return all
/// elements.
fn written_through_a_shortened_handle(ctx: &Context, checked: bool) -> Vec<u32> {
    let mut handle = ctx.client().create_from_slice(u32::as_bytes(&[7; 64]));
    let id = AllocationId::new();
    // SAFETY: a root handle of `ctx` with 64 initialised elements that only this test uses.
    let root = unsafe { BufferViewMut::<u32>::from_handle(ctx, &mut handle, id, 64, 64) };
    let mut root = root.unwrap();
    let mut view = root.slice_mut(0..16).unwrap();
    let binding = view.binding_mut().unwrap();
    let short = binding.kernel_handle();
    assert_eq!(short.size_in_used(), 16 * 4);
    let (count, dim) = (CubeCount::Static(1, 1, 1), CubeDim::new_1d(64));
    // SAFETY: the contract of a launch is broken on purpose, because the 64 units write past the 16
    // elements of the argument. The test relies on CubeCL 0.11.4 indexing the allocation itself,
    // and all 64 elements are inside it.
    unsafe {
        let out = BufferArg::from_raw_parts(short, binding.binding_len());
        if checked {
            write_length::launch(ctx.client(), count, dim, out);
        } else {
            write_length::launch_unchecked(ctx.client(), count, dim, out);
        }
    }
    ctx.sync().unwrap();
    let bytes = read_bits(ctx, &handle);
    let (elements, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty());
    elements.iter().copied().map(u32::from_ne_bytes).collect()
}

/// Not a wish, but what CubeCL 0.11.4 does: a kernel sees the shortened length, but nothing stops
/// it from writing past that, not even in a checked launch.
#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn a_shortened_handle_does_not_stop_a_kernel() {
    let _gpu = exclusive_gpu();
    let ctx = Context::from_cubecl(gpu_client());
    for checked in [true, false] {
        assert_eq!(
            written_through_a_shortened_handle(&ctx, checked),
            [16; 64],
            "checked launch: {checked}. If an update of CubeCL changed this, correct the docs of \
             `BufferBinding` and this test"
        );
    }
}
