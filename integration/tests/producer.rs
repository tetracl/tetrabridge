//! The producer, the exchange with reference consumers, and the allocation check, without Tetraleaf.

use cubecl::prelude::*;
use cubecl::server::Handle;
use tetrabridge::{BufferView, BufferViewMut, Context, Error, validate_pair};
use tetrabridge_integration::allocations::{Allocated, allocated_during};
use tetrabridge_integration::device::{exclusive_gpu, gpu_client};
use tetrabridge_integration::producer::{Buffer, Element, GUARD, lend};
use tetrabridge_integration::round_trip_with;

const LENGTHS: [usize; 6] = [0, 1, 15, 16, 17, 101];
/// A length at which a copy of the data is far larger than any buffer CubeCL could need itself.
const LARGE: usize = 1 << 16;

/// Run `$check::<T>($args)` for each test type of the device.
macro_rules! for_each_type {
    ($check:ident($($arg:expr),*)) => {
        $check::<f32>($($arg),*);
        $check::<u32>($($arg),*);
        #[cfg(feature = "cuda")]
        $check::<f64>($($arg),*);
    };
}

/// `dst[i] = src[len - 1 - i]`, each counted from its offset.
#[cube(launch)]
fn reverse_range<N: Numeric>(src: &[N], dst: &mut [N], src_offset: u32, dst_offset: u32, len: u32) {
    if ABSOLUTE_POS < len as usize {
        let from = src_offset as usize + len as usize - 1 - ABSOLUTE_POS;
        dst[dst_offset as usize + ABSOLUTE_POS] = src[from];
    }
}

/// `dst[i] = src[i]`, each counted from its offset.
#[cube(launch)]
fn copy_range<N: Numeric>(src: &[N], dst: &mut [N], src_offset: u32, dst_offset: u32, len: u32) {
    if ABSOLUTE_POS < len as usize {
        dst[dst_offset as usize + ABSOLUTE_POS] = src[src_offset as usize + ABSOLUTE_POS];
    }
}

fn launch_size(len: u32) -> (CubeCount, CubeDim) {
    (
        CubeCount::Static(len.div_ceil(64), 1, 1),
        CubeDim::new_1d(64),
    )
}

/// A consumer that reverses straight into the borrowed output and does not wait.
fn reverse_in_place<T: Element>(
    ctx: &Context,
    src: BufferView<'_, T>,
    mut dst: BufferViewMut<'_, T>,
) -> Result<(), Error> {
    validate_pair(ctx, &src, &dst)?;
    let (src, dst) = (src.binding()?, dst.binding_mut()?);
    assert_eq!(src.len(), dst.len());
    if dst.is_empty() {
        return Ok(());
    }
    let len = u32::try_from(dst.len()).unwrap();
    let (count, dim) = launch_size(len);
    // SAFETY: both handles are live and as long as their bindings, and the kernel stays inside the
    // ranges that `validate_pair` has accepted.
    let (src_arg, dst_arg) = unsafe {
        (
            BufferArg::from_raw_parts(src.kernel_handle(), src.binding_len()),
            BufferArg::from_raw_parts(dst.kernel_handle(), dst.binding_len()),
        )
    };
    let (from, to) = (src.offset_as()?, dst.offset_as()?);
    reverse_range::launch::<T>(ctx.client(), count, dim, src_arg, dst_arg, from, to, len);
    Ok(())
}

/// A consumer with the same result, but through a buffer of its own, which it returns.
fn reverse_through_a_copy<T: Element>(
    ctx: &Context,
    src: BufferView<'_, T>,
    mut dst: BufferViewMut<'_, T>,
) -> Result<Handle, Error> {
    validate_pair(ctx, &src, &dst)?;
    let (src, dst) = (src.binding()?, dst.binding_mut()?);
    let len = u32::try_from(dst.len()).unwrap();
    let copy = ctx.client().empty(src.len() * T::BYTE_SIZE);
    // SAFETY: as in `reverse_in_place`, and `copy` has `len` elements. The first kernel writes them
    // before the second reads them, because both run on the one ordered stream of `ctx`.
    unsafe {
        let (count, dim) = launch_size(len);
        copy_range::launch::<T>(
            ctx.client(),
            count,
            dim,
            BufferArg::from_raw_parts(src.kernel_handle(), src.binding_len()),
            BufferArg::from_raw_parts(copy.clone(), src.len()),
            src.offset_as()?,
            0,
            len,
        );
        let (count, dim) = launch_size(len);
        reverse_range::launch::<T>(
            ctx.client(),
            count,
            dim,
            BufferArg::from_raw_parts(copy.clone(), src.len()),
            BufferArg::from_raw_parts(dst.kernel_handle(), dst.binding_len()),
            0,
            dst.offset_as()?,
            len,
        );
    }
    Ok(copy)
}

/// Run `check` on a thread of its own, whose CubeCL stream has memory pools of its own.
fn on_a_fresh_stream(check: impl FnOnce(&Context) + Send) {
    std::thread::scope(|scope| {
        let check = scope.spawn(|| check(&Context::from_cubecl(gpu_client())));
        if let Err(panic) = check.join() {
            std::panic::resume_unwind(panic);
        }
    });
}

/// Check that `outcome` is the runtime failure that says `why`, and not another one.
#[track_caller]
fn assert_fails_with<R: std::fmt::Debug>(outcome: Result<R, Error>, why: &str) {
    assert!(
        matches!(&outcome, Err(Error::RuntimeFailure(message)) if message.contains(why)),
        "{outcome:?} instead of: {why}"
    );
}

fn bits_of<T: Element>(values: &[i64]) -> Vec<u8> {
    let values: Vec<T> = values.iter().map(|&v| T::from_int(v)).collect();
    T::as_bytes(&values).to_vec()
}

fn check_kernels<T: Element>(ctx: &Context) {
    for len in LENGTHS {
        let (start, end) = (3, 3 + len);
        for capacity in [end + 1, (end + 1).next_multiple_of(16)] {
            let mut buffer = Buffer::<T>::guarded(ctx, end, capacity).unwrap();
            let mut expected = vec![GUARD; capacity];
            assert_eq!(buffer.read_bits().unwrap(), bits_of::<T>(&expected));

            buffer.write_sequence(start..end).unwrap();
            for (i, value) in expected[start..end].iter_mut().enumerate() {
                *value = i as i64 + 1;
            }
            assert_eq!(buffer.read_bits().unwrap(), bits_of::<T>(&expected));

            buffer.double(start..end).unwrap();
            expected[start..end].iter_mut().for_each(|v| *v *= 2);
            assert_eq!(buffer.read_bits().unwrap(), bits_of::<T>(&expected));
        }
    }
}

#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn producer_kernels_write_exactly_their_range() {
    let _gpu = exclusive_gpu();
    let ctx = Context::from_cubecl(gpu_client());
    for_each_type!(check_kernels(&ctx));

    let mut buffer = Buffer::<u32>::guarded(&ctx, 17, 32).unwrap();
    let before = buffer.read_bits().unwrap();
    assert!(matches!(
        buffer.write_sequence(0..18),
        Err(Error::OutOfBounds { .. })
    ));
    assert_eq!(buffer.read_bits().unwrap(), before);
    assert!(Buffer::<u32>::guarded(&ctx, 17, 16).is_err());
}

#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn round_trip_finds_a_right_and_a_wrong_consumer() {
    fn check<T: Element>(ctx: &Context) {
        for n in LENGTHS.into_iter().chain([LARGE]) {
            round_trip_with::<T>(ctx, n, |src, dst| reverse_in_place(ctx, src, dst)).unwrap();
            if n > 0 {
                // Leaves the guards in place.
                assert_fails_with(round_trip_with::<T>(ctx, n, |_, _| Ok(())), "wrong values");
            }
            if n > 1 {
                // Leaves out the last element.
                let outcome = round_trip_with::<T>(ctx, n, |src, mut dst| {
                    reverse_in_place(ctx, src.slice(1..n)?, dst.slice_mut(0..n - 1)?)
                });
                assert_fails_with(outcome, "wrong values");
            }
        }
    }
    let _gpu = exclusive_gpu();
    let ctx = Context::from_cubecl(gpu_client());
    for_each_type!(check(&ctx));
}

/// `Context::sync` does not report such a kernel, so the producer has to ask for its buffers.
#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn producer_finds_a_kernel_that_failed_to_launch() {
    let _gpu = exclusive_gpu();
    let ctx = Context::from_cubecl(gpu_client());
    let src = Buffer::<u32>::guarded(&ctx, 16, 16).unwrap();
    let mut dst = Buffer::<u32>::guarded(&ctx, 16, 16).unwrap();
    let outcome = lend(&src, &mut dst, |src, mut dst| {
        let (src, dst) = (src.binding()?, dst.binding_mut()?);
        // SAFETY: as in `reverse_in_place`. No device has cubes of this size, so nothing runs.
        unsafe {
            reverse_range::launch::<u32>(
                ctx.client(),
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1 << 20),
                BufferArg::from_raw_parts(src.kernel_handle(), src.binding_len()),
                BufferArg::from_raw_parts(dst.kernel_handle(), dst.binding_len()),
                0,
                0,
                16,
            );
        }
        ctx.sync()
    });
    assert!(
        matches!(outcome, Err(Error::RuntimeFailure(_))),
        "{outcome:?}"
    );
    assert_eq!(ctx.sync(), Ok(()), "the context itself has not failed");
}

/// What the first call of `consumer` allocates. What it returns is kept until the count is taken.
fn allocated_by<T: Element, R: Send>(
    ctx: &Context,
    n: usize,
    consumer: impl FnOnce(BufferView<'_, T>, BufferViewMut<'_, T>) -> Result<R, Error> + Send,
) -> Allocated {
    let mut src = Buffer::<T>::guarded(ctx, n, n.max(1)).unwrap();
    let mut dst = Buffer::<T>::guarded(ctx, n, n.max(1)).unwrap();
    src.write_sequence(0..n).unwrap();
    let exchange = || {
        let mut kept = None;
        lend(&src, &mut dst, |src, dst| {
            kept = Some(consumer(src, dst)?);
            Ok(())
        })?;
        Ok::<_, Error>(kept)
    };
    let (kept, allocated) = allocated_during(ctx, exchange).unwrap();
    kept.unwrap();
    allocated
}

#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn a_consumer_that_copies_nothing_allocates_nothing() {
    fn check<T: Element>() {
        on_a_fresh_stream(|ctx| {
            for n in LENGTHS.into_iter().chain([LARGE]) {
                let allocated =
                    allocated_by::<T, _>(ctx, n, |src, dst| reverse_in_place(ctx, src, dst));
                let none = Allocated {
                    buffers: 0,
                    bytes: 0,
                };
                assert_eq!(allocated, none, "length {n}");
            }
        });
    }
    let _gpu = exclusive_gpu();
    for_each_type!(check());
}

/// The counter-test: a replacement buffer is found, whether the consumer keeps or drops it.
#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn a_replacement_buffer_is_found() {
    fn check<T: Element>() {
        for n in [1, 17, 101, LARGE] {
            for keep in [true, false] {
                on_a_fresh_stream(|ctx| {
                    let allocated = allocated_by::<T, _>(ctx, n, |src, dst| {
                        let copy = reverse_through_a_copy(ctx, src, dst)?;
                        Ok(keep.then_some(copy))
                    });
                    assert_eq!(allocated.buffers, 1, "length {n}, kept: {keep}");
                    assert!(allocated.bytes >= (n * T::BYTE_SIZE) as u64);
                });
            }
        }
    }
    let _gpu = exclusive_gpu();
    for_each_type!(check());
}

/// A dropped buffer stays in the pool, and the next measurement could miss its second use.
#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn a_pool_with_a_free_buffer_is_refused() {
    let _gpu = exclusive_gpu();
    on_a_fresh_stream(|ctx| {
        let allocate = || drop(ctx.client().empty(4096));
        let ((), allocated) = allocated_during(ctx, allocate).unwrap();
        assert_eq!(allocated.buffers, 1);
        assert_fails_with(allocated_during(ctx, allocate), "a free buffer");
    });
}

/// A task that empties the pool after itself is no way around the check.
#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn a_task_that_cleans_the_pool_is_refused() {
    let _gpu = exclusive_gpu();
    on_a_fresh_stream(|ctx| {
        let outcome = allocated_during(ctx, || {
            drop(ctx.client().empty(4096));
            ctx.client().memory_cleanup().unwrap();
        });
        assert_fails_with(outcome, "buffers were removed");
        // The pool has lost count for good.
        assert_fails_with(allocated_during(ctx, || ()), "buffers were removed");
    });
}

/// CubeCL reads its configuration once per process, so the test runs itself again in a directory
/// with a configuration of its own.
#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn a_disabled_pool_is_refused() {
    const CHILD: &str = "TETRABRIDGE_TEST_DISABLED_POOL";
    let _gpu = exclusive_gpu();
    if std::env::var_os(CHILD).is_some() {
        on_a_fresh_stream(|ctx| {
            assert_fails_with(allocated_during(ctx, || ()), "switched off");
        });
        return;
    }
    let directory = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("disabled_pool");
    std::fs::create_dir_all(&directory).unwrap();
    let config = "[memory]\npersistent_memory = \"disabled\"\n";
    std::fs::write(directory.join("cubecl.toml"), config).unwrap();
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "a_disabled_pool_is_refused"])
        .current_dir(directory)
        .env(CHILD, "1")
        .output()
        .unwrap();
    let output = String::from_utf8_lossy(&child.stdout);
    assert!(
        child.status.success() && output.contains("1 passed"),
        "{}\n{output}",
        child.status
    );
}
