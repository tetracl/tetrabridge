//! Acceptance tests of M2 (docs/plans/M2.md).

use std::process::Command;

use tetrabridge::Error;
use tetrabridge_integration::allocations::{Allocated, allocated_during};
use tetrabridge_integration::device::{exclusive_gpu, gpu_context};
use tetrabridge_integration::producer::{Buffer, Element, GUARD, lend};
use tetrabridge_integration::tetraleaf::{Adapter, DeviceElement};
use tetrabridge_integration::{LENGTHS, for_each_type, round_trip};

#[test]
fn m2_single_cubecl_runtime() {
    // Not offline: the crates of other targets may still have to be downloaded.
    let tree = Command::new(env!("CARGO"))
        .args(["tree", "--locked", "--all-features", "--target", "all"])
        .args(["--prefix", "none", "--format", "{p}", "--manifest-path"])
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
        .output()
        .expect("cargo tree failed to spawn");
    assert!(
        tree.status.success(),
        "{}",
        String::from_utf8_lossy(&tree.stderr)
    );
    let tree = String::from_utf8_lossy(&tree.stdout);
    // Version and source, without the mark of a repeated entry.
    let resolved = |name: &str| {
        let mut found: Vec<&str> = tree
            .lines()
            .filter(|line| line.split(' ').next() == Some(name))
            .map(|line| line.trim_end_matches(" (*)"))
            .collect();
        found.sort_unstable();
        found.dedup();
        found
    };
    for name in ["cubecl-runtime", "tetrabridge", "tetraleaf-kernels"] {
        let found = resolved(name);
        assert_eq!(found.len(), 1, "{name}: {found:?}");
    }
}

#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn m2_round_trip() {
    let _gpu = exclusive_gpu();
    let ctx = gpu_context();
    for n in LENGTHS {
        round_trip(&ctx, n).unwrap();
    }
}

#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn m2_guards_preserved() {
    fn check<T: Element + DeviceElement>() {
        let (offset, n) = (3, 17);
        // Another offset and other values around the input, so that a kernel that mixes up the two
        // ranges, or copies more than its own, leaves a wrong value.
        let input = 5;
        let ctx = gpu_context();
        let mut adapter = Adapter::attach(&ctx).unwrap();
        adapter.prepare_reverse(n).unwrap();
        for capacity in [input + n + 1, 32] {
            let (from, to) = (input..input + n, offset..offset + n);
            let mut src = Buffer::<T>::guarded(&ctx, capacity, capacity).unwrap();
            let mut dst = Buffer::<T>::guarded(&ctx, capacity, capacity).unwrap();
            src.write_sequence(0..capacity).unwrap();
            src.write_sequence(from.clone()).unwrap();
            // SAFETY: `Adapter::reverse` keeps to the rules of `lend`, see `round_trip`.
            unsafe {
                lend(&src, &mut dst, |src, mut dst| {
                    adapter.reverse(src.slice(from)?, dst.slice_mut(to.clone())?)
                })
            }
            .unwrap();

            let mut expected = vec![T::from_int(GUARD); capacity];
            for (i, value) in expected[to].iter_mut().enumerate() {
                *value = T::from_int((n - i) as i64);
            }
            assert_eq!(dst.read_bits().unwrap(), T::as_bytes(&expected));
        }
    }
    let _gpu = exclusive_gpu();
    for_each_type!(T => check::<T>());
}

#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn m2_foreign_context_launches_nothing() {
    fn check<T: Element + DeviceElement>() {
        let n = 17;
        let (own, foreign) = (gpu_context(), gpu_context());
        let mut adapter = Adapter::attach(&own).unwrap();
        adapter.prepare_reverse(n).unwrap();
        for (src_ctx, dst_ctx) in [(&foreign, &own), (&own, &foreign), (&foreign, &foreign)] {
            let mut src = Buffer::<T>::guarded(src_ctx, n, n).unwrap();
            let mut dst = Buffer::<T>::guarded(dst_ctx, n, n).unwrap();
            src.write_sequence(0..n).unwrap();
            let (before, bits) = (adapter.counters(), dst.read_bits().unwrap());
            // SAFETY: `Adapter::reverse` keeps to the rules of `lend`, see `round_trip`.
            let outcome = unsafe { lend(&src, &mut dst, |src, dst| adapter.reverse(src, dst)) };
            assert_eq!(outcome, Err(Error::WrongContext));
            assert_eq!(adapter.counters(), before);
            assert_eq!(dst.read_bits().unwrap(), bits);
        }
    }
    let _gpu = exclusive_gpu();
    for_each_type!(T => check::<T>());
}

#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn m2_no_replacement_buffers() {
    fn check<T: Element + DeviceElement>() {
        let ctx = gpu_context();
        let mut adapter = Adapter::attach(&ctx).unwrap();
        // Exactly zero, because Tetraleaf's gather takes slices and scalars only, and CubeCL needs no
        // buffer of its own for these, see `allocated_during`.
        for n in LENGTHS.into_iter().chain([1 << 16]) {
            adapter.prepare_reverse(n).unwrap();
            let mut src = Buffer::<T>::guarded(&ctx, n, n.max(1)).unwrap();
            let mut dst = Buffer::<T>::guarded(&ctx, n, n.max(1)).unwrap();
            src.write_sequence(0..n).unwrap();
            let before = adapter.counters();
            let (outcome, allocated) = allocated_during(&ctx, || {
                // SAFETY: `Adapter::reverse` keeps to the rules of `lend`, see `round_trip`.
                unsafe { lend(&src, &mut dst, |src, dst| adapter.reverse(src, dst)) }
            })
            .unwrap();
            outcome.unwrap();
            let none = Allocated {
                buffers: 0,
                bytes: 0,
            };
            assert_eq!(allocated, none, "length {n}");

            let after = adapter.counters();
            assert_eq!(after.launches - before.launches, u64::from(n > 0));
            assert_eq!(
                (after.uploads, after.downloads),
                (before.uploads, before.downloads)
            );
            // Read through the handle of the producer, so the kernel wrote the supplied allocation.
            let mut expected: Vec<T> = (0..n).map(|i| T::from_int((n - i) as i64)).collect();
            if n == 0 {
                expected.push(T::from_int(GUARD));
            }
            assert_eq!(dst.read_bits().unwrap(), T::as_bytes(&expected));
        }
    }
    let _gpu = exclusive_gpu();
    for_each_type!(T => check::<T>());
}
