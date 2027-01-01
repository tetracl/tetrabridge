//! No participant of the exchange stages data through the host (design section 6, ADR-0002).

use cubecl::prelude::*;
use tetrabridge::Error;
use tetrabridge_integration::counting::{Counts, counted_during};
use tetrabridge_integration::device::{counting_gpu_context, exclusive_gpu, gpu_context};
use tetrabridge_integration::producer::{Buffer, Element, GUARD, lend};
use tetrabridge_integration::tetraleaf::{Adapter, DeviceElement};
use tetrabridge_integration::{LENGTHS, for_each_type};

#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn exchange_transfers_nothing() {
    fn check<T: Element + DeviceElement>() {
        let ctx = counting_gpu_context();
        let mut adapter = Adapter::attach(&ctx).unwrap();
        let mut arguments = Vec::new();
        for n in LENGTHS.into_iter().chain([1 << 16]) {
            adapter.prepare_reverse(n).unwrap();
            let mut src = Buffer::<T>::guarded(&ctx, n, n.max(1)).unwrap();
            let mut dst = Buffer::<T>::guarded(&ctx, n, n.max(1)).unwrap();
            let (outcome, counts) = counted_during(&ctx, || {
                src.write_sequence(0..n)?;
                // SAFETY: `Adapter::reverse` keeps to the rules of `lend`, see `round_trip`.
                unsafe { lend(&src, &mut dst, |src, dst| adapter.reverse(src, dst)) }?;
                dst.double(0..n)
            })
            .unwrap();
            outcome.unwrap();
            let largest_arguments = counts.largest_arguments;
            let expected = Counts {
                launches: if n > 0 { 3 } else { 0 },
                largest_arguments,
                ..Counts::default()
            };
            assert_eq!(counts, expected, "length {n}");
            if n > 0 {
                arguments.push(largest_arguments);
            }
            let mut expected: Vec<T> = (0..n).map(|i| T::from_int(2 * (n - i) as i64)).collect();
            if n == 0 {
                expected.push(T::from_int(GUARD));
            }
            assert_eq!(dst.read_bits().unwrap(), T::as_bytes(&expected));
        }
        // Data that a launch carried itself would grow with the length.
        assert!(arguments[0] > 0, "{arguments:?}");
        assert!(
            arguments.iter().all(|&a| a == arguments[0]),
            "{arguments:?}"
        );

        // The same counts find a consumer that copies through the host.
        let n = 17;
        let mut src = Buffer::<T>::guarded(&ctx, n, n).unwrap();
        let mut dst = Buffer::<T>::guarded(&ctx, n, n).unwrap();
        src.write_sequence(0..n).unwrap();
        let (outcome, counts) = counted_during(&ctx, || {
            // SAFETY: both transfers are submitted here through the context of the views, stay
            // inside them, and keep no handle.
            unsafe {
                lend(&src, &mut dst, |src, mut dst| {
                    let client = ctx.client();
                    let values = client.read_one(src.binding()?.kernel_handle());
                    let values = values.map_err(|err| Error::RuntimeFailure(err.to_string()))?;
                    client.write(&dst.binding_mut()?.kernel_handle(), values);
                    Ok(())
                })
            }
        })
        .unwrap();
        outcome.unwrap();
        let staged = Counts {
            reads: 1,
            writes: 1,
            ..Counts::default()
        };
        assert_eq!(counts, staged);
        assert_eq!(dst.read_bits().unwrap(), src.read_bits().unwrap());
    }
    let _gpu = exclusive_gpu();
    for_each_type!(T => check::<T>());
}

/// On CUDA such a launch reads the count back, which is no read of a client.
#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn a_dynamic_launch_is_counted() {
    let _gpu = exclusive_gpu();
    let ctx = counting_gpu_context();
    let client = ctx.client();
    let cubes = client.create_from_slice(u32::as_bytes(&[1, 1, 1]));
    let out = client.empty(4 * 16);
    let (_, counts) = counted_during(&ctx, || {
        // SAFETY: the allocation has the 16 elements that the 16 units write.
        let arg = unsafe { BufferArg::from_raw_parts(out.clone(), 16) };
        let count = CubeCount::Dynamic(cubes.binding());
        set::launch(client, count, CubeDim::new_1d(16), arg);
    })
    .unwrap();
    assert_eq!((counts.launches, counts.dynamic_launches), (1, 1));
    assert_eq!((counts.reads, counts.writes), (0, 0));
    let values = client.read_one(out).unwrap();
    assert_eq!(&values[..], u32::as_bytes(&[7; 16]));
}

#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn a_server_that_does_not_count_is_refused() {
    let _gpu = exclusive_gpu();
    let counted = counted_during(&gpu_context(), || ());
    assert!(matches!(counted, Err(Error::RuntimeFailure(_))));
}

#[cube(launch)]
fn set(out: &mut [u32]) {
    out[ABSOLUTE_POS] = 7;
}
