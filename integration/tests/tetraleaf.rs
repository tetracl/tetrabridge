//! Exchanges that are refused with zero launches, besides the foreign context of `accept_m2.rs`
//! (design section 6).

use cubecl::prelude::CubeElement;
use cubecl::server::Handle;
use tetrabridge::{AllocationId, BufferView, BufferViewMut, Error};
use tetrabridge_integration::device::{exclusive_gpu, gpu_context};
use tetrabridge_integration::producer::{Buffer, lend};
use tetrabridge_integration::tetraleaf::Adapter;

/// Tetraleaf itself accepts an input that is too long, and would reverse its first elements only.
#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn views_of_another_length_launch_nothing() {
    let _gpu = exclusive_gpu();
    let ctx = gpu_context();
    let mut adapter = Adapter::attach(&ctx).unwrap();
    // The first view that does not fit is reported, the input before the output.
    for (prepared, input, output, actual) in [
        (17, 20, 17, 20),
        (17, 16, 17, 16),
        (17, 17, 16, 16),
        (17, 17, 20, 20),
        (17, 16, 20, 16),
        (0, 3, 0, 3),
    ] {
        adapter.prepare_reverse(prepared).unwrap();
        let src = Buffer::<f32>::guarded(&ctx, input, 32).unwrap();
        let mut dst = Buffer::<f32>::guarded(&ctx, output, 32).unwrap();
        let (before, bits) = (adapter.counters(), dst.read_bits().unwrap());
        // SAFETY: `Adapter::reverse` keeps to the rules of `lend`, see `round_trip`.
        let outcome = unsafe { lend(&src, &mut dst, |src, dst| adapter.reverse(src, dst)) };
        let expected = prepared;
        assert_eq!(
            outcome,
            Err(Error::WrongLength { expected, actual }),
            "{prepared} prepared, {input} to {output}"
        );
        assert_eq!(adapter.counters(), before);
        assert_eq!(dst.read_bits().unwrap(), bits);
    }
}

/// The same range, and one shared element at either end.
#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn overlapping_ranges_launch_nothing() {
    let _gpu = exclusive_gpu();
    let ctx = gpu_context();
    let (n, capacity) = (17, 64);
    let mut adapter = Adapter::attach(&ctx).unwrap();
    adapter.prepare_reverse(n).unwrap();
    let values: Vec<u32> = (0..capacity as u32).collect();
    let handle = ctx.client().create_from_slice(u32::as_bytes(&values));
    let (id, before) = (AllocationId::new(), adapter.counters());
    for start in [n, 1, 2 * n - 1] {
        let mut alias = handle.clone();
        // SAFETY: two handles of one live allocation of `ctx`, under one ID. Nothing is pending on
        // it, and the exchange has to be refused before it accesses an element.
        let outcome = unsafe {
            let src = BufferView::<u32>::from_handle(&ctx, &handle, id, capacity, capacity);
            let dst = BufferViewMut::from_handle(&ctx, &mut alias, id, capacity, capacity);
            adapter.reverse(
                src.unwrap().slice(n..2 * n).unwrap(),
                dst.unwrap().slice_mut(start..start + n).unwrap(),
            )
        };
        assert_eq!(outcome, Err(Error::ConflictingAccess), "output at {start}");
        assert_eq!(adapter.counters(), before);
    }
    let bits = ctx.client().read_one(handle).unwrap();
    assert_eq!(&bits[..], u32::as_bytes(&values));
}

/// Ranges past the 32-bit indices of a kernel, as input and as output.
#[test]
#[cfg_attr(
    not(any(feature = "metal", feature = "cuda")),
    ignore = "needs a GPU: enable the feature metal or cuda"
)]
fn overflowing_ranges_launch_nothing() {
    let _gpu = exclusive_gpu();
    let ctx = gpu_context();
    let n = 17;
    let mut adapter = Adapter::attach(&ctx).unwrap();
    assert_eq!(adapter.prepare_reverse(1 << 31), Err(Error::Overflow));
    adapter.prepare_reverse(n).unwrap();
    let values = vec![777_u32; n];
    let mut small = ctx.client().create_from_slice(u32::as_bytes(&values));
    // An offset that becomes 0 if it is narrowed without a check.
    let offset = 1 << 32;
    let capacity = offset + n;
    // States a size without having memory.
    let (service, stream) = (ctx.client().service_id(), small.stream);
    let mut huge = Handle::new(service, stream, 4 * capacity as u64);
    let (small_id, huge_id) = (AllocationId::new(), AllocationId::new());
    let before = adapter.counters();
    // SAFETY: both handles are of `ctx`, each with its own ID, and nothing is pending on them.
    // `huge` breaks the rule of a live allocation on purpose. The exchanges have to be refused
    // before they access an element.
    let outcomes = unsafe {
        let src = BufferView::<u32>::from_handle(&ctx, &huge, huge_id, capacity, capacity);
        let dst = BufferViewMut::from_handle(&ctx, &mut small, small_id, n, n);
        let input = adapter.reverse(src.unwrap().slice(offset..capacity).unwrap(), dst.unwrap());
        let src = BufferView::<u32>::from_handle(&ctx, &small, small_id, n, n);
        let dst = BufferViewMut::from_handle(&ctx, &mut huge, huge_id, capacity, capacity);
        let mut dst = dst.unwrap();
        let output = adapter.reverse(src.unwrap(), dst.slice_mut(offset..capacity).unwrap());
        [input, output]
    };
    assert_eq!(outcomes, [Err(Error::Overflow), Err(Error::Overflow)]);
    assert_eq!(adapter.counters(), before);
    let bits = ctx.client().read_one(small).unwrap();
    assert_eq!(&bits[..], u32::as_bytes(&values));
}
