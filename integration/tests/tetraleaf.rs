//! Refusals of the adapter itself. Those of Tetraleaf are tested in `accept_m2.rs` and in Tetraleaf.

use tetrabridge::{Context, Error};
use tetrabridge_integration::device::{exclusive_gpu, gpu_client};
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
    let ctx = Context::from_cubecl(gpu_client());
    let mut adapter = Adapter::attach(&ctx).unwrap();
    for (prepared, input, output) in [(17, 20, 17), (17, 16, 17), (17, 17, 16), (0, 3, 0)] {
        adapter.prepare_reverse(prepared).unwrap();
        let src = Buffer::<f32>::guarded(&ctx, input, 32).unwrap();
        let mut dst = Buffer::<f32>::guarded(&ctx, output, 32).unwrap();
        let (before, bits) = (adapter.counters(), dst.read_bits().unwrap());
        let outcome = lend(&src, &mut dst, |src, dst| adapter.reverse(src, dst));
        assert!(
            matches!(outcome, Err(Error::UnsupportedBinding(_))),
            "{prepared} prepared, {input} to {output}: {outcome:?}"
        );
        assert_eq!(adapter.counters(), before);
        assert_eq!(dst.read_bits().unwrap(), bits);
    }
}
