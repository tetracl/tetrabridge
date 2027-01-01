//! Host contract tests of `validate_pair` (design section 5).

mod common;

use std::ops::Range;

use common::{SyncOutcome, stub_client, stub_client_with_control};
use cubecl::bytes::Bytes;
use cubecl_environment::stream::StreamId;
use tetrabridge::{AllocationId, BufferView, BufferViewMut, Context, Error, validate_pair};

/// Check a pair of ranges of two shared handles, with one or two allocation IDs.
fn check(src: Range<usize>, dst: Range<usize>, same_allocation: bool) -> Result<(), Error> {
    let (client, control) = stub_client_with_control();
    let ctx = Context::from_cubecl(client);
    let handle = ctx.client().empty(32 * 4);
    let mut other = if same_allocation {
        handle.clone()
    } else {
        ctx.client().empty(32 * 4)
    };
    let src_id = AllocationId::new();
    let dst_id = if same_allocation {
        src_id
    } else {
        AllocationId::new()
    };
    // SAFETY: the stub server has no memory and runs no kernel, so nothing is ever accessed.
    let (src_root, mut dst_root) = unsafe {
        (
            BufferView::<f32>::from_handle(&ctx, &handle, src_id, 32, 32).unwrap(),
            BufferViewMut::<f32>::from_handle(&ctx, &mut other, dst_id, 32, 32).unwrap(),
        )
    };
    let result = validate_pair(
        &ctx,
        &src_root.slice(src).unwrap(),
        &dst_root.slice_mut(dst).unwrap(),
    );
    assert_eq!(
        control.calls(ctx.client()),
        [],
        "validation reached the server"
    );
    result
}

/// The other tests rely on this to see work that validation would submit.
#[test]
fn queued_work_is_recorded_by_the_stub() {
    let (client, control) = stub_client_with_control();
    let handle = client.empty(16);
    client.write(&handle, Bytes::from_bytes_vec(vec![0; 16]));
    let calls = control.calls(&client);
    assert_eq!(calls.iter().map(|c| c.0).collect::<Vec<_>>(), ["write"]);
}

#[test]
fn overlaps_within_one_allocation_conflict() {
    for (src, dst) in [
        (0..16, 0..16),
        (0..16, 15..17),
        (15..17, 0..16),
        (0..32, 7..8),
        (7..8, 0..32),
    ] {
        assert_eq!(
            check(src.clone(), dst.clone(), true),
            Err(Error::ConflictingAccess),
            "{src:?} and {dst:?}"
        );
    }
}

#[test]
fn adjacent_and_disjoint_ranges_do_not_conflict() {
    for (src, dst) in [(0..16, 16..32), (16..32, 0..16), (0..3, 20..32)] {
        assert_eq!(
            check(src.clone(), dst.clone(), true),
            Ok(()),
            "{src:?} and {dst:?}"
        );
    }
}

#[test]
fn empty_ranges_do_not_conflict() {
    for (src, dst) in [(5..5, 0..32), (0..32, 5..5), (5..5, 5..5), (32..32, 0..32)] {
        assert_eq!(
            check(src.clone(), dst.clone(), true),
            Ok(()),
            "{src:?} and {dst:?}"
        );
    }
}

#[test]
fn distinct_allocations_do_not_conflict_at_equal_offsets() {
    assert_eq!(check(0..32, 0..32, false), Ok(()));
}

/// Validate views of two contexts against a third one.
fn check_contexts(ctx: &Context, src_ctx: &Context, dst_ctx: &Context) -> Result<(), Error> {
    let src = src_ctx.client().empty(64);
    let mut dst = dst_ctx.client().empty(64);
    // SAFETY: the stub server has no memory and runs no kernel, so nothing is ever accessed.
    let (src, dst) = unsafe {
        (
            BufferView::<u32>::from_handle(src_ctx, &src, AllocationId::new(), 16, 16).unwrap(),
            BufferViewMut::<u32>::from_handle(dst_ctx, &mut dst, AllocationId::new(), 16, 16)
                .unwrap(),
        )
    };
    validate_pair(ctx, &src, &dst)
}

#[test]
fn every_party_must_share_the_context() {
    let client = stub_client();
    let ctx = Context::from_cubecl(client.clone());
    let clone = ctx.clone();
    // On the same device, so only the identity tells them apart.
    let foreign = Context::from_cubecl(client);

    assert_eq!(check_contexts(&ctx, &clone, &ctx), Ok(()));
    assert_eq!(
        check_contexts(&ctx, &foreign, &ctx),
        Err(Error::WrongContext)
    );
    assert_eq!(
        check_contexts(&ctx, &ctx, &foreign),
        Err(Error::WrongContext)
    );
    assert_eq!(
        check_contexts(&foreign, &ctx, &ctx),
        Err(Error::WrongContext)
    );
}

#[test]
fn a_foreign_context_is_reported_before_a_conflict() {
    let client = stub_client();
    let ctx = Context::from_cubecl(client.clone());
    let foreign = Context::from_cubecl(client);
    let handle = ctx.client().empty(64);
    let mut alias = handle.clone();
    let id = AllocationId::new();
    // SAFETY: the stub server has no memory and runs no kernel, so nothing is ever accessed.
    let (src, dst) = unsafe {
        (
            BufferView::<f64>::from_handle(&foreign, &handle, id, 8, 8).unwrap(),
            BufferViewMut::<f64>::from_handle(&ctx, &mut alias, id, 8, 8).unwrap(),
        )
    };
    assert_eq!(validate_pair(&ctx, &src, &dst), Err(Error::WrongContext));
}

#[test]
fn a_failed_context_is_refused_before_a_conflict() {
    let (client, control) = stub_client_with_control();
    let ctx = Context::from_cubecl(client);
    let handle = ctx.client().empty(64);
    let mut alias = handle.clone();
    let id = AllocationId::new();
    // SAFETY: the stub server has no memory and runs no kernel, so nothing is ever accessed.
    let (src, mut dst) = unsafe {
        (
            BufferView::<f32>::from_handle(&ctx, &handle, id, 16, 16).unwrap(),
            BufferViewMut::<f32>::from_handle(&ctx, &mut alias, id, 16, 16).unwrap(),
        )
    };
    let low = src.slice(0..8).unwrap();
    assert_eq!(
        validate_pair(&ctx, &low, &dst.slice_mut(8..16).unwrap()),
        Ok(())
    );
    control.next_sync(SyncOutcome::Fail);
    let failure = ctx.sync().unwrap_err();
    assert_eq!(
        validate_pair(&ctx, &low, &dst.slice_mut(8..16).unwrap()),
        Err(failure.clone())
    );
    assert_eq!(validate_pair(&ctx, &src, &dst), Err(failure));
    // A foreign context comes first, also when the given one has failed.
    let foreign = Context::from_cubecl(ctx.client().clone());
    assert_eq!(
        validate_pair(&foreign, &src, &dst),
        Err(Error::WrongContext)
    );
    // SAFETY: as above.
    let other = unsafe { BufferView::<f32>::from_handle(&foreign, &handle, id, 16, 16) }.unwrap();
    assert_eq!(validate_pair(&ctx, &other, &dst), Err(Error::WrongContext));
}

#[test]
fn a_pair_is_refused_on_another_thread() {
    let ctx = Context::from_cubecl(stub_client());
    let foreign = Context::from_cubecl(ctx.client().clone());
    let handle = ctx.client().empty(64);
    let mut alias = handle.clone();
    let id = AllocationId::new();
    // SAFETY: the stub server has no memory and runs no kernel, so nothing is ever accessed.
    let (src, mut dst) = unsafe {
        (
            BufferView::<f32>::from_handle(&ctx, &handle, id, 16, 16).unwrap(),
            BufferViewMut::<f32>::from_handle(&ctx, &mut alias, id, 16, 16).unwrap(),
        )
    };
    let low = src.slice(0..8).unwrap();
    let high = dst.slice_mut(8..16).unwrap();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            assert_eq!(validate_pair(&ctx, &low, &high), Err(Error::WrongThread));
            // The thread is reported before a conflict, a foreign context before the thread.
            assert_eq!(validate_pair(&ctx, &src, &high), Err(Error::WrongThread));
            assert_eq!(
                validate_pair(&foreign, &low, &high),
                Err(Error::WrongContext)
            );
        });
    });
    assert_eq!(validate_pair(&ctx, &low, &high), Ok(()));
}

#[test]
fn a_pair_is_refused_on_another_stream() {
    let (client, control) = stub_client_with_control();
    let ctx = Context::from_cubecl(client);
    let foreign = Context::from_cubecl(ctx.client().clone());
    let handle = ctx.client().empty(64);
    let mut alias = handle.clone();
    let id = AllocationId::new();
    // SAFETY: the stub server has no memory and runs no kernel, so nothing is ever accessed.
    let (src, mut dst) = unsafe {
        (
            BufferView::<f32>::from_handle(&ctx, &handle, id, 16, 16).unwrap(),
            BufferViewMut::<f32>::from_handle(&ctx, &mut alias, id, 16, 16).unwrap(),
        )
    };
    let low = src.slice(0..8).unwrap();
    let high = dst.slice_mut(8..16).unwrap();
    StreamId::allocate().executes(|| {
        assert_eq!(validate_pair(&ctx, &low, &high), Err(Error::WrongStream));
        // The stream is reported before a conflict, a foreign context before the stream.
        assert_eq!(validate_pair(&ctx, &src, &high), Err(Error::WrongStream));
        assert_eq!(
            validate_pair(&foreign, &low, &high),
            Err(Error::WrongContext)
        );
    });
    assert_eq!(control.calls(ctx.client()), []);
    assert_eq!(validate_pair(&ctx, &low, &high), Ok(()));
}
