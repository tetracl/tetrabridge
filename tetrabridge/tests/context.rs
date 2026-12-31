//! Host contract tests of `Context` and `AllocationId` (design section 4).

mod common;

use std::collections::HashSet;
use std::thread;

use common::{SyncOutcome, stub_client, stub_client_with_control};
use cubecl_environment::stream::StreamId;
use tetrabridge::{AllocationId, Context, Error};

#[test]
fn clones_share_the_identity_and_independent_contexts_do_not() {
    let client = stub_client();
    let ctx = Context::from_cubecl(client.clone());
    let clone = ctx.clone();
    let same_device = Context::from_cubecl(client);

    assert!(ctx.compatible_with(&ctx));
    assert!(ctx.compatible_with(&clone) && clone.compatible_with(&ctx));
    assert!(clone.clone().compatible_with(&ctx));
    assert_eq!(
        ctx.client().service_id(),
        same_device.client().service_id(),
        "both contexts are on one device"
    );
    assert!(!ctx.compatible_with(&same_device) && !same_device.compatible_with(&ctx));
}

#[test]
fn allocation_ids_are_unique_across_threads() {
    let ids: Vec<AllocationId> = thread::scope(|scope| {
        let workers: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    (0..1000)
                        .map(|_| AllocationId::new())
                        .collect::<Vec<AllocationId>>()
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| w.join().unwrap())
            .collect()
    });
    assert_eq!(ids.iter().collect::<HashSet<_>>().len(), 4000);
}

#[test]
fn sync_waits_on_the_submitting_stream_without_a_transfer() {
    let (client, control) = stub_client_with_control();
    let ctx = Context::from_cubecl(client);
    assert_eq!(ctx.sync(), Ok(()));
    assert_eq!(ctx.clone().sync(), Ok(()));
    let here = StreamId::current();
    assert_eq!(
        control.calls(ctx.client()),
        [("sync", here), ("sync", here)]
    );
}

#[test]
fn sync_returns_only_after_the_completion() {
    let (client, control) = stub_client_with_control();
    let ctx = Context::from_cubecl(client);
    control.next_sync(SyncOutcome::CompleteLater);
    assert_eq!(ctx.sync(), Ok(()));
    assert!(control.completed_later());
}

#[test]
fn sync_from_another_thread_is_refused_and_does_not_poison() {
    let (client, control) = stub_client_with_control();
    let ctx = Context::from_cubecl(client);
    let elsewhere = thread::scope(|scope| scope.spawn(|| ctx.sync()).join().unwrap());
    assert!(
        matches!(&elsewhere, Err(Error::RuntimeFailure(reason)) if reason.contains("thread")),
        "got {elsewhere:?}"
    );
    assert_eq!(
        control.calls(ctx.client()),
        [],
        "no other stream was synchronised"
    );
    assert_eq!(ctx.sync(), Ok(()));
}

fn check_failed_sync_is_sticky(outcome: SyncOutcome, message: &str) {
    let (client, control) = stub_client_with_control();
    let ctx = Context::from_cubecl(client.clone());
    let earlier_clone = ctx.clone();
    control.next_sync(outcome);

    let first = ctx.sync().unwrap_err();
    assert!(
        matches!(&first, Error::RuntimeFailure(reason) if reason.contains(message)),
        "got {first:?}"
    );
    // The stub would complete now, but that says nothing about the work that failed.
    assert_eq!(ctx.sync(), Err(first.clone()));
    assert_eq!(earlier_clone.sync(), Err(first.clone()));
    assert_eq!(ctx.clone().sync(), Err(first.clone()));
    // On another thread too, the failure is reported and not the thread.
    let elsewhere = thread::scope(|scope| scope.spawn(|| ctx.sync()).join().unwrap());
    assert_eq!(elsewhere, Err(first));
    assert_eq!(control.calls(ctx.client()).len(), 1);

    // The owner starts again with a new context, which is not compatible with the failed one.
    let fresh = Context::from_cubecl(client);
    assert!(!fresh.compatible_with(&ctx));
    assert_eq!(fresh.sync(), Ok(()));
}

#[test]
fn failed_sync_blocks_reuse_in_every_clone() {
    check_failed_sync_is_sticky(SyncOutcome::Fail, "stub device lost");
}

#[test]
fn panicking_sync_is_an_error_and_blocks_reuse() {
    check_failed_sync_is_sticky(SyncOutcome::Panic, "stub server panicked");
}
