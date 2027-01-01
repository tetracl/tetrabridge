//! Host contract tests of `Context` and `AllocationId` (design section 4).

mod common;

use std::collections::HashSet;
use std::sync::mpsc;
use std::thread;

use common::{SyncOutcome, stub_client, stub_client_with_control};
use cubecl::client::Client;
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
    assert_eq!(elsewhere, Err(Error::WrongThread));
    assert_eq!(
        control.calls(ctx.client()),
        [],
        "no other stream was synchronised"
    );
    assert_eq!(ctx.sync(), Ok(()));
}

#[test]
fn sync_on_another_stream_is_refused_and_does_not_poison() {
    let (client, control) = stub_client_with_control();
    let ctx = Context::from_cubecl(client);
    let elsewhere = StreamId::allocate().executes(|| ctx.sync());
    assert_eq!(elsewhere, Err(Error::WrongStream));
    assert_eq!(
        control.calls(ctx.client()),
        [],
        "no other stream was synchronised"
    );
    assert_eq!(ctx.sync(), Ok(()));

    // On another thread the stream is another one too, and the thread is reported.
    let thread = thread::scope(|scope| scope.spawn(|| ctx.sync()).join().unwrap());
    assert_eq!(thread, Err(Error::WrongThread));

    // A failed completion is reported before the stream.
    control.next_sync(SyncOutcome::Fail);
    let failure = ctx.sync().unwrap_err();
    let elsewhere = StreamId::allocate().executes(|| ctx.sync());
    assert_eq!(elsewhere, Err(failure));
}

#[test]
fn a_context_made_in_an_override_belongs_to_that_stream() {
    let (client, control) = stub_client_with_control();
    let stream = StreamId::allocate();
    let ctx = stream.executes(|| Context::from_cubecl(client));
    assert_eq!(ctx.sync(), Err(Error::WrongStream));
    assert_eq!(stream.executes(|| ctx.sync()), Ok(()));
    assert_eq!(control.calls(ctx.client()), [("sync", stream)]);
}

/// A clone of `client` that submits to `stream` from every thread.
fn fixed_to(client: &Client, stream: StreamId) -> Client {
    let mut clone = client.clone();
    // SAFETY: the stub server has no memory and runs no kernel, so nothing is ever accessed.
    unsafe { clone.set_stream(stream) };
    clone
}

/// What an adapter does to submit from other threads: its clone of the client keeps to the stream
/// of a handle that the client of the context made.
fn check_adapter_on_another_thread(
    ctx: &Context,
    stream: StreamId,
) -> [(&'static str, StreamId); 3] {
    assert_eq!(ctx.sync(), Ok(()));
    let handle = ctx.client().empty(4);
    assert_eq!(handle.stream, stream);
    let clone = fixed_to(ctx.client(), handle.stream);
    // Channels and no barriers: if one side panics, the other one does not wait for ever.
    let (submitted, wait_submitted) = mpsc::channel();
    let (synchronised, wait_synchronised) = mpsc::channel::<()>();
    thread::scope(|scope| {
        scope.spawn(move || {
            assert_ne!(StreamId::current(), stream);
            clone.create_from_slice(&[0; 4]);
            submitted.send(()).unwrap();
            // The thread runs on, so nothing is submitted only because it ends.
            let _ = wait_synchronised.recv();
        });
        wait_submitted.recv().unwrap();
        let result = ctx.sync();
        drop(synchronised);
        assert_eq!(result, Ok(()));
    });
    [("sync", stream), ("write", stream), ("sync", stream)]
}

#[test]
fn sync_covers_a_fixed_clone_on_another_thread() {
    let (client, control) = stub_client_with_control();
    let ctx = Context::from_cubecl(client);
    let expected = check_adapter_on_another_thread(&ctx, StreamId::current());
    assert_eq!(control.calls(ctx.client()), expected);
}

#[test]
fn sync_covers_a_fixed_clone_of_a_client_that_was_fixed_before() {
    let (client, control) = stub_client_with_control();
    let own = StreamId::allocate();
    let ctx = Context::from_cubecl(fixed_to(&client, own));
    let expected = check_adapter_on_another_thread(&ctx, own);
    assert_eq!(control.calls(ctx.client()), expected);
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
