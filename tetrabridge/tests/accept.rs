mod common;

use std::path::Path;
use std::process::Command;

use tetrabridge::{AllocationId, BufferView, BufferViewMut, Context, Error, Scalar, validate_pair};

#[test]
fn stub_server_smoke() {
    let client = common::stub_client();
    let handle = client.empty(64);
    assert_eq!(handle.size(), 256, "padded like a real allocation");
    assert_eq!(handle.size_in_used(), 64);
    cubecl::future::reader::read_sync(client.sync()).expect("stub sync succeeds");
}

fn is_forbidden_pkg(name: &str) -> bool {
    let normalized = name.to_ascii_lowercase().replace('_', "-");
    normalized.starts_with("tetraloma")
        || normalized.starts_with("tetraleaf")
        || normalized
            .split('-')
            .any(|part| matches!(part, "mpi" | "rsmpi"))
        || matches!(
            normalized.as_str(),
            "cubecl-cpu"
                | "cubecl-cuda"
                | "cubecl-hip"
                | "cubecl-wgpu"
                | "cubecl-metal"
                | "cubecl-llvm"
        )
}

#[test]
fn m1_core_dependency_graph() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let tree = Command::new(env!("CARGO"))
        .args([
            "tree",
            "-p",
            "tetrabridge",
            "--edges",
            "normal,build",
            "--all-features",
            "--target",
            "all",
            "--prefix",
            "none",
            "--format",
            "{p} [{f}]",
            "--frozen",
            "--manifest-path",
        ])
        .arg(&manifest)
        .output()
        .expect("cargo tree failed to spawn");
    assert!(
        tree.status.success(),
        "{}",
        String::from_utf8_lossy(&tree.stderr)
    );

    let forbidden_feats = [
        "cpu",
        "cuda",
        "hip",
        "metal",
        "metal-native",
        "wgpu",
        "wgpu-msl",
        "wgpu-spirv",
        "vulkan",
        "webgpu",
        "rocm",
        "cubecl-cpu",
        "cubecl-cuda",
        "cubecl-hip",
        "cubecl-wgpu",
        "cubecl-metal",
    ];

    let mut saw_cubecl = false;
    for line in String::from_utf8_lossy(&tree.stdout).lines() {
        let pkg = line.split_whitespace().next().unwrap_or("");
        assert!(!is_forbidden_pkg(pkg), "forbidden core dependency `{pkg}`");
        if pkg == "cubecl" {
            saw_cubecl = true;
            if let Some((_, rest)) = line.split_once('[')
                && let Some((feats, _)) = rest.split_once(']')
            {
                for feat in feats.split(',').map(str::trim).filter(|f| !f.is_empty()) {
                    assert!(
                        !forbidden_feats.contains(&feat),
                        "cubecl core dependency must not enable backend feature `{feat}`"
                    );
                }
            }
        }
    }
    assert!(saw_cubecl, "expected cubecl in tetrabridge dependency tree");
}

fn check_exact_and_padded<T: Scalar>(ctx: &Context) {
    for logical_len in [0usize, 1, 15, 16, 17, 101] {
        let exact_cap = logical_len.max(1);
        let padded_cap = logical_len.div_ceil(16).max(1) * 16;
        let mut exact_h = ctx.client().empty(exact_cap * T::BYTE_SIZE);
        let mut padded_h = ctx.client().empty(padded_cap * T::BYTE_SIZE);
        let exact_id = AllocationId::new();
        let padded_id = AllocationId::new();

        // SAFETY: un-offset handles belong to `ctx`, stay live for the view, and have no writers.
        let exact = unsafe {
            BufferView::<T>::from_handle(ctx, &exact_h, exact_id, logical_len, exact_cap)
        }
        .expect("exact view");
        // SAFETY: un-offset handle belongs to `ctx`, stays live for the view, and has no writers.
        let padded = unsafe {
            BufferView::<T>::from_handle(ctx, &padded_h, padded_id, logical_len, padded_cap)
        }
        .expect("padded view");
        assert_eq!(exact.len(), logical_len);
        assert_eq!(padded.len(), logical_len);
        assert_eq!(exact.is_empty(), logical_len == 0);

        // SAFETY: read views above are no longer used; handles are uniquely owned for writable views.
        let exact_mut = unsafe {
            BufferViewMut::<T>::from_handle(ctx, &mut exact_h, exact_id, logical_len, exact_cap)
        }
        .expect("exact mut");
        // SAFETY: read views above are no longer used; handles are uniquely owned for writable views.
        let padded_mut = unsafe {
            BufferViewMut::<T>::from_handle(ctx, &mut padded_h, padded_id, logical_len, padded_cap)
        }
        .expect("padded mut");
        assert_eq!(exact_mut.len(), logical_len);
        assert_eq!(padded_mut.len(), logical_len);
    }
}

#[test]
fn m1_logical_length_exact_and_padded() {
    let ctx = Context::from_cubecl(common::stub_client());
    check_exact_and_padded::<f32>(&ctx);
    check_exact_and_padded::<f64>(&ctx);
    check_exact_and_padded::<u32>(&ctx);
}

#[test]
fn m1_nested_view_preserves_id_and_offset() {
    let ctx = Context::from_cubecl(common::stub_client());
    let handle = ctx.client().empty(112 * f32::BYTE_SIZE);
    let id = AllocationId::new();
    // SAFETY: un-offset handle belongs to `ctx`, stays live for the view, and has no writers.
    let root = unsafe { BufferView::<f32>::from_handle(&ctx, &handle, id, 101, 112) }.unwrap();
    let nested = root.slice(3..101).unwrap().slice(0..17).unwrap();
    assert_eq!(nested.allocation_id(), id);
    assert_eq!(nested.offset(), 3);
    assert_eq!(nested.len(), 17);
}

#[test]
fn m1_bounds_error_past_logical_length() {
    let ctx = Context::from_cubecl(common::stub_client());
    let handle = ctx.client().empty(112 * f32::BYTE_SIZE);
    // SAFETY: un-offset handle belongs to `ctx`, stays live for the view, and has no writers.
    let root =
        unsafe { BufferView::<f32>::from_handle(&ctx, &handle, AllocationId::new(), 101, 112) }
            .unwrap();
    let err = root.slice(0..102).unwrap_err();
    assert!(matches!(err, Error::OutOfBounds { .. }), "got {err:?}");
}

#[test]
fn m1_overflow_error_at_usize_max() {
    let ctx = Context::from_cubecl(common::stub_client());
    let handle = ctx.client().empty(16 * f32::BYTE_SIZE);
    // SAFETY: un-offset handle belongs to `ctx`, stays live for the view, and has no writers.
    let root =
        unsafe { BufferView::<f32>::from_handle(&ctx, &handle, AllocationId::new(), 16, 16) }
            .unwrap();
    let shifted = root.slice(1..16).unwrap();
    // `slice` must compute absolute indices with checked addition before bounds checking,
    // so `offset (1) + start (usize::MAX - 1) = usize::MAX` plus length `1` returns `Overflow`.
    assert_eq!(
        shifted.slice((usize::MAX - 1)..usize::MAX).unwrap_err(),
        Error::Overflow
    );
}

#[test]
fn m1_aliased_write_conflict_rejected() {
    let (client, control) = common::stub_client_with_control();
    let ctx = Context::from_cubecl(client);
    let root = ctx.client().empty(32 * f32::BYTE_SIZE);
    let mut alias = root.clone();
    let id = AllocationId::new();
    // SAFETY: test constructs an intentional alias pair without launching any GPU work
    // to verify `validate_pair` rejects overlapping writes before any launch.
    let src = unsafe { BufferView::<f32>::from_handle(&ctx, &root, id, 32, 32) }
        .unwrap()
        .slice(0..16)
        .unwrap();
    // SAFETY: no kernel is launched; `dst` is only passed to `validate_pair` to test rejection.
    let mut dst_root =
        unsafe { BufferViewMut::<f32>::from_handle(&ctx, &mut alias, id, 32, 32) }.unwrap();
    let dst = dst_root.slice_mut(15..17).unwrap();
    assert_eq!(
        validate_pair(&ctx, &src, &dst),
        Err(Error::ConflictingAccess)
    );
    assert_eq!(
        control.calls(ctx.client()),
        [],
        "rejected before any launch"
    );
}

#[test]
fn m1_view_lifetime_compile_fail() {
    // Sorted. A fixture that is missing here or in the directory is an error.
    let fixtures = [
        "binding_mut_not_copy_or_clone.rs",
        "bindings_do_not_convert.rs",
        "bindings_stay_on_their_thread.rs",
        "derived_view_escapes_reborrow.rs",
        "scalar_is_sealed.rs",
        "view_escapes_owner.rs",
        "view_mut_escapes_owner.rs",
        "view_mut_exclusive.rs",
        "view_mut_needs_exclusive_handle.rs",
        "view_mut_not_copy_or_clone.rs",
        "view_outlives_handle.rs",
    ];
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/compile_fail");
    let mut found: Vec<String> = std::fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.ends_with(".rs"))
        .collect();
    found.sort();
    assert_eq!(found, fixtures);
    trybuild::TestCases::new().compile_fail("tests/compile_fail/*.rs");
}
