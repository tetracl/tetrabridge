mod common;

use std::path::Path;
use std::process::Command;

use tetrabridge::{AllocationId, BufferView, BufferViewMut, Context, Error, Scalar, validate_pair};

#[test]
#[ignore = "pending M1.T1"]
fn m1_core_dependency_graph() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let tree = Command::new(env!("CARGO"))
        .args([
            "tree",
            "-p",
            "tetrabridge",
            "--edges",
            "normal,build",
            "--prefix",
            "none",
            "--format",
            "{p}",
            "--offline",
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

    let forbidden = ["mpi", "tetraloma", "tetraleaf", "cubecl-cpu"];
    for line in String::from_utf8_lossy(&tree.stdout).lines() {
        let pkg = line.split_whitespace().next().unwrap_or("");
        for needle in forbidden {
            assert!(
                !pkg.to_ascii_lowercase().contains(needle),
                "forbidden core dependency `{pkg}` matched `{needle}`"
            );
        }
    }

    let meta_out = Command::new(env!("CARGO"))
        .args([
            "metadata",
            "--format-version",
            "1",
            "--offline",
            "--manifest-path",
        ])
        .arg(&manifest)
        .output()
        .expect("cargo metadata failed to spawn");
    assert!(
        meta_out.status.success(),
        "{}",
        String::from_utf8_lossy(&meta_out.stderr)
    );
    let meta: serde_json::Value = serde_json::from_slice(&meta_out.stdout).expect("valid JSON");
    let cubecl_id = meta["packages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["name"].as_str() == Some("cubecl"))
        .expect("cubecl package")["id"]
        .as_str()
        .unwrap();
    let cubecl_node = meta["resolve"]["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .find(|n| n["id"].as_str() == Some(cubecl_id))
        .expect("cubecl resolve node");
    let backend_feats = [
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
    ];
    for feat in cubecl_node["features"].as_array().unwrap() {
        let feat = feat.as_str().unwrap();
        assert!(
            !backend_feats.contains(&feat),
            "cubecl core dependency must not enable backend feature `{feat}`"
        );
    }
}

fn check_exact_and_padded<T: Scalar>(ctx: &Context) {
    for logical_len in [0usize, 1, 15, 16, 17, 101] {
        let exact_cap = logical_len.max(1);
        let padded_cap = logical_len.div_ceil(16).max(1) * 16;
        let mut exact_h = ctx.client().empty(exact_cap * T::BYTE_SIZE);
        let mut padded_h = ctx.client().empty(padded_cap * T::BYTE_SIZE);

        let exact = unsafe {
            BufferView::<T>::from_handle(ctx, &exact_h, AllocationId::new(), logical_len, exact_cap)
        }
        .expect("exact view");
        let padded = unsafe {
            BufferView::<T>::from_handle(
                ctx,
                &padded_h,
                AllocationId::new(),
                logical_len,
                padded_cap,
            )
        }
        .expect("padded view");
        assert_eq!(exact.len(), logical_len);
        assert_eq!(padded.len(), logical_len);
        assert_eq!(exact.is_empty(), logical_len == 0);

        let exact_mut = unsafe {
            BufferViewMut::<T>::from_handle(
                ctx,
                &mut exact_h,
                AllocationId::new(),
                logical_len,
                exact_cap,
            )
        }
        .expect("exact mut");
        let padded_mut = unsafe {
            BufferViewMut::<T>::from_handle(
                ctx,
                &mut padded_h,
                AllocationId::new(),
                logical_len,
                padded_cap,
            )
        }
        .expect("padded mut");
        assert_eq!(exact_mut.len(), logical_len);
        assert_eq!(padded_mut.len(), logical_len);
    }
}

#[test]
#[ignore = "pending M1.T3"]
fn m1_logical_length_exact_and_padded() {
    let ctx = Context::from_cubecl(common::stub_client());
    check_exact_and_padded::<f32>(&ctx);
    check_exact_and_padded::<f64>(&ctx);
    check_exact_and_padded::<u32>(&ctx);
}

#[test]
#[ignore = "pending M1.T3"]
fn m1_nested_view_preserves_id_and_offset() {
    let ctx = Context::from_cubecl(common::stub_client());
    let handle = ctx.client().empty(112 * f32::BYTE_SIZE);
    let id = AllocationId::new();
    let root = unsafe { BufferView::<f32>::from_handle(&ctx, &handle, id, 101, 112) }.unwrap();
    let nested = root.slice(3..101).unwrap().slice(0..17).unwrap();
    assert_eq!(nested.allocation_id(), id);
    assert_eq!(nested.offset(), 3);
    assert_eq!(nested.len(), 17);
}

#[test]
#[ignore = "pending M1.T3"]
fn m1_bounds_error_past_logical_length() {
    let ctx = Context::from_cubecl(common::stub_client());
    let handle = ctx.client().empty(112 * f32::BYTE_SIZE);
    let root =
        unsafe { BufferView::<f32>::from_handle(&ctx, &handle, AllocationId::new(), 101, 112) }
            .unwrap();
    let err = root.slice(0..102).unwrap_err();
    assert!(matches!(err, Error::OutOfBounds { .. }), "got {err:?}");
}

#[test]
#[ignore = "pending M1.T3"]
fn m1_overflow_error_at_usize_max() {
    let ctx = Context::from_cubecl(common::stub_client());
    let handle = ctx.client().empty(16 * f32::BYTE_SIZE);
    let root =
        unsafe { BufferView::<f32>::from_handle(&ctx, &handle, AllocationId::new(), 16, 16) }
            .unwrap();
    assert_eq!(root.subview(usize::MAX, 1).unwrap_err(), Error::Overflow);
}

#[test]
#[ignore = "pending M1.T4"]
fn m1_aliased_write_conflict_rejected() {
    let ctx = Context::from_cubecl(common::stub_client());
    let root = ctx.client().empty(32 * f32::BYTE_SIZE);
    let mut alias = root.clone();
    let id = AllocationId::new();
    let src = unsafe { BufferView::<f32>::from_handle(&ctx, &root, id, 32, 32) }
        .unwrap()
        .slice(0..16)
        .unwrap();
    let mut dst_root =
        unsafe { BufferViewMut::<f32>::from_handle(&ctx, &mut alias, id, 32, 32) }.unwrap();
    let dst = dst_root.slice_mut(15..17).unwrap();
    assert_eq!(
        validate_pair(&ctx, &src, &dst),
        Err(Error::ConflictingAccess)
    );
}

#[test]
#[ignore = "pending M1.T5"]
fn m1_view_lifetime_compile_fail() {
    trybuild::TestCases::new().compile_fail("tests/compile_fail/*.rs");
}
