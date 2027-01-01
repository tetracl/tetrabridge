//! What a run was made with: the sources, CubeCL, the backend and the device (design section 6).

use std::io::Write;
use std::process::Command;
use std::sync::Once;

use tetrabridge::Context;

/// Print the record of this process to the standard error output, once. The test harness does not
/// capture it, so it also shows when the tests pass.
///
/// # Panics
/// If git cannot tell the commit of this checkout: a run without it is no evidence.
pub fn print_once(ctx: &Context) {
    static PRINTED: Once = Once::new();
    PRINTED.call_once(|| {
        let client = ctx.client();
        // In one piece, so that the output of the test harness cannot split it. A closed output is
        // no reason to fail.
        let record = format!(
            "\ntetrabridge {}\ntetraleaf {}\ncubecl {}\nbackend {}\ndevice {}\n",
            tetrabridge_revision(),
            locked("tetraleaf-kernels"),
            locked("cubecl-runtime"),
            client.name(),
            client.properties().identity.name,
        );
        let _ = std::io::stderr().write_all(record.as_bytes());
    });
}

/// The commit of this checkout, with `-dirty` if a tracked file differs from it.
fn tetrabridge_revision() -> String {
    let output = Command::new("git")
        .args(["-C", env!("CARGO_MANIFEST_DIR")])
        .args([
            "describe",
            "--always",
            "--dirty",
            "--abbrev=40",
            "--exclude=*",
        ])
        .output()
        .expect("git is needed to record the revision of this checkout");
    assert!(
        output.status.success(),
        "no revision of this checkout to record: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).trim().into()
}

/// The git commit of a package in the lock file, or its version if it is from a registry.
fn locked(name: &str) -> &'static str {
    let lock = include_str!("../Cargo.lock");
    let field = |package: &'static str, key: &str| {
        let line = package.lines().find_map(|line| line.strip_prefix(key))?;
        line.strip_prefix(" = \"")?.strip_suffix('"')
    };
    lock.split("[[package]]")
        .find(|package| field(package, "name") == Some(name))
        .and_then(|package| {
            let commit = field(package, "source").and_then(|source| source.split_once('#'));
            commit
                .map(|(_, commit)| commit)
                .or(field(package, "version"))
        })
        .unwrap_or("unknown")
}

#[cfg(test)]
mod tests {
    use super::locked;

    #[test]
    fn the_lock_file_names_a_commit_and_a_version() {
        let commit = locked("tetraleaf-kernels");
        assert!(commit.len() == 40 && commit.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_eq!(locked("cubecl-runtime"), "0.11.4");
        assert_eq!(locked("no-such-package"), "unknown");
    }
}
