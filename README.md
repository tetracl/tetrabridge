# Tetrabridge

Tetrabridge is a Rust interface for borrowing GPU memory across CubeCL
libraries. A mesh library can lend a range of coordinates to a numerical
kernel while keeping the allocation, its padding and its lifetime under
the mesh library's control.

The first use case connects Tetraloma to a Tetraleaf movement kernel.
The kernel writes into caller-provided storage. Neither library needs
to adopt the other's allocator. The first demonstration covers buffer
exchange only. Full device-resident FMM construction needs additional work.

## Development

Start with the [design](docs/design.md), [roadmap](docs/roadmap.md) and
[decision index](docs/adr/README.md). This is a design bootstrap. No crate
has been published and there is no Cargo build yet.

This repository uses [Tetrafoundry v0.2.0](https://github.com/tetracl/tetrafoundry/blob/v0.2.0/WORKFLOW.md).
The [agent instructions](AGENTS.md) select the five bundled skills.
After reviewing the initial design, ask an agent to **Plan milestone M1**.
The plan goes through a pull request before task issues are created.
M1 includes the Rust scaffold and check commands. M2 exercises Tetraleaf.
M3 tests both consumers after Tetraloma M26.

Keep consumer changes in their own repositories. Integration fixtures
use explicit checkout revisions in a separate test application so the
published library never depends on either consumer.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
