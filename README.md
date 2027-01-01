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
[decision index](docs/adr/README.md). The crate `tetrabridge` implements the
contexts and borrowed ranges of milestone M1. It is not published yet. The
check commands are in the [agent instructions](AGENTS.md).

This repository uses [Tetrafoundry v0.2.0](https://github.com/tetracl/tetrafoundry/blob/v0.2.0/WORKFLOW.md).
The [agent instructions](AGENTS.md) select the five bundled skills.
Each milestone gets a plan in `docs/plans/` and a gate review in
`docs/reviews/`. M2 exercises Tetraleaf. M3 tests both consumers after
Tetraloma M26.

Keep consumer changes in their own repositories. Integration fixtures
use explicit checkout revisions in a separate test application so the
published library never depends on either consumer. The first one is
`integration/`: a standalone producer exchanges buffers with Tetraleaf's
column gather, on Metal and on CUDA.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
