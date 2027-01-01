# Tetrabridge roadmap

The [design](design.md) defines the exchange contract and test fixtures.
Consumer changes go through the respective project's review process.

## M1: Shared contexts and borrowed GPU ranges

Depends on: none

Design: 3, 4, 5, 7, 8

Acceptance:

- The core dependency graph contains zero instances of MPI, Tetraloma, Tetraleaf or CubeCL CPU.
- A cloned context is compatible with its parent and an independently wrapped client is rejected on the same GPU.
- For lengths 0, 1, 15, 16, 17 and 101, the logical length is identical for exact and 16-element padded storage.
- A nested view starting at element 3 of a 101-element allocation preserves the original allocation ID and absolute offset 3.
- Requesting end index 102 with logical length 101 and capacity 112 returns a bounds error.
- Adding length 1 at offset usize::MAX returns an overflow error.
- Aliased ranges 0..16 and 15..17 reject a conflicting write before any launch.
- A compile-fail test rejects a borrowed view that escapes its owner's lifetime.

Out of scope: Consumer dependencies, an owning allocator, MPI and foreign bindings.

Runs: Host contract tests, local Mac Metal and CUDA for GPU checks.

## M2: Tetraleaf movement kernel with caller-owned buffers

Depends on: M1

Design: 3, 4, 5, 6

Acceptance:

- An isolated executable using the Tetraleaf adapter resolves exactly one cubecl-runtime version.
- The standalone producer round trip returns exactly 2 * (n - i) for every index at lengths 0, 1, 15, 16, 17 and 101 for each supported test type in section 3.
- For offset 3 and length 17 every destination guard retains the value 777.
- A foreign context causes zero kernel launches.
- The adapter allocates zero replacement buffers during the measured exchange.

Out of scope: Tetraloma changes, host FMM API changes and full FMM residency.

Runs: Local Mac Metal and CUDA with the Tetraleaf adapter from its proposed M2.

## M3: Tetraloma and Tetraleaf exchange on one GPU

Depends on: M2

Design: 3, 4, 5, 6, 8

Acceptance:

- The combined fixture resolves exactly one cubecl-runtime version after Tetraloma M26.
- Two Tetraloma aliases exported separately report the same allocation ID.
- A Tetraloma native CPU buffer returns an unsupported-binding error before any GPU launch.
- The Tetraloma producer round trip returns exactly 2 * (n - i) at lengths 0, 1, 15, 16, 17 and 101 for every test type in section 3.
- In the measured exchange every step of every participant returns while earlier work on the stream is still running, and a consumer that stages through the host fails the same test (ADR-0002).
- Both GPU bindings refer to the supplied allocation roots for the offset-3, length-17 fixture.

Out of scope: Changes to M26 benchmarks, mesh field packing, distributed execution and the C ABI.

Runs: Local Mac Metal and CUDA with both adapters, after the adapter of Tetraloma's M27 is merged there. The run of this milestone is the evidence for the last criterion of M27 (ADR-0002).
