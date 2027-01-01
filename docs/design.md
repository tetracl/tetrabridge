# Tetrabridge design

## 1. Purpose

Let Rust numerical libraries built together exchange typed, contiguous
ranges of a CubeCL GPU allocation. The producer owns the storage. The
consumer launches its own kernels. A solver may supply separate input
and output ranges. The exchange must incur zero numerical copies and zero
host staging. An algorithm may still permute data on the GPU.

## 2. Glossary

- Context means one explicitly shared CubeCL client domain in one process.
- Allocation means the original storage, including physical padding.
- Logical range means the elements the producer makes available.
- Lease means permission from the owner to access a range for an operation.
- Completion means the submitted work has finished using the borrowed ranges.

## 3. Conventions

Rust interfaces below are proposed signatures. Use a single resolved CubeCL
runtime in each integration executable. Keep GPU backend selection with the
application. Do not enable CubeCL CPU implicitly. Core dependencies exclude
MPI, Tetraloma and Tetraleaf. Keep the CPU paths independent. The crate uses
edition 2024, Rust 1.99 as toolchain and minimum version, and the licence
MIT OR Apache-2.0 (ADR-0001).

Offsets and lengths are usize counts of scalar elements. Ranges are half-open.
Check addition and byte conversion before narrowing to any kernel index type.
No implicit precision conversions. Test f32 and u32 on Metal and CUDA, plus
f64 on CUDA where supported. The transfer oracle compares bits, with zero
tolerance. Error paths return Result before launching or altering a destination.
Use distinct errors for wrong context, wrong thread, wrong stream (ADR-0003),
bounds, overflow, conflicting access, unsupported binding, wrong length
(ADR-0002) and runtime failure. A range that ends before it starts is an overflow
(ADR-0001). An adapter checks that the lengths of its input and output fit the
operation before it calls the consumer (ADR-0002).

## 4. Context and identity

### Purpose

Attach independent kernel libraries to one existing execution environment.

### Interface

```rust
Context::from_cubecl(client: Client) -> Context
Context::client(&self) -> &Client
Context::compatible_with(&self, other: &Context) -> bool
Context::sync(&self) -> Result<(), Error>
AllocationId::new() -> AllocationId
```

### Behaviour and invariants

Clone a context to share its identity. Give each independent construction a
distinct token, even on the same GPU. Compatibility requires a shared token.
Construct one allocation ID at the root and preserve it across every alias,
including aliases created before the first export. Never derive identity
from a raw address, device ordinal or a per-library counter. Give the
two consumers the same context at construction. An adapter submits work only
through the client of its context. A CubeCL client carries no context identity,
so an adapter must not accept a separate client (ADR-0001).

Use one submitting thread and one ordered CubeCL stream for the first
exchange. Context equality alone gives no execution ordering. Wait for
completion before returning control to code that can reuse a borrowed
range. A failed completion must prevent reuse until the owner can establish
safety. Completion does not show that every kernel ran: `sync` succeeds after a
kernel failed to launch. After a launch that writes its buffers, and once `sync`
has succeeded, the owner therefore also asks for these buffers with CubeCL's
`Client::sync_buffers`. If this fails, their contents are invalid. A later launch
that writes the same range hides the failure, so ask before it. A consumer that
writes one output in several launches checks between them (ADR-0002).
Do not silently switch streams or synchronise by downloading data.
A context records the CubeCL stream that is current when it is made. Bindings,
pair validation and synchronisation refuse any other current stream. The launch
itself is not checked. `sync` covers the stream of the context's client: the
recorded one, or its own if the client was given with a fixed stream. An adapter
may fix its own clone of that client to this stream with CubeCL's
`Client::set_stream`, so that work it submits from other threads is on that stream
too. The clone counts as the client of the context. The adapter takes the stream
from a handle that the context's client made, on the thread of the context, right
after a successful `sync`. `sync` covers such work if its launch call returned
before `sync` was called. The first exchange still uses one submitting thread
(ADR-0003).
Bindings, pair validation and synchronisation refuse any thread other than the
one that made the context (ADR-0001).

### Out of scope

Device discovery, cross-stream event management, interprocess handles,
independently linked runtimes, general scheduling and a C ABI.

## 5. Borrowed ranges

### Purpose

Pass a typed input or writable output to a GPU kernel without changing
ownership, allocating replacement storage or exposing padding as data.

### Interface

```rust
unsafe BufferView<'a, T>::from_handle(context: &'a Context, handle: &'a Handle,
    allocation_id: AllocationId, logical_len: usize, capacity: usize)
    -> Result<BufferView<'a, T>, Error>
BufferView<'a, T>::len(&self) -> usize
BufferView<'a, T>::is_empty(&self) -> bool
BufferView<'a, T>::offset(&self) -> usize
BufferView<'a, T>::allocation_id(&self) -> AllocationId
BufferView<'a, T>::context(&self) -> &Context
BufferView<'a, T>::slice(&self, range: Range<usize>) -> Result<BufferView<'a, T>, Error>
BufferView<'a, T>::binding(&self) -> Result<BufferBinding<'_, T>, Error>
unsafe BufferViewMut<'a, T>::from_handle(context: &'a Context, handle: &'a mut Handle,
    allocation_id: AllocationId, logical_len: usize, capacity: usize)
    -> Result<BufferViewMut<'a, T>, Error>
BufferViewMut<'a, T>::is_empty(&self) -> bool
BufferViewMut<'a, T>::slice_mut(&mut self, range: Range<usize>)
    -> Result<BufferViewMut<'_, T>, Error>
BufferViewMut<'a, T>::binding_mut(&mut self) -> Result<BufferBindingMut<'_, T>, Error>
BufferViewMut<'a, T>::reborrow(&mut self) -> BufferViewMut<'_, T>
BufferViewMut<'a, T>::as_read(&self) -> BufferView<'_, T>
validate_pair<T>(ctx: &Context, src: &BufferView<'_, T>,
                 dst: &BufferViewMut<'_, T>) -> Result<(), Error>
// BufferBindingMut has the same methods. Neither type converts to the other,
// and neither is Send or Sync.
BufferBinding<'a, T>::handle(&self) -> &'a Handle
BufferBinding<'a, T>::kernel_handle(&self) -> Handle
BufferBinding<'a, T>::binding_len(&self) -> usize
BufferBinding<'a, T>::offset(&self) -> usize
BufferBinding<'a, T>::len(&self) -> usize
BufferBinding<'a, T>::is_empty(&self) -> bool
BufferBinding<'a, T>::offset_as<I: TryFrom<usize>>(&self) -> Result<I, Error>
```

`kernel_handle` returns a clone of the root handle that ends at `binding_len`.
ADR-0001 added the signatures of `from_handle`, `is_empty`, `slice_mut`,
`binding`, `binding_mut` and the binding types. `BufferBindingMut` and
`kernel_handle` are new with it.

The owner adapter supplies the root handle, allocation ID, context, scalar
type, logical length, physical capacity and lifetime. Use a private or
unsafe constructor with documented proof obligations. Expose a checked
binding containing the borrowed root handle, binding length and element
offset to the kernel adapter. Writable views cannot be copied or cloned.

### Behaviour and invariants

Require offset + length <= logical length <= capacity. Verify the byte
extent against the actual binding. A subview accumulates the parent offset
once. Empty views at the end are valid and launch zero work. Never round
a writable range up to a vector boundary. Require a compatible context for
both views and disallow overlapping writes, including through shared handles.
Two read-only accesses may overlap. Adjacent ranges do not overlap.

An exclusive borrow of a wrapper cannot exclude a second shared wrapper.
The producer must guarantee exclusion across all aliases for the elements an
operation accesses through a writable view, from its launch until it has
completed (ADR-0001). Until that is demonstrated,
keep the foreign write boundary unsafe or reject the operation. Pair checks
alone cannot prove global exclusion. A safe read export also needs protection
against concurrent writers. A shortened handle tells a kernel where the view
ends. It does not protect the elements behind it (ADR-0001).

Test lengths 0, 1, 15, 16, 17 and 101 with exact storage where possible and
storage rounded up to 16 elements. Use at least one backing element for
an empty binding. Include offset 3, logical length 101, capacity 112,
end index 102, and usize::MAX + 1 as checked arithmetic cases.

### Out of scope

Owning buffers, arbitrary strides, multidimensional views, tiled quadrature
fields, precision conversion, complex layouts and external device pointers.

## 6. Consumer demonstration

### Purpose

Prove that a consumer can write a disjoint caller-owned result and that
the producer can consume it again without a host round trip.

### Interface

```rust
// In the integration fixture only
fn round_trip(ctx: &Context, n: usize) -> Result<(), Error>
```

### Behaviour and invariants

Use an isolated integration manifest and record the three source revisions,
resolved CubeCL versions, backend and device with each run. First use a
standalone producer, then Tetraloma. The producer generates values i + 1
for i in 0..n. A Tetraleaf movement kernel reverses the order into another
allocation. The producer reads the result on device and doubles each entry.
The final expected value at i is 2 * (n - i). Check n = 0, 1, 15, 16, 17,
101. Test offset 3 with n = 17 and guard values 777 outside the destination.
Prepare indices and scratch before measurement.

Count uploads and downloads from all participants between production and
final verification. Count the reads and writes in a server that wraps CubeCL's
own and through which all participants submit. Take the counts after
`Context::sync`, because uploads are queued. Show in the same test that a read
and a write are counted. Arguments of a launch are not uploads, but their size
must not grow with the length. A launch with a dynamic cube count fails the test
(ADR-0002).

Check that the bound roots equal the supplied roots and that no allocation or
copy is made by the adapter. Exclude fixture setup and the final verification
download. Test invalid contexts, overflow, overlap and wrong lengths (ADR-0002)
with zero launches. A missing GPU is an unrun gate, never a pass.

### Out of scope

Full FMM evaluation, geometry conversion, MPI redistribution, benchmarks
and solver performance claims.

## 7. Protected paths

The table of protected paths in `AGENTS.md` lists each path, what must not
change and its executable check (ADR-0001).

## 8. Open questions

- Does all of Tetraloma work with CubeCL 0.11.4, the version that its ADR-0109
  chooses for M27? Its M27 is to test this, and M3 tests the shared dependency
  graph (ADR-0003).
- Does the mechanism of Tetraloma's ADR-0109 exclude writes through other aliases
  of a shared buffer, on Metal and CUDA, and do allocations stay alive when work
  fails? It uses CubeCL's `Handle::can_mut` and one stream for all work. Launch
  arguments are not counted, so the caller has to exclude them. For work on one
  stream, CubeCL drops its hold on a buffer when a launch is enqueued, and only the
  order of the stream makes later reuse safe. Its M27 is to test the exclusion of
  aliases. No test covers yet whether allocations stay alive after a failure
  (ADR-0003).
- Should later versions add strided views or leave these to adapters?
