# ADR-0002: Evidence for transfers, error for lengths and failed launches before M3

Status: Proposed (second version)
Date: 2027-01-01
Decision issue: #44
Raised by: M2 gate findings G6, G12 and G13 (`docs/reviews/M2.md`, #41)

## Context

M2 connected the first consumer. Its gate found three places where the design is
open or silent, and M3 meets all of them. A fourth came up while this was written.
The four points do not depend on each other and can be decided one by one.

- **Transfers (G6).** Section 6 asks to "count uploads and downloads from all
  participants", and M3 has a criterion for it. Section 8 leaves open how. CubeCL
  0.11.4 has an observer for launches, but none for `Client::read`, `write` or
  `create`. Tetraleaf counts its own calls only. Tetraloma counts launches, and no
  transfers (`tetraloma-device/src/testing.rs`, at `bcd42e5`).
- **Lengths (G12).** Section 3 names no error for an input and an output that do
  not fit together. Our adapter returns `UnsupportedBinding`, which is meant for
  handles. Tetraleaf panics, except for an input that is too long: it gathers the
  columns that were asked for, which is then no reversal of the input (#40). Each
  new adapter has to choose again.
- **Failed launches (G13).** `Context::sync` succeeds after a kernel failed to
  launch. CubeCL reports this on the buffers the kernel never wrote, and only their
  owner knows these. The rule is in the docs of `sync`, in the plan of M2 and in the
  fixture, but not in section 4, from which the producer of M3 will be written.
- **Order with Tetraloma.** M3 runs "after Tetraloma M26 and its proposed M27
  adapter". The last criterion of Tetraloma's M27 is that the fixture of our M3
  passes. Read literally, each waits for the other. Tetraloma also pins CubeCL
  0.11.0 (`Cargo.toml`, at `bcd42e5`), and we pin 0.11.4.

**Transfers can be counted.** Every transfer of a CubeCL client ends in `read`,
`write` or `get_resource` of its server. The traits of a server are public, and a
client can be opened on any type that has them (`Client::load`). So a test can wrap
CubeCL's own Metal or CUDA server in one that counts these calls and passes them on.
All participants submit through the client of the context, so it sees all of them. A
prototype (not committed, one run on each GPU) gave the same counts on Metal (M3 Max)
and on CUDA (RTX A4000):

| Through the counting client | Reads | Writes | Launches |
| --- | --- | --- | --- |
| The producer writes, Tetraleaf gathers, the producer doubles (101 elements) | 0 | 0 | 3 |
| `read_one` | 1 | 0 | 0 |
| `read_async`, not awaited | 1 | 0 | 0 |
| `write` into an existing buffer | 0 | 1 | 0 |
| `create` and `create_from_slice`, each | 0 | 1 | 0 |

The round trip of section 6 gave the right values through this client, for all lengths
and types. CubeCL refused access to the raw buffer under the type of the real server,
because the client is on the wrapping one.

**What this does not see.** Transfers that do not go through the client of the
context, for example direct calls of Metal or CUDA. Another CubeCL client cannot be
used to get around it, because CubeCL refuses the handles of a different server.

## Options

1. **Keep the design as written.** The criterion of M3 stays without a way to check
   it. Adapters choose their own error for lengths. The rule on failed launches stays
   outside the design.
2. **Count in a wrapping server, and state the other rules.** The criterion of M3
   stays as it is, and section 6 says how it is checked. One new error for lengths.
   Section 4 gets the rule on failed launches. The roadmap gets the order with
   Tetraloma. Cost: one small task before M3. The wrapper is test code of about 80
   lines against CubeCL's server traits, so it may have to follow each CubeCL version.
   It tests CubeCL's real server with a layer on top. The other tests of the fixture
   keep the plain client.
3. **Show it by waiting, and state the other rules.** The first version of this ADR
   recommended this. Each step runs behind a long kernel, and a step that reads data
   back has to wait for it. This was tried and works for a plain read. But it does not
   see an upload, nor data that is read in one step and written in the next, nor a
   copy through the raw buffer on Metal. It also needs steps that do not wait, while
   section 4 asks for waits. The criterion of M3 would become weaker.

## Recommendation

Option 2. It is exact, covers uploads, and leaves the criterion of M3 as accepted.

## Changes if accepted

- Design sections:
  - 3: add "wrong length" to the list of distinct errors. Add: "An adapter checks
    that the lengths of its input and output fit the operation before it calls the
    consumer."
  - 4: add to the paragraph on completion: "Completion does not show that every
    kernel ran: `sync` succeeds after a kernel failed to launch. After a launch that
    writes its buffers, and once `sync` has succeeded, the owner therefore also asks
    for these buffers with CubeCL's `Client::sync_buffers`."
  - 6: after "Count uploads and downloads from all participants between production
    and final verification." add: "Count them in a server that wraps CubeCL's own and
    through which all participants submit, and show in the same test that it counts
    each kind of transfer."
  - 8: remove the third question, on the instrumentation for transfers.
- Roadmap, M3: the criteria do not change. Under Runs, replace "after Tetraloma M26
  and its proposed M27 adapter" by "after the adapter of Tetraloma's M27 is merged
  there. Tetraloma's M27 closes after this run."
- Interfaces and tests:
  - `Error::WrongLength { expected: usize, actual: usize }`, for the first view that
    does not fit, the input before the output. The enum is `non_exhaustive`, so no
    caller breaks. `validate_pair` does not check lengths, because a kernel may have
    an input and an output of different lengths. The list of variants in the tests of
    `error.rs` gets the new one.
  - In `integration/`: the adapter returns the new error, and its test for other
    lengths expects it. A counting client, with a test that it finds each kind of
    transfer, and one that counts the exchange of the producer and Tetraleaf. New
    direct dependencies there: `cubecl-runtime`, `cubecl-common` and
    `cubecl-environment`, which the tests of `tetrabridge` already use.
  - The docs of `Context::sync` name `Client::sync_buffers`. They name
    `Client::check` now.
- Plans and tasks affected: the plan of M3, which does not exist yet. The accepted
  plan and the results of M2 do not change.
- New tasks: one, for the interfaces and tests above, before the tasks of M3.
- A proposal to Tetraloma for its plan of M27, which Tetraloma decides: move to CubeCL
  0.11.4, merge the adapter first, and close M27 with the run of our M3. M27 asks for
  CUDA on the machine Locust, and our CUDA runs are on `a4000`. So either the fixture
  also runs on Locust, or Tetraloma accepts the run on `a4000`.

Left open, for Tetraloma's M27: how it excludes writes through other aliases of a
shared buffer, and keeps allocations alive when work fails (section 8, second
question).

## Decision

Open for this version.

The maintainer said of the first version, in a session on 2027-01-01: "accept adr 2".
That version recommended the present option 3 and said that transfers cannot be
counted with an unchanged CubeCL. Its independent review (#46), which was not finished
then, found that this is wrong. The edits of the design and the roadmap were undone on
the branch. Nothing had been merged.
