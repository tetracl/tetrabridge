# ADR-0002: Evidence for transfers, error for lengths and failed launches before M3

Status: Accepted
Date: 2027-01-01
Decision issue: #44
Raised by: M2 gate findings G6, G12 and G13 (`docs/reviews/M2.md`, #41)

## Context

M2 connected the first consumer. Its gate found three places where the design is
open or silent, and M3 meets all of them. A fourth came up while this was written.

- **Transfers (G6).** Section 6 asks to "count uploads and downloads from all
  participants", and M3 has a criterion for it. This cannot be counted today:
  - CubeCL 0.11.4 has an observer for launches (`LaunchObserver`), but none for
    `Client::read`, `write` or `create`.
  - Tetraleaf counts its own calls only. Tetraloma counts launches, and no
    transfers.
  - On Metal a transfer is a memory copy by the host (`cubecl-metal`,
    `compute/server.rs`, `read` and `write`). It leaves no trace in the memory
    report.
- **Lengths (G12).** Section 3 names no error for an input and an output that do
  not fit together. Our adapter returns `UnsupportedBinding`, which is meant for
  handles. Tetraleaf panics, and for an input that is too long it computes a wrong
  result without an error (#40). Each new adapter has to choose again.
- **Failed launches (G13).** `Context::sync` succeeds after a kernel failed to
  launch. CubeCL reports this on the buffers the kernel never wrote, and only their
  owner knows these. The rule is in the docs of `sync`, in the plan of M2 and in the
  fixture, but not in section 4, from which the producer of M3 will be written.
- **Order with Tetraloma.** M3 runs "after Tetraloma M26 and its proposed M27
  adapter". The last criterion of Tetraloma's M27 is that the fixture of our M3
  passes. Read literally, each waits for the other. Tetraloma also pins CubeCL
  0.11.0, and we pin 0.11.4.

**A test that shows host staging.** To send data through the host, a program first has
to read it, and a read waits for the work that is ahead of it. So we start a long
kernel, run one step of the exchange behind it, and look whether the step returns while
the kernel is still running. A probe on both GPUs (not committed, one run each, times
of the first of two rounds):

| Step behind a long kernel | Metal, M3 Max: returned after, then still waited | CUDA, RTX A4000: returned after, then still waited |
| --- | --- | --- |
| Tetraleaf's gather | 0.07 ms, 546 ms | 0.05 ms, 351 ms |
| The same data read to the host and written back | 535 ms, 0.1 ms | 348 ms, 0.1 ms |
| An upload alone, into an existing buffer | 0.003 ms, 535 ms | 0.005 ms, 343 ms |

The launch observer saw the long kernel and Tetraleaf's gather, and nothing else.

**What the test does not show.** The last row: an upload alone does not wait. It
cannot carry a result of the exchange, because nothing was read, but it could be a
table or a scalar that should have been prepared before. An upload into a new buffer
is found by the allocation check of M2. One into an existing buffer is found only by
the counters of a participant that has them. A download that nobody waits for is not
found either. A step that waits for another reason fails the test, although it
transfers nothing.

## Options

1. **Keep the design as written.** Tetraloma would have to add transfer counters in
   its M27. They would still miss every call that goes to CubeCL's client directly,
   so the criterion of M3 would be met on paper only. Adapters choose their own error
   for lengths. The rule on failed launches stays outside the design.
2. **Show it by behaviour, and state the other rules.** Section 6 asks for the test
   above, with a consumer that stages through the host as the counter-test, and keeps
   the allocation check, the launch observer and the existing counters beside it. One
   new error for lengths. Section 4 gets the rule on failed launches. The roadmap gets
   the order with Tetraloma. Cost: one small task before M3, and the limits named
   above.
3. **Option 2, and count exactly in a changed CubeCL.** The fixture would replace
   `cubecl-runtime` by a copy with a hook at each transfer. This finds every transfer,
   uploads included. But the fixture would then test a CubeCL that no user runs, and
   the copy has to be renewed with every version. A hook in CubeCL itself would avoid
   both. It depends on that project and has no date.

## Recommendation

Option 2. It finds what the design forbids, numerical data that passes through the
host, whoever moves it, with the CubeCL that users run. If CubeCL gains a hook for
transfers later, an exact count can be added without a change of the criterion.

## Changes if accepted

- Design sections:
  - 3: add "wrong length" to the list of distinct errors. Add: "An adapter checks
    that the lengths of its input and output fit the operation before it calls the
    consumer."
  - 4: add to the paragraph on completion: "Completion does not show that every
    kernel ran: `sync` succeeds after a kernel failed to launch. After a consumer's
    launch the owner therefore also asks for its own buffers, with CubeCL's
    `Client::sync_buffers`."
  - 6: replace "Count uploads and downloads from all participants between production
    and final verification." by "Show that no step between production and final
    verification stages data through the host: behind a long kernel on the same
    stream, each step returns before that kernel has finished, while a download would
    wait for it. A consumer that stages through the host must fail this test. In
    addition, CubeCL's launch observer reports the expected kernels only, and the
    transfer counters of each participant that has them stay at zero."
  - 8: remove the third question, on the instrumentation for transfers.
- Roadmap, M3:
  - Replace "The measured exchange records zero host uploads and zero host downloads
    across all participants." by "In the measured exchange every step of every
    participant returns while earlier work on the stream is still running, and a
    consumer that stages through the host fails the same test."
  - Replace "after Tetraloma M26 and its proposed M27 adapter" by "after the adapter
    of Tetraloma's M27 is merged there. The run of this milestone is the evidence for
    the last criterion of M27."
- Interfaces and tests:
  - `Error::WrongLength { expected: usize, actual: usize }`. The enum is
    `non_exhaustive`, so no caller breaks. `validate_pair` does not check lengths,
    because a kernel may have an input and an output of different lengths.
  - In `integration/`: the adapter returns the new error, and a test behind a long
    kernel runs Tetraleaf's gather and a consumer that stages through the host.
- Plans and tasks affected: the plan of M3, which does not exist yet. The accepted
  plan and the results of M2 do not change. A proposal to Tetraloma, for its plan of
  M27: move to CubeCL 0.11.4, merge the adapter first, and close M27 with the run of
  our M3.
- New tasks: one, for the error and the test above, before the tasks of M3.

Left open: how Tetraloma proves that no alias writes to a shared buffer (section 8,
second question). That belongs to its M27.

## Decision

> accept adr 2

2027-01-01, said to the agent in a session. The agent had recommended option 2 and
described it in the same session. The independent review of #46 was still running.
