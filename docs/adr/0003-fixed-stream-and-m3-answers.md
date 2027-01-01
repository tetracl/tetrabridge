# ADR-0003: One stream for each context, and Tetraloma's answers for M3

Status: Accepted (second version)
Date: 2027-01-01
Decision issue: #49
Raised by: Tetraloma's ADR-0109 (tetracl/tetraloma#468), the answer to ADR-0002

## Context

Tetraloma has accepted the proposal of ADR-0002 for its M27. Four places of our documents
do not fit its answer.

**A. The stream of an adapter.** Tetraloma's `Client::from_bridge` will clone the client
of the context and fix the clone to a stream with CubeCL's `Client::set_stream`. Without
that, CubeCL gives each thread a stream of its own, and work that Tetraloma submits from
another thread is on a stream that `Context::sync` does not cover. The docs of `Context`
say not to use `set_stream` with a context. Section 4 says "Do not silently switch
streams". Neither says whether an adapter may use it to stay on the stream.

Evidence for CubeCL 0.11.4, from probes that are not committed. "Host" is the recording
server of our host tests. "GPU" is a kernel of 0.3 to 0.5 s on Metal (M3 Max) and on CUDA
(RTX A4000), with the same result on both.

| Situation | Result | Tried on |
| --- | --- | --- |
| Another thread launches through a clone fixed to the stream of the context, and has ended or is still running. Then `Context::sync` | `sync` takes as long as the kernel | GPU |
| The same through a clone that is not fixed | `sync` returns within 6 ms without an error. A read afterwards takes as long as the kernel (timed after the thread had ended) | GPU |
| The client inside the context, after its clone was fixed | unchanged | Host |
| `Context::sync` inside a scoped override (`StreamId::executes`, `Stream::enter`) | succeeds on the stream of the override, and misses the work on the stream of the context | Host |
| The client given to `Context::from_cubecl` has a fixed stream already | `sync` uses that stream. A clone fixed to the current stream of the thread leaves it, without an error | Host |
| The stream of a handle that the context's client made (`Handle::stream`) | the stream of that client, whether it is fixed or not | Host, GPU if not fixed |

So a fixed clone is sound if the stream is right when the clone is fixed and at each later
`sync`. Today nothing notices when it is not. Under CubeCL's `per-task` policy, with
its `tokio` feature, the current stream also changes between tasks on one thread. This is
from the source and was not tried.

All threads put their work into one queue for each device, and `sync` empties it first, so
it covers every launch whose call returned before. CubeCL's calls that open a window of a
memory pool (`Client::memory_persistent_allocation` and `memory_dedicated_allocation`)
ignore a fixed stream and use the current one (source). CubeCL marks `set_stream` as
`unsafe` and says that it should probably be used only by its own projects.

**B. The open questions of section 8.** The first asks whether both consumers can use
CubeCL 0.11.4 unchanged. The second asks which mechanism of the owner excludes other
writers of a shared Tetraloma buffer and keeps allocations alive when work fails.
ADR-0109 answers both, but only in part by tests:

- 0.11.4 is Tetraloma's version from the first task of M27. Its ADR reports the tests of
  tetraloma-device on Metal. Its other crates, CUDA, Vulkan and MPI have not run on it.
- Exclusion is by CubeCL's `Handle::can_mut`, which is false while another handle of the
  buffer exists, and by keeping all work on the stream of the context. Its ADR reports a
  probe of `can_mut` on Metal. Launch arguments are not counted.
- Its ADR says that a queued launch holds an allocation until it has run. For work on one
  stream this is not what the source shows: CubeCL drops its hold when the launch is
  enqueued (cubecl-server, `stream/event.rs`). The order of the stream is what makes a
  later reuse safe. No device fault was provoked.

**C. Where M3 runs on CUDA.** The roadmap says "CUDA with both adapters". Our CUDA
machine is `a4000`. Tetraloma keeps the criterion of its M27, which names a machine of
its own, and a run on `a4000` alone does not meet it (#49).

**D. The error for a native CPU buffer.** The third criterion of M3 wants an
"unsupported-binding error". Tetraloma refuses such a buffer itself, with its own
`DeviceError::UnsupportedBackend`, before it makes a view. Our `Error::UnsupportedBinding`
is another type and never comes up.

## Options

Points B, C and D can be decided apart from A. In each, the alternative is to keep the
text: section 8 then asks what Tetraloma has answered, the plan of M3 finds the second
machine in #49 only, and the criterion names an error that the adapter does not return.
For C, M3 could also close on `a4000`, and M27 with a run of the same fixture on
Tetraloma's machine. For A there are four options.

1. **Keep the design as written.** Tetraloma's adapter then does what our docs advise
   against, and a `sync` on another stream goes unnoticed.
2. **Allow a fixed clone under conditions.** Words only. The first version of this ADR
   recommended it. The adapter and the owner have to keep the stream right at every step,
   and a mistake gives wrong results without an error.
3. **Let `Context` check the stream (recommended).** The context records the current stream
   when it is made, and refuses another one with an error wherever it refuses another
   thread. An adapter fixes its clone to the stream of a handle from the context's client.
   A prototype does this. The override in the table is then an error, and the existing
   tests of `tetrabridge` and `integration/` pass, on the host, Metal and CUDA. Cost: a new
   error, and `cubecl-environment` as a direct dependency. It is in the graph already, and
   the check of the protected path passes.
4. **Fix the stream in `Context::from_cubecl`.** The context keeps a client that is fixed
   to its stream, so each clone stays on it and `sync` covers it also inside an override.
   Adapters need no `set_stream`. Cost: `tetrabridge` itself calls a function that CubeCL
   advises others not to use, and the client of the context is no longer the one that the
   owner gave, or loses a stream that the owner had fixed. It covers more than option 3:
   launches through `Context::client` inside an override, and through plain clones on other
   threads. Not tried.

## Recommendation

Option 3, and the edits for B, C and D. A `sync` inside an override becomes an error, and
the stream of a handle is right also for a client that was fixed before. Tetraloma's
adapter fits with one change, in its rule 5 (see the notes below). Option 4 covers more,
but replaces the client that the owner gave, and makes `tetrabridge` rely on `set_stream`
for every user and not only for an adapter that wants other threads. It can still be added
later, because the stream of a handle stays right.

**What is still not checked, and stays silent:**

- The launch itself, as for threads. Work that is launched through `Context::client` inside
  an override is on the other stream, and a `sync` outside succeeds without covering it
  (tried on the host).
- Work from another thread through a clone that is not fixed, and a clone that an adapter
  fixed to a wrong stream.
- The stream of a handle given to `from_handle`. That stays a duty of the caller.

## Changes if accepted

- Design sections:
  - 3: add "wrong stream" to the list of distinct errors, after "wrong thread".
  - 4: after "Do not silently switch streams or synchronise by downloading data." add: "A
    context records the CubeCL stream that is current when it is made. Bindings, pair
    validation and synchronisation refuse any other current stream. The launch itself is
    not checked. `sync` covers the stream of the context's client: the recorded one, or its
    own if the client was given with a fixed stream. An adapter may fix its own clone of
    that client to this stream with CubeCL's `Client::set_stream`, so that work it submits
    from other threads is on that stream too. The clone counts as the client of the context. The
    adapter takes the stream from a handle that the context's client made, on the thread of
    the context, right after a successful `sync`. `sync` covers such work if its launch
    call returned before `sync` was called. The first exchange still uses one submitting
    thread."
  - 8, first question, replace by: "Does all of Tetraloma work with CubeCL 0.11.4, the
    version that its ADR-0109 chooses for M27? Its M27 is to test this, and M3 tests the
    shared dependency graph."
  - 8, second question, replace by: "Does the mechanism of Tetraloma's ADR-0109 exclude
    writes through other aliases of a shared buffer, on Metal and CUDA, and do allocations
    stay alive when work fails? It uses CubeCL's `Handle::can_mut` and one stream for all
    work. Launch arguments are not counted, so the caller has to exclude them. For work
    on one stream, CubeCL drops its hold on a buffer when a launch is enqueued, and only the
    order of the stream makes later reuse safe. Its M27 is to test the exclusion of aliases.
    No test covers yet whether allocations stay alive after a failure."
- Roadmap, M3:
  - Third criterion, replace "returns an unsupported-binding error" by "returns Tetraloma's
    `UnsupportedBackend` error".
  - Runs, replace "Local Mac Metal and CUDA with both adapters" by "Local Mac Metal, and
    CUDA on `a4000` and on the machine that Tetraloma's M27 names, with both adapters". The
    `milestone` row in `AGENTS.md` does not change here. The plan of M3 says how the second
    machine is run.
- Interfaces and tests, in `tetrabridge` and `tetrabridge-gpu-tests`:
  - `Error::WrongStream`, returned by `Context::sync`, the methods that make a binding of a
    view, and `validate_pair`, after the checks for a failed context and the thread.
    Nothing is launched or waited for, and the context stays usable on its own stream. The
    enum is `non_exhaustive`, so no caller breaks. The list of variants in the tests of
    `error.rs` gets the new one.
  - `cubecl-environment` becomes a direct dependency of `tetrabridge`, without features.
    `Cargo.lock` does not change, because the tests use it already. The lock file of
    `integration/` changes only in the list of dependencies of `tetrabridge`. The rule of
    the protected path and its check do not change.
  - The docs of `Context` say what is checked and what is not, allow the fixed clone, and
    name the calls that ignore a fixed stream. They and the docs and message of
    `WrongThread` no longer say that only one thread submits work. `sync`, `from_cubecl`,
    the methods that make a binding, and `validate_pair` name the new error or the stream.
  - Host tests: in an override, `sync`, a binding and a pair check are refused, nothing
    reaches the server, and the context works again afterwards. A context made in an
    override is refused outside it. Through a clone fixed to the stream of a handle, a
    thread that is still running submits to the stream that `sync` covers, also if the
    client of the context was fixed before.
  - A GPU test: `Context::sync` waits for a kernel that such a thread launched, and, as a
    control, not for one launched through a clone that is not fixed.
- Plans and tasks affected: the plan of M3, which does not exist yet.
- New tasks: one, for the interfaces and tests above, before the tasks of M3.
- Notes to Tetraloma for its plan of M27, which Tetraloma decides:
  - Rule 5 of ADR-0109 fixes the clone to the current stream, "which rule 4 has shown to be
    the stream of the context's thread". Today `Context::sync` checks the thread only. After
    the new task it checks the stream as well. The new text of section 4 asks for the stream
    of a handle from the context's client, which is right also if that client was fixed
    before. Rule 5 as written does not meet it and needs this change.
  - Rule 11 lets the owner go on with a new context after a failed completion. After a
    fault in a kernel, CUDA refuses the device until the process ends (our test
    `a_device_fault_is_reported_and_blocks_reuse`). On Metal the stream keeps the fault, so
    a new context on the same stream fails too (source, not provoked).

## Decision

> yes, accept ADR-0003 with the changes and merge #50 after a second review round if
> nothing is blocking and CI is green.

2027-01-01, said to the agent in a session. The agent had listed the changes against the
first version: the check in `Context` with `WrongStream` and the new direct dependency, the
stream from a handle, the error of point D, and corrections of statements that were too
strong. The maintainer had not seen this text. The second review round found nothing
blocking. No reviewer has read the corrections of wording made after it.

Before that, the maintainer said of the first version, in a session on the same day:
"accept the ADR". That version recommended the present option 2. Its independent review
(#50), which was not finished then, found that the conditions in it were incomplete and
that they can be checked. Nothing had been merged.
