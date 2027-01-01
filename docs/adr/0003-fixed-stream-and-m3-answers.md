# ADR-0003: A fixed stream for adapters, and Tetraloma's answers for M3

Status: Accepted
Date: 2027-01-01
Decision issue: #49
Raised by: Tetraloma's ADR-0109 (tetracl/tetraloma#468), the answer to ADR-0002

## Context

Tetraloma has accepted the proposal of ADR-0002 for its M27. Three places of our
documents do not fit its answer. They can be decided one by one.

**A. `Client::set_stream`.** Tetraloma's `Client::from_bridge` will clone the client of
the context and fix the clone to the context's stream. Without that, CubeCL gives each
thread a stream of its own, and work that Tetraloma submits from another thread is on a
stream that `Context::sync` does not cover. The docs of `Context` say not to use
`set_stream` with a context. Section 4 says "Do not silently switch streams". Neither
says whether an adapter may use it to stay on the stream.

Probes with CubeCL 0.11.4 (not committed), on the server of our host tests and with a
long kernel on Metal (M3 Max) and CUDA (RTX A4000):

| Situation | Result |
| --- | --- |
| Another thread launches through a fixed clone, then `Context::sync` | `sync` waits for the kernel, on both GPUs, whether the thread has ended or not |
| The same through a clone that is not fixed | `sync` returns at once, without an error, and the kernel still runs |
| The client inside the context, after its clone was fixed | unchanged |
| The stream is taken inside `StreamId::executes`, a scoped override | `sync` succeeds there, but the clone stays on the wrong stream after the scope |
| The client given to `Context::from_cubecl` has a fixed stream already | `sync` uses that stream. A clone fixed to the thread's stream leaves it, without an error |

So the use is sound, with two conditions, and nothing reports it when they are broken.
`sync` checks the thread and not the stream. It covers launches whose call returned
before `sync` was called: all threads put their work into one queue for each device, and
`sync` empties it first. CubeCL's calls that open a window of a memory pool
(`Client::memory_persistent_allocation` and its like) ignore a fixed stream and use the
one of the calling thread. CubeCL marks `set_stream` as `unsafe` and says it should
probably be used only by its own projects.

**B. The open questions of section 8.** The first asks whether both consumers can use
CubeCL 0.11.4 unchanged. The second asks which mechanism of the owner excludes other
writers of a shared Tetraloma buffer and keeps allocations alive when work fails.
ADR-0109 answers both, but only in part by tests:

- 0.11.4 is Tetraloma's version from the first task of M27. Its ADR reports the tests of
  tetraloma-device on Metal. Its other crates, CUDA, Vulkan and MPI have not run on it.
- Exclusion is by CubeCL's `Handle::can_mut`, which is false while another handle of the
  buffer exists, and by keeping all work on the stream of the context. Its ADR reports a
  probe of `can_mut` on Metal. Launch arguments are not counted.
- Allocations are to stay alive because a queued launch holds them until it has run.
  This rests on reading the sources. No device fault was provoked.

**C. Where M3 runs on CUDA.** The roadmap says "CUDA with both adapters". Our CUDA
machine is `a4000`. Tetraloma keeps the criterion of its M27, which names a machine of
its own, and a run on `a4000` alone does not meet it.

## Options

1. **Keep the design as written.** No work now. Tetraloma's adapter then does what our
   docs advise against, and the two conditions are written down nowhere. Section 8 asks
   what Tetraloma has answered. The plan of M3 finds the second CUDA machine in #49 only.
2. **Allow a fixed clone under conditions, and record the answers (recommended).** The
   edits below. The two questions stay open until M27 has tested the answers. Cost: one
   small task for docs and tests. The conditions remain the duty of the adapter and the
   owner, because nothing can check them through CubeCL's public interface.
3. **Fix the stream in `Context::from_cubecl`.** The context keeps a client that is fixed
   to the stream of its thread. Each clone then stays on it, and `sync` covers the right
   stream inside a scoped override too. This removes the conditions instead of stating
   them, and adapters need no `set_stream`. Cost: the contract of M1 changes, and `tetrabridge`
   itself calls a function that CubeCL advises others not to use. It has to learn the
   current stream from a handle made for this, or from `cubecl-environment`, a new direct
   dependency in a protected path.
   Edits B and C would be the same. Not tried. It can still be done later: fixing a clone
   once more to the same stream changes nothing.

## Recommendation

Option 2. It fits the adapter that Tetraloma has decided on, and changes no code of
`tetrabridge`. Option 3 is the better answer if a third library meets the same problem.

## Changes if accepted

- Design sections:
  - 4: after "Do not silently switch streams or synchronise by downloading data." add:
    "An adapter may fix its own clone of the context's client to the stream of the
    context with CubeCL's `Client::set_stream`, so that work it submits from other
    threads is on that stream too. It takes the stream on the thread that made the
    context, outside any scoped override, and the client given to the context has no
    fixed stream of its own. Nothing checks these conditions. `sync` covers such work if
    its launch call returned before `sync` was called." The rule of one submitting thread
    for the first exchange does not change, so the fixture of M3 submits from one thread.
  - 8, first question, replace by: "Does all of Tetraloma work with CubeCL 0.11.4, the
    version that its ADR-0109 chooses for M27? Its M27 tests this, and M3 tests the shared
    dependency graph."
  - 8, second question, replace by: "Does the mechanism of Tetraloma's ADR-0109 exclude
    writes through other aliases of a shared buffer, on Metal and CUDA, and do allocations
    stay alive when work fails? It uses CubeCL's `Handle::can_mut`, one stream for all
    work, and the hold of a queued launch on its buffers. Its M27 tests the first part. No
    test covers the second yet."
- Roadmap, M3: the criteria do not change. Under Runs, replace "Local Mac Metal and CUDA
  with both adapters" by "Local Mac Metal, and CUDA on `a4000` and on the machine that
  Tetraloma's M27 names, with both adapters".
- Interfaces and tests, in `tetrabridge` and `tetrabridge-gpu-tests`:
  - The docs of `Context` allow this use with its conditions, and go on to advise against
    every other use of `set_stream`. They name the calls that ignore a fixed stream.
  - A host test: through a fixed clone, a thread that is still running submits to the
    stream of the context, and the work reaches the server before `sync`.
  - A GPU test: `Context::sync` waits for a kernel that such a thread launched.
  - No signature and no behaviour changes.
- Plans and tasks affected: the plan of M3, which does not exist yet.
- New tasks: one, for the docs and tests above, before the tasks of M3.
- Notes to Tetraloma for its plan of M27, which Tetraloma decides:
  - Its `from_bridge` has to state the two conditions. Rule 5 of ADR-0109 says that a
    successful `Context::sync` shows the current stream to be that of the context. It
    shows only that the thread is the right one.
  - Rule 11 lets the owner go on with a new context after a failed completion. After a
    fault in a kernel, CUDA refuses the device until the process ends, and a new context
    fails too (our test `a_device_fault_is_reported_and_blocks_reuse`).

## Decision

> accept the ADR

2027-01-01, said to the agent in a session. The agent had recommended option 2 and listed
its three points. The independent review (#50) had not finished.
