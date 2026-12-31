# ADR-0001: Interface and contracts after M1

Status: Accepted
Date: 2026-12-31
Decision issue: #24
Raised by: M1 gate findings G4 and G10 to G13 (`docs/reviews/M1.md`, #17)

## Context

M1 built the contexts and borrowed ranges. Its gate review found places where
the design is silent, open to two readings, or out of date. The adapters of M2
depend on them.

- **Signatures (G10).** Section 5 describes the constructors and the kernel
  binding in prose only. The crate has `from_handle`, `is_empty`, `slice_mut`,
  `binding`, `binding_mut` and the type `BufferBinding`.
- **Reading and writing look the same (G10).** `binding` and `binding_mut` both
  return `BufferBinding`. An adapter that takes a binding as its output also
  accepts one of a read-only view, and the compiler does not object.
- **Shortened handle (G10).** CubeCL takes the length of a kernel buffer from
  the handle, not from the length given to the buffer argument. Each adapter
  that wants the kernel to see the end of the view must repeat the same byte
  arithmetic. The GPU tests already have a copy of it.
- **Several outputs (G10).** `validate_pair` checks one input and one output.
  Nothing checks two outputs against each other.
- **Access contract (G4).** Section 5 asks for exclusion "for the lifetime of a
  writable lease". Section 2 defines a lease as access "for an operation". The
  crate asks for exclusion of the elements accessed until that access has
  completed. The maintainer confirmed this reading; section 5 still allows the
  stricter one.
- **Client of a context (G11).** Section 4 asks an adapter that wraps an existing
  client to verify that it belongs to the context. A CubeCL client carries no
  context identity. Only the device can be compared, so this cannot be built.
- **Errors (G12).** Section 3 has no error for a call on the wrong thread or for
  a range that ends before it starts. The crate returns `RuntimeFailure` for the
  first, as for a context that has failed for good. A caller can tell the two
  apart only by the message. It returns `Overflow` for the second.
- **A binding can change threads (review of #23).** The thread is checked when a
  binding is made. The binding can then be moved to another thread and launched
  there, and `sync` on the owner's thread does not cover that work.
- **Outdated text (G13).** Section 7 says that no protected path is declared.
  Section 8 lists the toolchain, minimum version and licence as open.

## Options

1. **Keep the design as written.** No work now. Each adapter copies the handle
   arithmetic, may mix up inputs and outputs, and cannot meet the rule on
   clients. The design contradicts the crate.
2. **Describe what M1 built, without new interfaces.** Corrects sections 3, 4, 5,
   7 and 8. No code changes. Inputs and outputs stay indistinguishable, and the
   wrong thread keeps sharing an error with a failed context.
3. **Option 2, and four small additions:** a separate type for writable
   bindings, a method for the shortened handle, an error for the wrong thread,
   and bindings that cannot leave their thread. One small task before M2. The change of `binding_mut` breaks callers,
   but the crate is unpublished and has none outside its tests.

A check between several outputs is left out of all options: M2 and M3 have
one output per kernel. It can be added without breaking callers.

## Recommendation

Option 3. The additions cost least now, before the first adapter exists.

## Changes if accepted

- Design sections:
  - 3: "Use distinct errors for wrong context, wrong thread, bounds, overflow,
    conflicting access, unsupported binding and runtime failure. A range that
    ends before it starts is an overflow."
  - 4: replace the sentence on existing clients by "An adapter submits work only
    through the client of its context. A CubeCL client carries no context
    identity, so an adapter must not accept a separate client." Add: "Bindings,
    pair validation and synchronisation refuse any thread other than the one that
    made the context."
  - 5, Interface: add the signatures of `from_handle` (unsafe), `is_empty`,
    `slice_mut`, `binding`, `binding_mut`, and of the binding types below.
  - 5, Behaviour: replace "for the lifetime of a writable lease, including
    pending GPU work" by "for the elements an operation accesses, from its launch
    until it has completed". Add: "A shortened handle tells a kernel where the
    view ends. It does not protect the elements behind it."
  - 7: point to the table of protected paths in `AGENTS.md`.
  - 8: remove the first question. Answer, for section 3: edition 2024, Rust 1.99
    as toolchain and minimum version, licence MIT OR Apache-2.0.
- Interfaces and tests:
  - `BufferBindingMut<'a, T>`, returned by `BufferViewMut::binding_mut`, with the
    accessors of `BufferBinding`. Neither type converts to the other.
  - Both binding types are neither `Send` nor `Sync`, so the compiler keeps a
    binding on the thread that was checked. Views stay as they are.
  - `kernel_handle(&self) -> Handle` on both types: a clone of the root handle
    that ends at `binding_len`. The GPU tests use it instead of their own copy.
  - `Error::WrongThread`, returned by `sync`, `binding`, `binding_mut` and
    `validate_pair`. The enum is `non_exhaustive`.
  - New tests: compile-fail fixtures that pass a read-only binding as an output
    and that send a binding to another thread, a host test of `kernel_handle` for exact, padded and empty views, and
    the tests of the thread check with the new error.
- Plans and tasks affected: the plan of M2, which does not exist yet. The roadmap
  does not change.
- New tasks: one, for the interfaces and tests above, before the tasks of M2.

## Decision

> Accept the ADR with the recommended Option 3

2026-12-31, said to the agent in a session.

Note by the agent, not part of the maintainer's words: the review of #25 found
that the wording listed for section 5, Behaviour, also covered read-only access,
against the rule that two read-only accesses may overlap. The design therefore
says "for the elements an operation accesses through a writable view". The old
text had the same limit ("a writable lease").
