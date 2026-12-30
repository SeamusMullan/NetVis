# Comment style

Doxygen documents the public contract. Plain `//` explains the why. The code
explains the what.

This file exists because a generated doc-comment pass added 10,359 lines of
Doxygen to a tree that already documented itself in plain prose. The rules below
are what replaced it.

## Rules

1. `///` lives in headers only. No Doxygen in a `.cpp`; a `.cpp` keeps the plain
   `//` comments it always had.
2. One to three lines per public symbol. Four is the cap. A block longer than
   that is either a file-level rationale (which belongs in the plain `//` header
   at the top of the file) or an argument to move to `docs/`.
3. Say what the caller cannot see: units, ownership, threading, the honesty rule
   (unknown versus zero), an invariant, a version guarantee, a refusal. Do not
   restate the name, the type, or the next line of code.
4. No tags. No `@brief`, `@file`, `@param`, `@return`, `@note`. A parameter worth
   explaining gets a clause in the sentence. The `@brief` tag is doubly wrong
   here: `///` already means brief.
5. Private members, local variables and file-local helpers get no doc comment.
   If the code is not obvious, put a plain `//` at the point of confusion.
6. The plain `//` header at the top of a file is not converted. It carries the
   design decision, and it predates this style.

## Before and after

A struct field that needs a contract, not a restatement:

```cpp
// before: 8 lines, most of them re-derivable from the code
/// Bytes of this node's INPUT values that are activations (NOT graph
/// initializers): sum of elem_count*dtype_size over input slots whose value name
/// is not an initializer. 0 for dtype_size==0 (quant/unknown) or unresolved
/// shape (same 0-contribution convention as act_bytes). The missing third term
/// of bytes_moved(): weight_bytes covers weight reads, act_bytes covers output
/// writes, this covers activation reads. Per-node attribution (an activation read
/// by K consumers is counted K times) - do NOT sum into a model-level "traffic
/// once" total.
uint64_t act_read_bytes = 0;

// after: the two facts a caller cannot infer
/// Activation bytes read by this node. Per-node attribution: a value read by K
/// consumers counts K times, so never sum these into a model-level total.
uint64_t act_read_bytes = 0;
```

A function whose tag list repeats its signature:

```cpp
// before
/// @brief Fetch @p v's items after checking it is a tuple within @p cap.
/// @param v       Value expected to be a tuple.
/// @param what    Field name used in error messages.
/// @param method  Method name used in error messages.
/// @param cap     Maximum accepted item count.
/// @return Pointer to the item vector, or an error.
static Expected<...> tuple_items(...);

// after: a file-local helper, so no doc block at all (rule 5)
static Expected<...> tuple_items(...);
```

A public entry point that earns three lines:

```cpp
/// Parse a model file into `ir::Model`. Reads structure only: no tensor payload
/// byte is touched, which is the property the whole design exists to guarantee.
/// Runs on a worker thread; the returned model is immutable once built.
Expected<ir::Model> parse_model(const MappedFile& file, ParseOptions opt);
```

## Checking a change

Comment-only edits can be proved, not eyeballed:

```sh
python3 ~/.hermes/skills/autonomous-ai-agents/subagent-work-packages/scripts/verify_comment_only.py /Users/sarah/Coding/Personal/NetVis h
```

Every file must come back `comment_only`; `code_changed` must be 0.
