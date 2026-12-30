# NetVis

A speed-first native desktop viewer for neural-network model files. It is a
from-scratch alternative to Netron, built so that opening and navigating a
multi-gigabyte model is effectively instant.

The core idea: **weights are never eagerly loaded.** Parsers memory-map the file
and record only an *offset + length* for every tensor payload. The bytes stay on
disk until you open a tensor in the weight inspector. Opening a 5 GB model
touches only its structure, a few megabytes, so the graph is on screen in well
under a second.

This site documents the C++ public headers. A `.cpp` keeps plain `//` comments
instead (see `docs/comment-style.md`). Start with the layers below, or browse the
Classes and Files tabs in the navigation bar.

## Architecture

NetVis is layered. Each layer depends only on the ones above it, with no cycles:

    core  ->  ir  ->  parsers  ->  engine  ->  view
      \___________________________________________/
         (core primitives used by every layer)

- **core** - dependency-free foundation: error handling, memory maps, checked
  parsing primitives, string interning, the job pool.
- **ir** - the one in-memory model graph every parser produces and every view consumes.
- **parsers** - one reader per model format, each producing the shared IR.
- **engine** - headless, deterministic load, layout, shape and cost analysis, and the plugin ABI.
- **view** - the Dear ImGui / GLFW application shell and all panels.

### core

Allocation-light primitives, error handling, and OS services shared by every
NetVis layer.

- `Result.h` - exception-free `Result<T>` carrying an error message and byte offset.
- `MappedFile.h` - RAII read-only memory map so weights load lazily.
- `ByteReader.h` - bounds-checked cursor every parser reads through.
- `SmallVec.h` - small-buffer vector for tiny, hot tensor shapes.
- `StringArena.h` - interns strings behind 32-bit `StringId` handles.
- `JobSystem.h` - worker pool with a main-thread completion queue.

core owns the dependency-free foundation every other layer includes: error
propagation, memory-mapped file access, checked parsing primitives, string
interning, and the job pool. Nothing here knows about model formats or rendering,
so it stays a leaf that parsers, engine, and UI depend on without cycles. It also
supplies cross-cutting measurement and safety helpers (peak RSS, host metadata,
JSON nesting pre-scan, saturating arithmetic, F16/BF16 decode) that must behave
identically wherever they are used.

### ir

Defines the shared struct-of-arrays model graph that every format parser targets.

- `IR.h` - the entire IR: `DType`/`Range`/`TensorRef`/`AttrValue`, plus `Node`,
  `ValueInfo`, `Graph` and `Model`. It is currently the subsystem's only public header.

The ir subsystem owns the one intermediate representation all parsers produce and
all views consume. It is deliberately POD and index-based: nodes, values and
attributes live in contiguous vectors, strings are `StringId` handles into a
per-`Model` `StringArena`, and `Range {begin,count}` slices index shared flat
arrays, so a `Node` owns no containers and a 100k-node graph stays cache-friendly
and cheap to hash. `TensorRef` records only the mmap offset and length, never
decoded weights. `Model` also carries tensor-table mode (`has_graph=false`) for
GGUF/SafeTensors and tracks `unlocated_weights` so totals can be reported as
lower bounds.

### parsers

Turns model files of every supported format into the one shared IR graph,
reading structure only.

- ONNX - protobuf wire graph; tensors referenced by offset
- TFLite - FlatBuffer model schema
- SafeTensors - JSON header plus tensor ranges
- GGUF - llama.cpp KV metadata and tensor blocks
- PyTorch - zip archive, legacy pickle, TorchScript/Mobile bytecode
- OpenVINO - XML topology with sibling `.bin` weights
- NPZ - zip of `.npy` arrays
- Keras - HDF5 (`.h5`) or `.keras` zip
- CoreML - `.mlmodel` protobuf
- TensorFlow - frozen GraphDef `.pb` or SavedModel
- Caffe - `.prototxt` text and `.caffemodel` binary

The parsers subsystem owns content-based format detection (magic bytes and
bounded structural sniffs, with the file extension used only as a tiebreak) and
dispatch to one parser per format, each exposing the same
`parse(MappedFile, ProgressSink)` signature returning `ir::Model`. It decodes
graph topology, metadata and tensor shapes while recording weights as
offset+length `TensorRef`s, so payload bytes are never read. All readers run over
bounds-checked primitives and are hardened against truncated or hostile input.
The view never calls parsers directly; it goes through `ModelSession`.

### engine

Owns model loading, layout, shape and cost analysis, and the plugin ABI. All of
it is headless and deterministic.

- `ModelSession.h` - owns the mmap, parsed IR, collapse tree and search index; drives async loading.
- `LayoutEngine.h` - GUI-free deterministic layout from graph, collapse view and node sizes.
- `CollapseTree.h` - detects repeated blocks and exposes the flat display-node list.
- `ShapeInference.h` - best-effort ONNX shape/dtype propagation; never fails a job.
- `GraphAdjacency.h` - CSR forward/reverse adjacency for neighborhoods, paths and critical path.
- `plugin/ParserPlugin.h` - frozen parser-extension ABI shared by built-in and WASM parsers.

The engine subsystem owns everything between a file on disk and what the view
draws: mapping and parsing, repeated-block collapsing, layout, shape and cost
analysis, tensor statistics, search and diffing. It is deliberately headless and
deterministic, so analysis runs as pure functions over the IR on worker threads.
It also hosts the plugin ABI through which declarative and sandboxed WASM
extensions register without ever touching tensor payloads.

### view

The Dear ImGui / GLFW application shell that renders the graph canvas, panels and
dialogs over engine sessions. It is the only layer that touches ImGui.

- `App.h` - window, tab and frame-loop shell plus the shared `ViewState` all panels draw from.
- `CanvasInput.h` - pure wheel/pinch/drag/arrow maths converting input into camera changes.
- `GraphNav.h` - highlight/focus/filter nav state, bookmarks and per-display-node masks.
- `ViewPrefs.h` - the user-preference subset of `ViewState` persisted to `view_prefs.json`.
- `FileDialog.h` - non-blocking native file chooser polled once per frame.
- `SessionStore.h` - opt-in restore of the last session's tabs and camera poses.

The view subsystem owns the GLFW window, the `JobSystem`, the `ModelSession` and
all per-tab UI state (camera, selection, search, inspector), driving one session
update per frame. Panels are free `draw_*(App&)` functions sharing that state,
and they only read already-published engine data, so no panel includes a parser
or touches model payloads.

## More documentation

- [Format support](format-support.md)
- [Plugin ABI](plugin-abi.md)
- [Agent CLI](agent-cli.md)
- [Canvas controls](canvas-controls.md)
- [Issue triage](issue-triage.md)
- [v1.0 plan](v1.0-plan.md)

## Regenerating this site

From the repository root:

    doxygen Doxyfile

or, once configured with CMake, build the `docs` target:

    cmake --build <build-dir> --target docs

HTML output lands in `build/doxygen/html`. Open `build/doxygen/html/index.html`.
