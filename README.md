# NetVis

A speed-first native desktop viewer for neural-network model files - a from-scratch
alternative to Netron, designed so that opening and navigating a multi-gigabyte
model is effectively instant.

The core idea: **weights are never eagerly loaded.** Parsers memory-map the file
and record only *offset + length* for every tensor payload; the bytes stay on disk
until you actually open a tensor in the weight inspector. Opening a 5 GB model
touches only its structure — a few megabytes — so the graph is on screen in well
under a second.

![Graph view](docs/screenshot-graph.png)

*ONNX compute graph — nodes colored by op category, model stats in the properties
panel, minimap bottom-right.*

![Tensor-table view](docs/screenshot-tensor-table.png)

*Tensor-table mode (SafeTensors / GGUF / PyTorch state-dicts) — virtualized,
sortable table with a module hierarchy tree.*

![Cost heatmap](docs/screenshot-densenet-analyzer-panel.png)

*Analyzer mode on DenseNet-161 (ONNX) — cost heatmap tinting the graph by FLOPs,
with the properties panel showing model totals, arithmetic intensity, a roofline
memory-/compute-bound breakdown, and the quantization profile — all computed from
shapes alone, no weights read.*

![Arithmetic-intensity heatmap](docs/screenshot-densenet-arith-intensity.png)

*Same model, heatmap switched to the arithmetic-intensity metric — compute-bound
convolutions (green) stand out from memory-bound activations/pooling (purple).*

## Features

- **Formats:** ONNX (`.onnx`, incl. sibling external-data), TFLite (`.tflite`),
  SafeTensors (`.safetensors`), GGUF (`.gguf`), PyTorch zip & legacy pickle
  checkpoints (`.pt` / `.pth` / `.bin`, `.pkl` / `.pickle`), **OpenVINO IR**
  (`.xml` + `.bin`), **CoreML** (`.mlmodel` / `.mlpackage`), **Keras**
  (`.h5` / `.hdf5` / `.keras`), **NumPy** (`.npz`),
  **TensorFlow** (frozen `.pb` GraphDef + `saved_model.pb` bundles, incl. the
  FunctionDef library as drill-down subgraphs), **Caffe** (`.prototxt` +
  `.caffemodel`, current and legacy V1 schemas; a `.prototxt` picks up weights
  from a `.caffemodel` beside it), **PyTorch Mobile** lite-interpreter archives
  (`.ptl`, bytecode v6–v9) as real compute graphs, and best-effort **TorchScript**
  desktop-archive op listings. Zip-based formats are disambiguated by content, not
  extension. SavedModel checkpoint weights (`variables/`) are reported as present
  but not decoded. What each format actually yields — graph, shapes, addressable
  weights — and where the gaps are is in
  [`docs/format-support.md`](docs/format-support.md); its support table is checked
  against the parsers on every test run (the prose around it is not).
- **Instant open:** memory-mapped I/O; structure parsed off the main thread; the
  window is interactive the moment the `mmap` succeeds.
- **Compute-graph canvas:** a single custom-drawn region (no per-node widgets) with
  viewport culling, level-of-detail tiers, Netron-style pan/zoom (scroll or a
  two-finger swipe pans, Ctrl/Cmd+scroll or, on macOS, a trackpad pinch zooms at the
  pointer; scroll-to-zoom is one preference away, see
  [canvas controls](docs/canvas-controls.md) for the platform notes), selection, and a minimap.
  Draw cost is O(visible), not O(total).
- **Collapse tree:** repeated blocks (e.g. 32 identical decoder layers) are detected
  and collapsed into `×N` super-nodes, so even 100k-node graphs lay out in
  milliseconds. Double-click to expand.
- **Deterministic layered layout:** from-scratch Sugiyama-style layout (longest-path
  layering, barycenter crossing reduction, bezier edges). Same file → same layout,
  cached to disk keyed by structure hash. Shared constants/weights are **duplicated
  next to each consumer** and long edges are routed through dummy nodes, so a big
  graph reads as a clean flow instead of a top-row hairball. A one-key toggle hides
  constant/weight edges entirely and badges each consumer with a `+N` count.
- **Graph navigation:** click a node to highlight its fan-in/fan-out (dimming the
  rest), focus/isolate an N-hop neighborhood, filter by op category, and jump the
  camera to a value's producer or consumers.
- **Model diff:** open a second model as a comparison and the graph tints nodes
  **added / removed / changed** — before/after quantization or fine-tuning at a
  glance, with a summary panel listing every change (click to fly to it) and a
  **match-by-name / match-by-topology** toggle. The comparison loads on its own
  background pipeline; the main thread never stalls.
- **Analyzer mode:** a static, zero-payload cost report — per-node and model-wide
  **FLOPs, parameter counts, weight bytes, and peak activation memory** computed
  from shapes alone (no weights read), plus a **quant-coverage** table (per-dtype
  params/bytes, effective bits/param, size-vs-fp32). Estimates are honest:
  unsupported ops / unresolved shapes are reported as unknown, never faked.
  FLOP coverage spans convolutions, matmuls/Gemm, **attention & multi-head
  attention**, **recurrent LSTM/GRU/RNN**, **quantized** ops (QLinearConv /
  QLinearMatMul / MatMulInteger / ConvInteger / QGemm and the QDQ markers), a
  constrained Einsum resolver, and a broad set of elementwise / activation /
  reduce primitives.
- **Efficiency metrics (v0.4.0):** per-node **arithmetic intensity** (FLOP per byte
  moved) and a **roofline** classification (memory-bound vs compute-bound against a
  selectable machine-balance preset) with a model-level compute-bound fraction —
  all pure over shapes, labeled as the estimates they are.
- **Cost heatmap:** a one-key overlay that tints the graph by a **selectable metric**
  — FLOPs, parameters, activation bytes, or arithmetic intensity — with a
  **customizable gradient** (colorblind-safe Viridis / Magma / Cool→Hot / Grayscale
  presets or your own low/mid/high stops, log or linear scale, metric-aware
  on-canvas legend). The cost summary copies to the clipboard as TSV, and view
  preferences persist across sessions.
- **Weight inspector:** lazily decodes a tensor to streaming stats (min/max/mean/std,
  zero & NaN/Inf counts, 64-bucket histogram) without materializing a converted
  copy, plus a **per-channel stat breakdown**, **outlier / dead-channel flags**,
  in-tensor **value search**, and a **2D weight heatmap thumbnail**. Export to
  `.npy` or raw `.bin`.
- **Shape inference (ONNX):** best-effort propagation over the common ops (incl.
  constant-driven Reshape/Slice/Gather/Concat/Transpose/Split, attention,
  recurrent LSTM/GRU/RNN multi-output, quantized QLinear*/Integer/QDQ, and dtype
  propagation) fills in edge shape labels in the background — which in turn feed
  the analyzer's FLOP estimates. TFLite `If`/`While`/`CallOnce` subgraphs are
  linked and divable.
- **Search:** fuzzy, case-insensitive substring/subsequence search over all names,
  plus **regex** and **field-scoped** queries (`op:`, `name:`, `dtype:`, `shape:`,
  `params:`) and a results-list panel; Enter flies the camera to the hit.
- **Plugins:** extend NetVis without rebuilding it — **declarative** op definitions
  (JSON: category, colour, FLOP/shape rules) and a sandboxed **WASM** tier for
  custom parsers, passes, and op handlers. No native code, no raw byte access, no
  syscalls; every plugin is capability-gated and individually trusted/enabled from
  the Plugins panel. See `docs/plugin-abi.md` and `plugins/examples/`.
- **Tensor-table mode:** graph-less formats (GGUF/SafeTensors/PyTorch) show a
  virtualized, sortable tensor table with a dotted-key module hierarchy.
- **Safety:** the PyTorch pickle reader is a *restricted VM* with an explicit
  allowlist — unknown reduce targets become inert placeholders, never executed.
  It records pickled object state but never calls into it; the only identity
  helpers it interprets beyond tensor reconstruction are torch's
  `torch.jit._pickle` list/dict wrappers.
- **Export & sharing:** PNG and **vector SVG/PDF** export of the current view,
  shareable view-state files, copy-node-as-JSON, TSV cost summaries, a diff change
  report (Markdown/TSV), a **headless report CLI** that emits a JSON model
  report with no window at all, and a **`--screenshot` mode** that renders a
  model straight to PNG from the command line (see *Screenshots from the command
  line*).
- **Agent query CLI:** `netvis query <verb> <model>` answers one structural
  question per invocation as a line of JSON — nodes, tensors, weight stats,
  search, connectivity, per-node cost ranking, model diff — so scripts and
  coding agents can analyze and debug a model with no display. Stateless by
  design (instant open makes re-opening per call free) and zero payload reads
  except the explicit `tensor` verb. The same surface is served as **MCP
  tools** over stdio by `netvis_mcp` (also `netvis mcp` / `netvis_query mcp`),
  with an LRU model cache so an agent session parses a multi-gigabyte file
  once. See `docs/agent-cli.md`.
- Dark/light themes, **multi-model tabs**, a **command palette**, async first-layout
  with progress + cancel, recent files, drag-and-drop, CLI open, and a status bar
  with per-stage load timings and the format-detection reason.
- **Accessibility:** an opt-in colourblind-safe op-category palette that pairs its
  colours with a **border-style cue** (fifteen categories cannot be separated by
  hue alone, so the cue is part of the same encoding), a **UI scale** for menus,
  panels and tooltips, full **keyboard navigation** with a visible focus ring, and
  WCAG-checked node-label contrast in both themes.

## Performance

Reproduce these numbers yourself — they come from the benchmark harness, not from
a one-off measurement:

```sh
cmake --preset core-only && cmake --build --preset core-only
./build/core/netvis_bench --bench          # 1k / 10k / 100k ladder, JSON to stdout
```

Median of 5, 16-core Linux, Release (`-O2 + LTO`), on the synthetic ladder. The
graphs are generated deterministically from a seed, so a run is reproducible and
any change in these numbers is a code change:

| Stage | 1k nodes | 10k nodes | 100k nodes |
|---|---|---|---|
| collapse-tree build | 0.14 ms | 1.7 ms | 21 ms |
| shape inference | 0.17 ms | 1.9 ms | 22 ms |
| layout | 0.10 ms | 1.4 ms | 17 ms |
| cost analysis | 0.21 ms | 2.4 ms | 26 ms |
| per-frame scan, fit-to-screen | <0.01 ms | 0.04 ms | 0.43 ms |
| per-frame scan, zoomed to 1% | <0.01 ms | 0.01 ms | 0.09 ms |
| peak RSS | 5.6 MB | 16.8 MB | 128 MB |
| tensor payload reads during parse | **0** | **0** | **0** |

The two per-frame scan rows are the cost of deciding what is on screen. The
zoomed row is lower because culling is spatially indexed below roughly a quarter
of the world; above that the index is skipped, because walking a grid that
returns nearly everything costs more than a flat scan.

`mmap` is ~1 ms for any file size — that is what makes cold-open independent of
model size, and `netvis_bench --bench-model=<path>` times it directly.

A CI job runs this ladder on every push and compares it against
`bench/baseline.json`, failing the build on a regression beyond 30% in either
time or peak memory. The baseline is generated by CI itself: wall-clock numbers
do not transfer between machine classes, so a locally-recorded baseline would
report a change of hardware as a code regression. A run on a different machine
class cannot be judged and is reported as such; a baseline written by an older
JSON schema fails the build instead, so the gate cannot switch itself off
unnoticed.

Note the layout figure is for the **expanded** view (every node visible), which
is what you get on open: repeated blocks are detected but not folded by default,
because a default-collapsed view made large models look like they were missing
nodes. Collapsing them is a keypress and is far faster still.

The zero payload reads during parse is asserted by the test suite via a counting
`ByteReader` — it is the property the whole design exists to guarantee.
`tools/bench_gate.py` compares a run against `bench/baseline.json` in CI and
fails the build on a regression beyond 30%.

## Building

Requires CMake ≥ 3.24, a C++20 compiler, and (for the GUI) OpenGL + a windowing
system. All other dependencies are fetched and pinned via CMake `FetchContent`
(GLFW, Dear ImGui docking, nlohmann/json, miniz, stb, tinyfiledialogs, doctest).

```sh
# Full app (Release, -O2 + LTO)
cmake --preset release
cmake --build --preset release
./build/release/netvis path/to/model.onnx

# Headless core + tests only (no OpenGL/GLFW needed — CI-friendly)
cmake --preset core-only
cmake --build --preset core-only
ctest --preset core-only
```

Open a model via the `File → Open` dialog, by dragging it onto the window, or by
passing it as a CLI argument. The dialog's "All supported models" filter covers
every extension listed under Formats, in either letter case on Linux. Linux and
Windows add an "All files" entry after it; the macOS chooser takes a list of
types only, so there a file with another or no extension (which content
detection would still accept, or a WASM-plugin format) is opened by drag-and-drop
or on the command line. A CoreML `.mlpackage` is a directory, so the dialog can
pick it only where the platform treats packages as files (macOS); elsewhere drag
it onto the window or pass it on the command line. For a TensorFlow SavedModel,
pick its `saved_model.pb`.

### Linux: Wayland and X11

The Linux GUI runs natively on both Wayland and X11 from one binary: it uses
Wayland when a compositor is running and X11 otherwise. Set
`NETVIS_PLATFORM=x11` (or `wayland`) to force a backend, e.g. to fall back to
XWayland if a driver misbehaves natively.

Build dependencies (the Wayland set is optional — without it the build is
X11-only and still runs on Wayland through XWayland):

```sh
# Debian/Ubuntu
sudo apt install libgl1-mesa-dev libx11-dev libxrandr-dev libxinerama-dev \
  libxcursor-dev libxi-dev libwayland-dev libxkbcommon-dev wayland-protocols
# Fedora
sudo dnf install mesa-libGL-devel mesa-libEGL-devel libX11-devel libXrandr-devel \
  libXinerama-devel libXcursor-devel libXi-devel wayland-devel libxkbcommon-devel
```

`-DNETVIS_GLFW_WAYLAND=AUTO|ON|OFF` controls the Wayland backend: `AUTO` (the
default) builds it when the packages above are installed, `ON` makes them
required, `OFF` skips it.

## Screenshots from the command line

`netvis --screenshot` opens a model exactly as the GUI does, waits until parsing,
layout and shape inference have finished, renders it into an offscreen buffer of
exactly the requested size, writes a PNG and exits. No window appears, and the
output does not depend on the display's HiDPI scale.

```sh
netvis --screenshot graph.png model.onnx                          # 1600x1000, whole window
netvis --screenshot canvas.png --canvas-only --size 1200x800 model.onnx
netvis --screenshot heat.png --view heatmap.netvis-view --fit model.onnx
```

| Flag | Meaning |
|---|---|
| `--screenshot <out.png>` | Output file; the name must end in `.png`. Written atomically through a temporary file next to it; an existing file is replaced only if it is a PNG (a symbolic link at the path is replaced, never written through). |
| `--size WxH` | Pixels, 64–8192 per side (default `1600x1000`). |
| `--view <file>` | Apply a view-state file saved with File → Save View State… |
| `--fit` | Fit the graph to the canvas even if the view file stores a camera. |
| `--home` | Show the view a freshly opened model has: 100% zoom at the model inputs. |
| `--canvas-only` | Capture only the graph canvas: no menus, tabs, panels or status bar. |
| `--show <list>` | What node boxes show: `none`, or any of `weights,attributes,names` (default `weights`). |
| `--theme dark\|light` | Colour theme (default `dark`). |
| `--timeout <s>` | Give up after this many seconds of loading (default 120, max 3600). |
| `--no-layout-cache` | Recompute the layout instead of using the layout cache. |
| `--help`, `-h` | Print the usage on stdout and exit 0. |

Exit codes: `0` written, `2` bad arguments, `3` the model failed to open or lay out
(or `--canvas-only` on a weights-only file), `4` bad view file, `5` timed out, `6`
OpenGL/window failure, `7` the PNG could not be written. The reason is on stderr.

A view file sets the camera, collapse state (`"collapse": "all"` works on any
model), edge routing, cost heatmap and metric, critical path, navigation mode,
selection and filters. Save one from the GUI, or write the keys you need by hand.
Model-specific keys (selection, collapse bitset, pins) apply only when the file's
`"model"` names the model being captured. A relative `"model"` is read relative to
the view file's own directory, and File → Save View State… writes the model
relative to the file when the model sits inside the file's directory, so a view
file can be committed next to its model and used from any checkout. A filter longer
than its box in the UI (64 bytes for the attribute filter, 256 for search and the
tensor table) is cut to fit, with a note on stderr. The camera is relative to the
canvas it was saved from, so add `--fit` when reusing a GUI-saved view at another
size. In the GUI, File → Load View State… changes the live view, including the
settings that are also saved preferences (edge routing, heatmap metric and scale,
cost heatmap, layer bands); the next time you change any View-menu setting, the
view as it then is, loaded values included, is saved as your defaults. `--screenshot`
never reads or writes preferences.

Screenshot mode ignores your saved preferences, recent files, `imgui.ini` and
installed plugins, so a command produces the same picture every time on the same
machine. Fonts and GL drivers differ between machines, so do not expect identical
pixels across them. `--canvas-only` output is identical run to run. Full-window
captures include the status bar's live load timings and so differ slightly; the
status bar shows the model's file name, never its absolute path, so a picture
does not depend on where the repository is checked out or leak your user name.
Full-window captures leave out the row of model tabs for now (it is drawn into an
implicit ImGui window that would otherwise sit on top of the canvas). For
before/after images of a layout change, pass `--no-layout-cache` so a layout
cached by another build cannot stand in for the new one.

A capture fits the whole graph into the requested size, so a large graph at the
default `1600x1000` is drawn below the zoom at which node labels appear (a 38-node
model shows unlabelled boxes). For a readable picture of a big model, ask for a
larger `--size`, collapse repeated blocks (`"collapse": "all"` in a view file), or
store a camera in a view file. Loading reads no weight payloads: the only bytes
read are the shape constants (at most 64 elements each) that ONNX shape inference
reads, exactly as in the GUI. An `8192x8192` capture peaks at about 600 MB.

It needs OpenGL 3.3 and a window system, though the window stays hidden. On
macOS run the binary inside the bundle
(`./build/release/netvis.app/Contents/MacOS/netvis`). On a Linux machine without
a display, use a virtual one: `xvfb-run -a netvis --screenshot ...`. On Windows
`netvis.exe` is a GUI-subsystem program: use `start /wait` and redirect stderr
(`2> err.txt`) to see messages and the exit code.

## Architecture

Three strictly separated layers; the view never touches parsers directly.

```
View (Dear ImGui)   — window, dockspace, graph canvas, panels, dialogs
      │  talks only to ModelSession
Engine              — ModelSession, LayoutEngine, CollapseTree, SearchIndex,
      │                ShapeInference, TensorStats, LayoutCache, JobSystem
Parsers → ir::Model — onnx/ tflite/ safetensors/ gguf/ pytorch/
```

- `core/` — `MappedFile`, bounds-checked `ByteReader`, `StringArena` (interned
  strings + 32-bit handles), `JobSystem` (thread pool + main-thread completion
  queue), `SmallVec`, FNV-1a hashing, `Result<T>` error handling.
- `ir::Model` — cache-friendly struct-of-arrays: POD nodes/values with 32-bit
  indices and interned string handles.

See `CONTRACTS.md` for the frozen interface contracts and `DECISIONS.md` for the
rationale behind every performance-relevant choice.

## Testing

`tools/gen_fixtures.py` (Python 3 stdlib only) hand-encodes tiny fixture models for
each format. The doctest suite covers each parser (asserting zero payload reads),
format detection, layout determinism, the pickle VM opcode set + allowlist
rejection, the mobile bytecode decoder (including per-byte truncation and
corruption sweeps), NPY export round-trip, and truncation resilience.

```sh
python3 tools/gen_fixtures.py tests/fixtures
ctest --preset core-only
```

### Sanitizers

The test suite runs clean under AddressSanitizer (+UBSan) and ThreadSanitizer:

```sh
cmake --preset asan  && cmake --build --preset asan  && ctest --preset asan
cmake --preset ubsan && cmake --build --preset ubsan && ctest --preset ubsan
cmake --preset tsan  && cmake --build --preset tsan  && ctest --preset tsan
```

## CI & releases

`.github/workflows/ci.yml` runs on every pull request and every push to master:
the ASan+UBSan and TSan sanitizer suites, a headless `core-only` build +
`ctest`, and a Release build of the full GUI app plus `ctest` on **Linux, macOS
and Windows** (`build + ctest (<runner>, app)`). The app job compiles the ImGui
app and the test suite with GCC, AppleClang and MSVC, so a break on any platform
turns the pull-request check red instead of surfacing when a release tag is
built. Linux is built twice: on `ubuntu-22.04` (GCC 11), the image the release
package is built on, and on `ubuntu-latest` (newest GCC). The job uses the same
setup steps and runner images as `package.yml` (kept in sync by hand), is
skipped on tag pushes because the package job builds the same app for the tag,
and does not gate releases.

Pushing a `vX.Y.Z` tag additionally builds the per-OS installers and publishes a
GitHub Release with them attached:

- **Windows** — NSIS installer (`.exe`)
- **macOS** — `.dmg` (drag `NetVis.app` into `/Applications`)
- **Linux** — portable `.zip`

```sh
git tag v1.2.0 && git push origin v1.2.0
```

To cut a release without a tag push (e.g. re-cutting a broken one), run the
**release-override** workflow from the Actions tab with an explicit version.
Packaging is driven by CPack; build one locally with:

```sh
cmake -B build -DNETVIS_VERSION=1.2.0 -DNETVIS_BUILD_TESTS=OFF
cmake --build build
cd build && cpack        # generator auto-selected per OS
```

## Non-goals (v1)

No model editing, no inference/execution, no web build, and no native `.so`/`.dll`
plugins — extensions stay declarative or WASM-sandboxed.

**Dequantization** is a non-goal as a *transform*: NetVis will not dequantize a
model, export dequantized payload, or expose dequantization to plugins. A bounded,
opt-in, **view-only** single-block preview inside the weight inspector is in scope
(#49) — it reads no more bytes than the inspector already does and produces no
artifact.

**TorchScript**: PyTorch Mobile `.ptl` archives open as graphs decoded from
`bytecode.pkl` (v6–v9; older bytecode does not record operator arity and gets
an exact op inventory instead). Desktop `torch.jit.save` archives still ship as
a best-effort op inventory until the `code/` front-end (#136) lands.

## License

NetVis is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE)
for the full text.

Releases up to and including `v0.9.5` were released under PolyForm Noncommercial
1.0.0; From `v0.9.6` onward, NetVis is under the Apache-2.0 Licence.
