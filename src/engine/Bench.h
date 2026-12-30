// SPDX-License-Identifier: Apache-2.0
// engine/Bench.h — the benchmark + perf-regression harness (#97).
//
// DECISION (v0.9.3, Pillar 2 of docs/v1.0-plan.md): NetVis claims instant
// multi-GB open and smooth 100k-node graphs. Until now nothing measured either
// claim — the README's performance table has no reproducing script in the repo,
// so its numbers cannot be checked or defended. This harness is the first task
// of the optimization pillar because #98–#101 cannot prove anything without it,
// and because it must exist BEFORE the v0.9.5 parsers so each one is measured as
// it lands.
//
// WHY IT IS HEADLESS AND SYNCHRONOUS. Every engine hot path — CollapseTree::build,
// compute_layout, infer_shapes_ext, compute_cost — is already a pure synchronous
// function that takes no JobSystem. Calling them directly (the way ReportJson's
// report_file already does) gives the harness single-threaded determinism for
// free: no thread-pool scheduling noise, no completion-queue ordering, nothing to
// make a run irreproducible. Going through ModelSession would buy nothing and
// add exactly the variance a regression gate must not have.
//
// WHAT IT DELIBERATELY DOES NOT MEASURE. A real rendered frame needs a GL context
// and a window, which CI does not have. Rather than fake a frame or skip the
// render pillar, the harness measures the part of the render cost that is pure
// and is the actual scaling risk: the per-frame scans over the layout that are
// O(TOTAL boxes/edges) rather than O(visible) (GraphCanvas hit-test, edge draw,
// search pulse). `visible_scan_ms` is a PROXY and is named and documented as
// one — it is not a frame time and must never be reported as fps.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/Result.h"
#include "engine/Layout.h"
#include "ir/IR.h"

namespace netvis {

/// Schema tag for the emitted JSON. Bump it when a field's MEANING changes: the
/// gate keys on it and must refuse a baseline written under a different schema.
/// v2 (#154) adds a full host description, so a v1 baseline is not comparable.
inline constexpr const char* kBenchSchema = "netvis.bench.v2";

// --- Synthetic model generation ---------------------------------------------
//
// The fixture ladder is SYNTHETIC, not a downloaded model. A gate that depends on
// fetching a real multi-GB checkpoint is a gate that breaks in CI, and a
// committed 100k-node fixture would be a huge binary in the repo. Generation is
// deterministic from `seed`, so the same spec always produces byte-identical
// structure and any timing change is a code change, not an input change.
/// Specification of one synthetic chain model for the fixture ladder.
struct SyntheticSpec {
  uint32_t nodes = 1000;        ///< approximate node count (see note below)
  uint32_t branch = 2;          ///< fan-out per node; 1 => a pure chain
  uint32_t block_size = 0;      ///< >0 => emit repeated identical blocks of this
                                /// size, so CollapseTree has something to collapse
                                /// (the 100k case is only fast BECAUSE of collapsing)
  uint64_t seed = 1;            ///< Base seed; fixes the generated structure.
  bool with_shapes = true;      ///< populate ValueInfo shapes so cost/shape-infer
                                /// have real work rather than honest-unknowns
};

/// Build a deterministic synthetic graph from a spec. The node count is
/// approximate (the generator rounds to whole blocks when block_size > 0); the
/// realized counts are reported in BenchResult and the gate compares against those.
ir::Model make_synthetic_model(const SyntheticSpec& spec);

// --- Measurement -------------------------------------------------------------

/// One timed stage. `ms` is the MEDIAN across repeats, not the mean: a single
/// scheduler hiccup on a shared CI runner would otherwise flag noise as a regression.
struct BenchStage {
  std::string name;      ///< Frozen stage name, matched by the gate.
  double ms = 0.0;       ///< Median stage time across repeats.
  double min_ms = 0.0;   ///< fastest observed repeat
  double max_ms = 0.0;   ///< slowest observed repeat
  uint32_t repeats = 0;  ///< Number of timed repeats.
};

/// One rung of the ladder: every stage timed against one model, plus the
/// structural counts the timings must be read against.
struct BenchCase {
  std::string label;             ///< "synthetic-1k", "synthetic-100k", a file name
  uint32_t ir_nodes = 0;         ///< Nodes in the IR graph.
  uint32_t ir_edges = 0;         ///< Distinct producer->consumer IR edges.
  uint32_t display_nodes = 0;    ///< after collapse — the number layout actually sees
  uint32_t layout_boxes = 0;     ///< after clone/dummy expansion; may exceed display
  std::vector<BenchStage> stages;  ///< Timed stages, in emission order.
  uint64_t peak_rss_bytes = 0;   ///< 0 => the platform counter was unavailable
};

// Stage names are FROZEN: the gate matches baseline to current by (case label,
// stage name), so a renamed stage silently drops out of the comparison. Adding a
// stage is safe; renaming one is not.
//
/// #100: MappedFile::open alone, for real model files only — the number behind the
/// claim that opening a 5 GB model costs what a 5 MB one does. NOT a cold-open
/// figure: a process cannot drop its own page cache, so pages stay warm.
inline constexpr const char* kStageMmap = "mmap";
inline constexpr const char* kStageParse = "parse";  ///< Full model parse.
inline constexpr const char* kStageCollapse = "collapse";  ///< Collapse build.
inline constexpr const char* kStageShapes = "shape_infer";  ///< Shape infer.
inline constexpr const char* kStageLayout = "layout";  ///< Layout computation.
inline constexpr const char* kStageCost = "cost";  ///< Cost analysis.
inline constexpr const char* kStageVisibleScan = "visible_scan";  ///< Scan proxy.
/// #99: the same sweep at a ZOOMED-IN viewport. Both are gated: the spatial index
/// only wins below roughly a quarter of the world, so the wide view alone would
/// report the optimization as a regression and the zoomed view alone would hide one.
inline constexpr const char* kStageVisibleScanZoomed = "visible_scan_zoomed";

/// What one harness run measures.
struct BenchOptions {
  /// Median-of-N. 5 rejects a single outlier yet keeps the 100k rung in CI budget.
  uint32_t repeats = 5;
  /// The ladder. Empty => the default 1k/10k/100k rungs.
  std::vector<SyntheticSpec> ladder;
  /// Optional real model files to time end-to-end alongside the synthetic ladder.
  std::vector<std::string> model_paths;
  /// Skip the 100k rung; the gate then compares only the rungs actually present.
  bool quick = false;
};

/// Parse the bench CLI flags out of argv: `--bench`, `--bench-quick`,
/// `--bench-repeats=N` (clamped to [1, 999]; 0 would divide by zero in the median),
/// `--bench-model=<path>` (repeatable). Unrecognized arguments are ignored, so the
/// GUI binary can share this parser; living here keeps the two entry points in step.
BenchOptions parse_bench_args(int argc, char** argv);

/// True if any argument selects benchmark mode.
bool wants_bench(int argc, char** argv);

/// Run every rung. Synchronous, single-threaded, no JobSystem, no GL; deterministic
/// for a fixed spec and repeat count. The layout stage must measure compute_layout
/// itself, NOT ModelSession's cached path, which would report a cache hit as a
/// layout speedup.
Result<std::vector<BenchCase>> run_bench(const BenchOptions& options);

/// Serialize results to the gate's JSON (nlohmann::ordered_json, like ReportJson).
/// Carries kBenchSchema, the build type and a host description, so a baseline can be
/// rejected as incomparable AND say which two machines were involved (#154).
std::string build_bench_json(const std::vector<BenchCase>& cases);

// --- The render-cost proxy ---------------------------------------------------
//
/// Time the O(total) box hit-test and edge-cull sweeps over a layout, for a camera
/// showing `visible_fraction` of the world; returns the median. This is the number
/// that must NOT grow with total node count once #99 lands. Pure over
/// LayoutResult — no GL, no ImGui, no view code — so CI can run it headlessly.
double visible_scan_ms(const LayoutResult& layout, double visible_fraction,
                       uint32_t repeats);

}  // namespace netvis
