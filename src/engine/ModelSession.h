// SPDX-License-Identifier: Apache-2.0
// engine/ModelSession.h — owns the loaded model + all derived engine state.
//
// DECISION (spec §3, §4): the single object the view talks to. It owns the mmap,
// the parsed ir::Model, the CollapseTree, the current LayoutResult, and the
// SearchIndex, and it drives the background job pipeline
//   mmap -> ParseJob -> (ShapeInferJob ∥ SearchIndexJob ∥ LayoutJob) -> done
// The main thread NEVER blocks: open_async() returns immediately; results land
// via JobSystem completion callbacks drained once per frame. A generation
// counter invalidates in-flight jobs when a new file is opened (spec §4).
//
// THREADING CONTRACT:
//  - All public methods here are called from the MAIN thread only.
//  - Background jobs operate on data they exclusively own until publication;
//    they check generation() before posting results to the main thread.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/JobSystem.h"
#include "core/MappedFile.h"
#include "engine/CollapseTree.h"
#include "engine/Layout.h"
#include "engine/SearchIndex.h"
#include "ir/IR.h"
#include "parsers/Parser.h"

namespace netvis {

/// Coarse pipeline stage, for the status bar and progressive UI.
enum class LoadStage : uint8_t {
  Empty,       // nothing loaded
  Mapping,     // mmap in progress
  Parsing,     // ParseJob running
  Laying,      // LayoutJob running (interactive already: skeleton shown)
  Enriching,   // shapes / search still filling in
  Ready,       // fully loaded
  Failed,      // load aborted; see ModelSession::error_message()
};

/// Per-stage timings in milliseconds, one field per stage of the load.
struct StageTimings {
  double mmap_ms = 0, parse_ms = 0, layout_ms = 0, shapes_ms = 0, search_ms = 0;
};

/// The single engine object the view talks to: owns the mapped file, the parsed
/// model, collapse state, the published layout and the search index, and drives
/// the background load pipeline. All public methods are main-thread only.
class ModelSession {
 public:
  /// Submits pipeline work to `jobs`, which must outlive the session.
  explicit ModelSession(JobSystem& jobs);
  ~ModelSession();  // in-flight jobs are dropped by their generation check

  ModelSession(const ModelSession&) = delete;             // owns the mapping
  ModelSession& operator=(const ModelSession&) = delete;

  /// Begin loading `path`. Non-blocking: bumps generation, cancels in-flight
  /// work, maps the file and starts the parse pipeline, then returns.
  void open_async(const std::string& path);

  /// Drain completed jobs and apply their results; call once per frame.
  void update();

  // --- State the view reads (main thread only) -------------------------------
  LoadStage stage() const { return stage_; }
  const std::string& error_message() const { return error_; }  // "" if none
  /// Fraction of the current stage, 0..1.
  float progress() const { return progress_.fraction(); }
  std::string progress_stage() const { return progress_.stage(); }
  const StageTimings& timings() const { return timings_; }
  const std::string& path() const { return path_; }

  /// Null until Parsing completes; owned by the session.
  const ir::Model* model() const { return model_.get(); }
  /// True once the parsed model carries a compute graph.
  bool has_graph() const { return model_ && model_->has_graph; }

  uint32_t current_graph() const { return current_graph_; }
  /// Dive into subgraph `graph_index` of the current model.
  void push_graph(uint32_t graph_index);   // dive into a subgraph
  void pop_graph();                        // back up the breadcrumb
  /// Breadcrumb of graph indices, outermost first.
  const std::vector<uint32_t>& graph_stack() const { return graph_stack_; }

  /// Collapse state; the mutable overload is for the view's block toggles.
  CollapseTree& collapse() { return collapse_; }
  const CollapseTree& collapse() const { return collapse_; }

  /// Null until the first LayoutJob completes; owned by the session.
  const LayoutResult* layout() const { return layout_.get(); }

  /// Toggle a group and request an incremental re-layout.
  void toggle_group(uint32_t group_index);

  /// Collapse every detected repeated-block group, then re-layout if the display
  /// list changed; a no-op when already collapsed or there are no groups.
  void collapse_all();
  /// Expand every detected group and re-layout if the view changed.
  void expand_all();

  /// Cancel an in-flight layout. Only meaningful while stage is Laying: sets the
  /// sink's cancel flag, and the worker's cancelled result is dropped on
  /// completion (stage -> Failed). A no-op in any other stage.
  void cancel_layout();

  /// Layout-cache switch: when off, layout jobs neither read nor write the
  /// persistent cache, so a before/after screenshot is never served a stale .nvl.
  /// On by default; takes effect for the next layout request.
  void set_layout_cache_enabled(bool enabled) { use_layout_cache_ = enabled; }
  bool layout_cache_enabled() const { return use_layout_cache_; }

  const SearchIndex& search() const { return search_; }

  /// The mapping; never null after the first open.
  const MappedFile& file() const { return *file_; }
  /// Directory of the mapped file, for resolving external data.
  std::string model_dir() const;  // directory of `path_`, for external_data

  /// Installed by the view so layout can measure label extents; until then a
  /// headless heuristic is used.
  /// The factory runs on the layout worker, once per layout job, and must not touch
  /// view state.
  void set_size_fn_factory(SizeFnFactory f) { size_fn_factory_ = std::move(f); }

  /// What node boxes show. A change re-lays out the current graph, because the boxes
  /// change size; setting the same options again does nothing.
  void set_content_options(NodeContentOptions o);
  NodeContentOptions content_options() const { return content_options_; }

  /// Bumped on every open; in-flight jobs compare it before publishing.
  uint64_t generation() const { return generation_; }

  /// Bumped on the main thread whenever background enrichment mutates the
  /// published model in place (currently ONNX shape inference). The model pointer
  /// and generation do NOT change, so derived state must fold this into its
  /// rebuild key or it keeps serving a pre-inference result.
  uint64_t enrich_generation() const { return enrich_generation_; }

  /// Bump after a plugin reload changed the Registry table: derived state routed
  /// through it goes stale, and folding this into the rebuild key forces a rebuild
  /// without reparsing the file.
  void invalidate_derived() { ++enrich_generation_; }

 private:
  JobSystem& jobs_;  // the pipeline runs here

  bool superseded(const LayoutResult& l) const;  // no longer what the view asks for

  // --- Owned model state (main thread; mutated only via completions) ---------
  // shared_ptr, not a bare MappedFile: parse/search/shape jobs read the mapping
  // off the main thread, and a reopen would otherwise munmap it under a live
  // worker. Each job captures a snapshot, so the mapping outlives the job.
  std::shared_ptr<MappedFile> file_ = std::make_shared<MappedFile>();
  std::unique_ptr<ir::Model> model_;  // null before parsing
  // The file actually mmap'd: equals path_ for a plain file, but for a CoreML
  // .mlpackage it is the resolved inner model.mlmodel, so model_dir() lands on
  // the bundle's Data/com.apple.CoreML/ and external-data resolution finds the
  // weights. Set in open_async.
  std::string map_path_;
  CollapseTree collapse_;  // repeated-block detection and expand state
  std::unique_ptr<LayoutResult> layout_;  // latest published layout
  SearchIndex search_;

  std::string path_;   // as requested by open_async()
  std::string error_;  // last failure
  LoadStage stage_ = LoadStage::Empty;
  StageTimings timings_;
  ProgressSink progress_;  // progress and cancel flag shared with workers

  uint32_t current_graph_ = 0;
  std::vector<uint32_t> graph_stack_;

  SizeFnFactory size_fn_factory_;    // label measurement, installed by the view
  NodeContentOptions content_options_;
  uint64_t generation_ = 0;          // bumped on every open; invalidates jobs
  uint64_t enrich_generation_ = 0;   // see enrich_generation()
  bool use_layout_cache_ = true;     // see set_layout_cache_enabled()
  // True from an ONNX shape job's submission until its generation-checked
  // completion runs. Layout completions pick Enriching-vs-Ready from this rather
  // than stage_, which lost a race when inference beat the first layout.
  bool shapes_pending_ = false;

  void request_layout();  // layout for the current collapse view

  // Shared tail of toggle_group/collapse_all/expand_all: re-layout iff the
  // display list changed.
  void relayout_if_changed(bool display_changed);
};

}  // namespace netvis
