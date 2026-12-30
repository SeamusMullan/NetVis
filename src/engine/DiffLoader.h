// SPDX-License-Identifier: Apache-2.0
// engine/DiffLoader.h — loads + diffs COMPARISON models against the primary.
//
// DECISION (v0.2.0 model diff): the view must never include a parser
// (view -> engine -> parsers, per CONTRACTS.md / DECISIONS.md). So the async
// load of the comparison models and the diff computation live here, in the
// engine. The view (DiffPanel) drives this through add_comparison() and reads
// results, mirroring how it drives ModelSession.
//
// v0.9.1b (#36) — N-WAY. This used to hold exactly one comparison. A quant ladder
// (fp32 -> int8 -> int4) needs several at once, so it now holds up to
// kMaxComparisons of them, each an independent Comparison with its OWN mapping,
// model, diff, state and token. Every comparison is diffed against the SAME
// primary, never against each other: the primary is the fixed baseline and the
// ladder is read as a column per comparison. Cross-comparison diffs would need
// N^2 results and have no obvious baseline, so they are out of scope.
//
// The pre-#36 single-comparison surface is retained and now means "the ACTIVE
// comparison" — the one driving the graph tint. That keeps GraphCanvas and the
// tint path unchanged: there is still exactly one set of node colors on screen.
//
// LIFETIME/RACE (unchanged, now per comparison): the comparison model is held by
// shared_ptr<const ir::Model> and the worker that computes the diff captures that
// shared_ptr, so the model stays alive for the whole job even if a newer load
// replaces the published one. A monotonic token PER COMPARISON SLOT guards
// completions: only the newest load into a slot publishes. The diff job reads
// only fingerprint/topology data (never shape/dtype), so it does not race the
// primary session's in-flight shape inference. Uses its OWN JobSystem (passed by
// App as a SECOND system) so its generation counter cannot cross-cancel the
// primary ModelSession's in-flight jobs.
//
// SLOT STABILITY: a comparison's index is stable for its lifetime except across
// remove_comparison(), which compacts. Callers must not cache an index across a
// removal — re-read it from the panel's own selection state.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/JobSystem.h"
#include "core/MappedFile.h"
#include "engine/ModelDiff.h"
#include "ir/IR.h"

namespace netvis {

class ModelSession;  // primary session (read-only here)

/// Lifecycle state of one comparison slot.
enum class DiffLoadState : uint8_t { Empty, Loading, Ready, Failed };

/// Cap on simultaneous comparisons: each holds a full mapping and parsed model.
constexpr size_t kMaxComparisons = 3;

/// Owns the comparison models and their diffs. Main-thread-only public API, like
/// ModelSession; one instance owned by App for the whole run.
class DiffLoader {
 public:
  /// Schedules every load and diff on `jobs`, a system of its own so its
  /// generation counter cannot cross-cancel the primary session's jobs.
  explicit DiffLoader(JobSystem& jobs);
  ~DiffLoader();  // drops every slot, retiring their tokens

  DiffLoader(const DiffLoader&) = delete;             // slots own mappings
  DiffLoader& operator=(const DiffLoader&) = delete;

  // --- N-way surface (#36) ---------------------------------------------------

  size_t comparison_count() const { return comps_.size(); }

  /// Append `path` as an additional comparison against the primary's CURRENT
  /// graph; non-blocking, snapshotting graph index, generation and session
  /// identity per slot. False when already at kMaxComparisons.
  bool add_comparison(const ModelSession& primary, const std::string& path);

  /// Replace slot `i`; bumps its token so any in-flight load into it is dropped.
  void reload_comparison(size_t i, const ModelSession& primary,
                         const std::string& path);

  /// Drop slot `i`; later slots COMPACT down, so indices are not stable across a
  /// removal, and the active index is kept in range. Out of range is a no-op.
  void remove_comparison(size_t i);

  /// The slot driving the graph tint and the single-comparison accessors below;
  /// always < comparison_count(), or 0 when there are none.
  size_t active_comparison() const { return active_; }
  void set_active_comparison(size_t i);  // out of range is a no-op

  /// Per-slot accessors, all bounds-checked: an out-of-range index yields the
  /// empty/neutral value (Empty state, nullptr, empty string), never UB — the
  /// panel holds a selection index across frames.
  DiffLoadState state_of(size_t i) const;
  const std::string& error_of(size_t i) const;
  const std::string& path_of(size_t i) const;
  const ir::Model* model_of(size_t i) const;
  const ModelDiffResult* diff_of(size_t i) const;
  /// The primary snapshot this slot was diffed against; all three, not the graph
  /// index alone, identify it.
  uint32_t primary_graph_of(size_t i) const;
  uint64_t primary_generation_of(size_t i) const;
  const ModelSession* primary_session_of(size_t i) const;
  bool active_of(size_t i) const;

  /// The slot's mapping: only DiffLoader owns model B's mmap. Valid until the
  /// slot is reloaded or removed, so a worker outliving that needs its own
  /// mapping; out of range yields a default-constructed (invalid) MappedFile.
  const MappedFile& file_of(size_t i) const;
  const std::string& model_dir_of(size_t i) const;

  /// An owning handle on slot `i`'s model, so a decode can outlive a
  /// remove_comparison(). The MAPPING is not covered — MappedFile is move-only and
  /// dies with the slot, so open your own mapping of path_of(i) instead.
  std::shared_ptr<const ir::Model> model_ptr_of(size_t i) const {
    const Comparison* c = slot(i);
    return c ? c->model : nullptr;
  }

  // --- Single-comparison surface == the ACTIVE slot --------------------------
  // Pre-#36 API, unchanged in meaning for the one-comparison case.

  /// Clear ALL comparisons and load `path` as the only one.
  void load_comparison(const ModelSession& primary, const std::string& path);

  /// Drain every slot's completions; once per frame, after ModelSession::update().
  void update();

  void clear();  // exit diff mode

  /// Loader-wide matching strategy: showing a ladder whose rungs matched
  /// differently would make the columns incomparable.
  DiffMatch match() const { return match_; }
  /// Re-diffs every already-loaded slot inline, no reload; a no-op when unchanged.
  void set_match(DiffMatch m);

  DiffLoadState state() const { return state_of(active_); }
  const std::string& error() const { return error_of(active_); }
  const std::string& path() const { return path_of(active_); }
  const ir::Model* model() const { return model_of(active_); }

  /// Null until the active slot is Ready.
  const ModelDiffResult* diff() const { return diff_of(active_); }

  /// The view may tint only when this equals the primary's current graph and the
  /// node index is in range (push_graph/pop_graph can invalidate it).
  uint32_t primary_graph() const { return primary_graph_of(active_); }

  /// The view must also require this to equal the primary's live generation(): a
  /// graph-index match alone is not enough, because current_graph_ resets to 0 on
  /// every open, so a reloaded primary would be tinted with stale status.
  uint64_t primary_generation() const { return primary_generation_of(active_); }
  bool active() const { return active_of(active_); }

  /// Pointer identity only, never dereferenced — with multi-model tabs each has
  /// its own session and generation counters all start at 0, so a graph+generation
  /// match does not identify the model. App clears the diff when the tab closes.
  const ModelSession* primary_session() const {
    return primary_session_of(active_);
  }

 private:
  // Non-copyable (MappedFile is move-only) and held by unique_ptr, so a vector
  // resize can never move a slot a completion lambda is writing through.
  struct Comparison {
    MappedFile file;
    std::string model_dir;
    std::shared_ptr<const ir::Model> model;  // shared with diff jobs
    std::unique_ptr<ModelDiffResult> diff;
    ProgressSink progress;

    DiffLoadState state = DiffLoadState::Empty;
    std::string error;
    std::string path;
    uint32_t primary_graph = 0;  // snapshotted at load time
    uint64_t primary_generation = UINT64_MAX;
    const ModelSession* primary_session = nullptr;
    uint64_t token = 0;  // newest load into THIS slot wins
  };

  void start_load(Comparison& c, const ModelSession& primary,
                  const std::string& path);
  void rediff(Comparison& c);  // inline, main-thread; used by set_match

  Comparison* slot(size_t i) { return i < comps_.size() ? comps_[i].get() : nullptr; }
  const Comparison* slot(size_t i) const {
    return i < comps_.size() ? comps_[i].get() : nullptr;
  }

  JobSystem& jobs_;
  std::vector<std::unique_ptr<Comparison>> comps_;
  size_t active_ = 0;
  DiffMatch match_ = DiffMatch::NameThenTopology;  // loader-wide
};

}  // namespace netvis
