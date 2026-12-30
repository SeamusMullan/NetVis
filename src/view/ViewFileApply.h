// SPDX-License-Identifier: Apache-2.0
// view/ViewFileApply.h — apply a parsed .netvis-view file to a live tab (#56, #170).
//
// The FORMAT, the parse policy and the "which parts apply to this model?" overlay
// are core (engine/ViewFile.h) and unit-tested. This file is the thin, ImGui-side
// half that moves the result into ViewState and ModelSession. It is shared by
// File > Load View State and by `netvis --screenshot --view`, so the two cannot
// disagree about what a view file means.
//
// WHY PHASES. Some steps change the session (push_graph into a subgraph, a
// collapse change) and queue a layout. A layout worker reads the collapse state
// while it runs, so mutating it under a running layout is a data race, and two
// in-flight layouts in one generation publish in completion order. Every
// session-mutating step therefore runs only when the tab's pool is IDLE, which is
// what makes the screenshot path free of both hazards (and interactive Load View
// State safer). The model-independent half applies at once; the model-specific
// half waits for the pool. In the normal interactive case the pool is already
// idle and the whole load completes in the one call, exactly as the old
// synchronous loader did.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "engine/ViewFile.h"

namespace netvis {

struct ViewState;    // view/App.h
class ModelSession;  // engine/ModelSession.h

// ViewApplyOutcome, view_file_outcome_text and view_load_toasts (what the user is told)
// are core: engine/ViewFile.h.

/// How far a view-file load has got.
enum class ViewStep : uint8_t {
  Pending,  // waiting for the pool to go idle; call again next frame
  Done,     ///< Every applicable part of the file has been applied.
  Aborted,  // the tab's model changed underneath; nothing further was applied
};

/// The state of one in-progress .netvis-view load.
struct ViewFileApplier {
  enum class Phase : uint8_t { Agnostic, Dive, Specific, Done };

  ViewFile file;  ///< The parsed file being applied.
  std::vector<std::string> notes;   // what was ignored and why (parse warnings first)
  uint64_t generation = 0;          // the session generation this load was started against
  bool has_model = false;           // session.model() != nullptr at creation
  bool same_model = false;          // the file's "model" is the live model (also resolved
                                    // against the file's own directory, see same_model_path)
  Phase phase = Phase::Agnostic;  ///< The phase step_view_file is working in.
  ViewApplyOutcome outcome = ViewApplyOutcome::NoModel;  ///< Load result.
};

/// `notes` seeds ViewFileApplier::notes, typically the parse warnings.
ViewFileApplier make_view_file_applier(const ViewFile& f, std::vector<std::string> notes,
                                       const ModelSession& s);

/// Advance the load as far as it can go. `jobs_idle` is the tab's JobSystem::idle(),
/// sampled by the caller AFTER session.update(). Main thread only.
ViewStep step_view_file(ViewFileApplier& a, ViewState& vs, ModelSession& s, bool jobs_idle);

/// The model-independent half: camera, toggles, edge routing, heatmap metric/scale,
/// filters and navigation intent; touches no session state, so it may run at any
/// time. Filters are written WITHOUT their attr_filter_key, so the Properties panel
/// drops a restored attribute filter until the Specific phase pins it.
void apply_view_file_agnostic(const ViewFile& f, ViewState& vs);

}  // namespace netvis
