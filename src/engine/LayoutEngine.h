// SPDX-License-Identifier: Apache-2.0
// engine/LayoutEngine.h — computes a LayoutResult for a collapse view.
//
// DECISION (spec §7.2): pure function of (graph, collapse view, node sizes) ->
// LayoutResult. No GUI dependency: node sizes are passed in (measured by the
// view from font metrics) so layout runs headless on a worker thread and in
// tests. Deterministic: identical inputs -> identical positions (spec §2.7).
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

#include "core/JobSystem.h"
#include "engine/CollapseTree.h"
#include "engine/Layout.h"
#include "engine/NodeContent.h"
#include "ir/IR.h"

namespace netvis {

/// Measures a display node's box. Provided by the view from font metrics; tests use
/// a headless default sized from the label.
using SizeFn = std::function<Vec2(const DisplayNode&)>;

/// Makes the SizeFn for one layout job, so per-graph lookups are built once.
using SizeFnFactory = std::function<SizeFn(const ir::Model&, uint32_t graph_index,
                                           const CollapseTree&, NodeContentOptions)>;

/// Tuning knobs for the layered pass.
struct LayoutParams {
  float rank_sep = 60.0f;   // vertical gap between layers (Netron-like flow)
  float node_sep = 30.0f;   // horizontal gap between nodes in a layer
  int barycenter_sweeps = 4;// down + up sweeps budget (spec §7.2.3)
  uint32_t style = 0;       // copied to LayoutResult::style; the sizes come from SizeFn
};

/// True when `n` is a constant/initializer source: it consumes nothing, or its op
/// categorizes as OpCategory::Tensor. Shared with the view's "hide constants" toggle,
/// so the canvas and the layout cannot disagree about what is a constant.
bool node_is_const_source(const ir::Model& m, const ir::Node& n);

/// Pure function of (graph, collapse view, node sizes), so identical inputs give
/// identical positions. `progress` is optional and polled for progress and cancel.
LayoutResult compute_layout(const ir::Model& model, uint32_t graph_index,
                            const CollapseTree& collapse, const SizeFn& size_fn,
                            const LayoutParams& params = {},
                            ProgressSink* progress = nullptr);

/// The world point a freshly opened graph should show: the centre of the topmost
/// nodes fed by a model input, or of the first layer when the graph has no inputs.
/// `layout` must be the layout of `collapse`'s current display list.
Vec2 opening_anchor(const ir::Graph& g, const CollapseTree& collapse,
                    const LayoutResult& layout);

}  // namespace netvis
