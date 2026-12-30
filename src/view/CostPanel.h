// SPDX-License-Identifier: Apache-2.0
// view/CostPanel.h — analyzer / cost-report view surface (v0.3.0 analyzer mode).
//
// Module-private to view/. Mirrors the GraphNav pattern: the heavy work
// (compute_cost) lives in the engine and is rebuilt lazily/keyed by
// ensure_cost(); this file is pure ImGui + reading the published CostReport, so
// the view never includes a parser and never reads a payload. The cost-heatmap
// overlay mirrors DiffPanel's DiffTint: GraphCanvas consults cost_tint_for_display
// at the header-color and low-LOD blob sites and overrides the category color
// when the heatmap toggle is on.
#pragma once

#include <cstdint>

#include "imgui.h"

#include "engine/HeatmapGradient.h"

namespace netvis {

class App;  // forward; defined in view/App.h

inline ImU32 rgba8_to_imu32(const Rgba8& c) {
  return IM_COL32(c.r, c.g, c.b, c.a);
}
inline Rgba8 imu32_to_rgba8(ImU32 c) {
  return Rgba8{static_cast<uint8_t>((c >> IM_COL32_R_SHIFT) & 0xFF),
               static_cast<uint8_t>((c >> IM_COL32_G_SHIFT) & 0xFF),
               static_cast<uint8_t>((c >> IM_COL32_B_SHIFT) & 0xFF),
               static_cast<uint8_t>((c >> IM_COL32_A_SHIFT) & 0xFF)};
}

/// [min,max] of the SELECTED heatmap metric over the SAME aggregation unit the tint
/// uses (per display node), so a collapsed group and a leaf share one scale.
/// valid == false when no display node yields a known non-zero value; double so
/// fractional arithmetic intensity is representable.
struct HeatmapRange {
  bool valid = false;      ///< False when no display node has a known value.
  double min_value = 0.0;  ///< Lowest metric value across the display nodes.
  double max_value = 0.0;  ///< Highest metric value across the display nodes.
};
/// O(display nodes). The tint and the legend both read this so they cannot diverge
/// (the v0.3.1 group-scale bug was exactly such a divergence).
HeatmapRange heatmap_range(App& app);

/// Canvas overlay — call from draw_graph_canvas while its draw list is active,
/// AFTER the nodes. No-op when the heatmap toggle is off or the range is invalid.
void draw_heatmap_legend(App& app);

/// Rebuild App.view().cost if stale, keyed on generation() + current_graph() +
/// collapse_hash() so it recomputes on reopen, subgraph dive and expand/collapse.
/// Leaves cost null until a model with resolved shapes is published; cheap enough
/// to call once per frame from App::frame().
void ensure_cost(App& app);

/// Color ramps by log10(node flops) between the report's known min/max (cool =
/// cheap, hot = expensive); a flops_known==false node gets neutral "unknown" gray.
/// {active=false} when the toggle is off, there is no report, or the index is out
/// of range.
struct CostTint {
  bool active = false;  ///< False when no tint applies to the node.
  ImU32 color = 0;      ///< The tint color, when active.
};
/// The cost-heatmap tint for one display node.
CostTint cost_tint_for_display(App& app, int32_t display_id);

/// Draw the cost section INTO the currently-open Properties panel (not a standalone
/// window): the selected node's costs, a collapse GROUP's per-instance and rolled-up
/// totals, and at the bottom the model totals, quant-coverage table, a "shapes
/// unresolved: k/N nodes" honesty line and the heatmap toggle. Reads only
/// App.view().cost plus the current selection.
void draw_cost_section(App& app);

/// The "Analyzer" window: computed costs, memory and quantization.
void draw_analyzer_panel(App& app);

/// Sortable, virtualized per-node cost table (graph mode only): op, name, FLOPs,
/// params, weight bytes, activation bytes. Renders only visible rows via
/// ImGuiListClipper (O(visible), safe at 100k nodes); a click selects that IR node
/// and flies to it. No-op without a graph-mode report; never reads a payload.
void draw_cost_table(App& app);

}  // namespace netvis
