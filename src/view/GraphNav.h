// SPDX-License-Identifier: Apache-2.0
// view/GraphNav.h — graph-navigation view state + display-space masks (v0.2.0).
//
// Module-private to view/. Holds the navigation UI state (highlight, focus,
// op-category filter) and the derived per-display-node masks the canvas reads to
// dim/cull boxes and edges. The heavy lifting (adjacency BFS) is done by the
// engine's GraphAdjacency; this layer only translates IR-node reachability into
// display-node masks and owns the transient UI toggles.
//
// STATE INVALIDATION: masks are indexed by DISPLAY-node id, which is rebuilt by
// CollapseTree on toggle_group / push_graph / pop_graph. So the mask cache key
// includes (generation, current_graph, collapse_hash, selection, mode, hops,
// filter). ensure_nav() rebuilds adjacency + ir<->display maps + masks whenever
// that key changes — never trusting a stale mask against a shifted display list.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "imgui.h"  // ImVec2 (draw_pinned_strip signature)

#include "engine/GraphAdjacency.h"
#include "engine/OpCategory.h"

namespace netvis {

class App;  // forward; defined in view/App.h

/// What the canvas dims or hides for graph navigation.
enum class NavMode : uint8_t {
  None,       // no highlight/focus overlay
  Highlight,  // dim non-connected nodes, keep all visible
  Focus,      // cull nodes outside the selected neighborhood
};

/// A named bookmark: a saved camera pose + selection to jump back to. Camera is raw
/// world-space pan/zoom; selection is an IR node index (stable across collapse
/// rebuilds) or -1. Transient: not persisted across sessions.
struct Bookmark {
  std::string name;  ///< User-visible name.
  float pan_x = 0.0f, pan_y = 0.0f;  ///< Camera pan in world space.
  float zoom = 1.0f;  ///< Camera zoom factor.
  int32_t ir_node = -1;   // selected node at save time, or -1
};

/// All navigation UI + derived mask state. Owned by ViewState via unique_ptr.
struct GraphNavState {
  NavMode mode = NavMode::None;  ///< Which overlay is active.
  uint32_t hops = UINT32_MAX;  // neighborhood radius (UINT32_MAX = transitive)
  bool follow_preds = true;    // include fan-in
  bool follow_succs = true;    // include fan-out

  /// Op-category filter: bit c set => category c is VISIBLE. Default all visible.
  uint32_t category_mask = 0xFFFFFFFFu;
  bool filter_active = false;  // true when category_mask != all

  /// Path-between endpoints as STABLE IR node indices (never display ids, which a
  /// collapse/expand invalidates). -1 == unset. Folded into the mask cache key.
  int32_t path_a = -1;
  int32_t path_b = -1;  ///< Second path endpoint; -1 == unset.
  /// True when both path endpoints are set.
  bool path_active() const { return path_a >= 0 && path_b >= 0; }

  /// Browser-style focus history as IR node indices (stable across display rebuilds).
  /// focus_pos is the current position; a new focus truncates any forward tail.
  std::vector<uint32_t> focus_hist;
  int32_t focus_pos = -1;         // -1 == empty
  uint32_t focus_last_ir = UINT32_MAX;  // last recorded IR node (change detector)

  /// Sticky pins: IR node indices kept visible in a screen-edge strip. Overlay only.
  std::vector<uint32_t> pinned;

  /// Saved camera+selection poses for THIS tab's model.
  std::vector<Bookmark> bookmarks;
  bool show_bookmarks = false;  ///< Bookmark panel visibility.

  bool show_legend = false;  // #13 op-type legend/filter panel

  /// The (generation, graph) the IR-index collections above were populated against;
  /// ensure_nav() clears them when either changes. UINT*_MAX == not yet bound.
  uint64_t owner_generation = UINT64_MAX;
  uint32_t owner_graph = UINT32_MAX;  ///< Graph the collections were built on.

  // --- Derived, rebuilt by ensure_nav(); indexed by display-node id ----------
  /// dim[i]: de-emphasize node/edge i (Highlight / filter). hidden[i]: cull it
  /// entirely (Focus / filter-hide).
  std::vector<uint8_t> dim;
  std::vector<uint8_t> hidden;  ///< Cull flag per display node.

  /// Engine adjacency over the CURRENT graph, rebuilt on a graph/generation change.
  std::shared_ptr<GraphAdjacency> adj;

  // Cache key of the last successful rebuild (see the header note).
  uint64_t key_generation = UINT64_MAX;
  uint32_t key_graph = UINT32_MAX;  ///< Graph at the last rebuild.
  uint64_t key_collapse = UINT64_MAX;  ///< Collapse hash at the last rebuild.
  int32_t key_selection = -1;  ///< Selection at the last rebuild.
  NavMode key_mode = NavMode::None;  ///< Nav mode at the last rebuild.
  uint32_t key_hops = 0;  ///< Hop count at the last rebuild.
  uint32_t key_category = 0;  ///< Category mask at the last rebuild.
  int32_t key_path_a = -1;  // #15: path endpoints folded into the mask cache key
  int32_t key_path_b = -1;  ///< Second path endpoint at the last rebuild.
  // follow_preds<<1 | follow_succs at last rebuild — both drive the neighborhood
  // mask, so a toggle must invalidate the cache (else masks stay stale).
  uint8_t key_follow = 0;
  bool key_valid = false;  ///< False until the first successful rebuild.

  /// True when any overlay (mode, filter or path) is active.
  bool any_overlay() const {
    return mode != NavMode::None || filter_active || path_active();
  }
};

/// Rebuild adjacency + masks if the nav cache key changed; cheap no-op otherwise. Call
/// once per frame from App::frame() BEFORE draw_graph_canvas, main thread only.
void ensure_nav(App& app);

/// Draw the nav control widgets (mode toggles, hop slider, category filter menu).
void draw_nav_controls(App& app);

/// Fly to the display node for `ir_node`; if it is hidden in a collapsed group, flies to
/// the group.
void nav_jump_to_ir_node(App& app, uint32_t ir_node);
/// Fly to the display node that produces a value; a no-op when it has none.
void nav_jump_to_value_producer(App& app, uint32_t value_index);
/// Fly to the centroid of the display nodes that consume a value; a no-op when none do.
void nav_jump_to_value_consumers(App& app, uint32_t value_index);

/// Record `ir_node` as the newest focus, truncating any forward tail. A no-op when it
/// equals the current focus or a back/forward step is in progress.
void nav_record_focus(App& app, uint32_t ir_node);
/// Step back through focus history; flies to the node and selects it. No-op at the end.
void nav_focus_back(App& app);
/// Step forward through focus history; flies to the node and selects it. No-op at the end.
void nav_focus_forward(App& app);
/// Whether the focus history can step back. Non-const: App::view() has no const overload.
bool nav_focus_can_back(App& app);
/// Whether the focus history can step forward. Non-const, as above.
bool nav_focus_can_forward(App& app);

/// Toggle `ir_node` in the pin set (add if absent, remove if present).
void nav_toggle_pin(App& app, uint32_t ir_node);
/// Draw the pinned-node strip along the canvas's top edge. Clicking a chip flies to that
/// node; an "x" removes the pin. No-op when the pin set is empty.
void draw_pinned_strip(App& app, ImVec2 canvas_origin, ImVec2 canvas_size);
/// Whether screen point `p` lies on a pinned chip: the rectangles draw_pinned_strip draws
/// and clicks. The strip acts on the press while the canvas selects on release (#158), so
/// the canvas must not treat that press as its own. False when nothing is pinned.
bool pinned_strip_hit(App& app, ImVec2 canvas_origin, ImVec2 canvas_size, ImVec2 p);

/// Draw the bookmark panel (save the current view, jump to or delete saved ones).
void draw_bookmarks_panel(App& app);

/// The op-category colour key. Clicking a row toggles that category's visibility bit in
/// the nav filter, so the legend doubles as a filter. No-op when no model is loaded.
void draw_legend_panel(App& app);

}  // namespace netvis
