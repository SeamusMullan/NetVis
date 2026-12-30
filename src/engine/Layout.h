// SPDX-License-Identifier: Apache-2.0
// engine/Layout.h — layered (Sugiyama-style) graph layout output types.
//
// DECISION (spec §7.2): from-scratch layered layout, no OGDF/Graphviz. The
// engine produces flat position arrays indexed by the *display* node id (which,
// after collapse, may be a super-node — see CollapseTree). The view reads only
// these POD arrays and never re-runs layout on the UI thread.
#pragma once

#include <cstdint>
#include <vector>

#include "core/SmallVec.h"

namespace netvis {

/// Screen-independent world coordinates. Layout works in world space; the canvas
/// applies pan and zoom.
struct Vec2 {
  float x = 0.0f;
  float y = 0.0f;
};

/// A laid-out node box in world space. `display_id` maps back to the collapse
/// view's node list, which may be a leaf IR node or a collapsed super-node.
struct NodeBox {
  uint32_t display_id = 0;
  Vec2 pos;  // top-left
  Vec2 size;  // width/height from measured label extents
  int32_t layer = 0;  // layer (rank) the box was assigned to
};

/// Which part of its edge an EdgeCurve is; a bit set.
enum EdgePiece : uint8_t {
  kEdgeFirst = 1,  ///< Starts at the upper box.
  kEdgeLast = 2,   ///< Ends at the lower box.
  kEdgeLabel = 4,  ///< Carries the edge's label, at its middle.
};

/// One piece of a routed edge as a cubic bezier. A short edge is one piece; a long one is
/// several consecutive entries that join smoothly. The first p0 is the producer's bottom
/// port, the last p3 the consumer's top port, and p1/p2 are the control points.
struct EdgeCurve {
  uint32_t from_display_id = 0;
  uint32_t to_display_id = 0;
  Vec2 p0, p1, p2, p3;
  bool reversed = false;  // set if this edge was reversed to break a cycle
  uint8_t piece = kEdgeFirst | kEdgeLast | kEdgeLabel;
  /// A representative IR value index (into the layout's graph), or UINT32_MAX.
  /// Display edges are deduped per (producer, consumer) display pair, so one curve
  /// may stand for several IR values; this holds the first, enough for the hover
  /// shape/dtype tooltip.
  uint32_t value_index = UINT32_MAX;
};

/// A completed layout for one collapse level. Published atomically by LayoutJob;
/// the canvas swaps to it in one assignment.
struct LayoutResult {
  std::vector<NodeBox> boxes;  // parallel to the display node list
  std::vector<EdgeCurve> edges;
  Vec2 bounds_min;  // world-space bounding box of the whole layout
  Vec2 bounds_max;
  uint64_t structure_hash = 0;  // the cache key this layout was computed for
  uint64_t collapse_hash = 0;
  /// NodeContentOptions::bits() the boxes were measured for; also part of the key.
  uint32_t style = 0;
  bool from_cache = false;
  /// Set when compute_layout bailed out early because the ProgressSink was
  /// cancelled. A cancelled result has no usable boxes or edges and must NOT be
  /// published as a layout: rely on this flag, not on boxes.empty().
  bool cancelled = false;
};

}  // namespace netvis
