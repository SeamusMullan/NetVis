// SPDX-License-Identifier: Apache-2.0
// view/CanvasTheme.h — the colours of the graph, in one place.
//
// The canvas, the minimap and the SVG export all draw from this, so an export looks like
// the window. Packed uint32_t and no ImGui, like CategoryStyle.h, so that netvis_tests
// can check the contrast of the colours that are really drawn.
#pragma once

#include <cstdint>

namespace netvis {

/// Packed as IM_COL32 (0xAABBGGRR).
struct CanvasTheme {
  uint32_t canvas;      ///< Behind the graph.
  uint32_t body;        ///< A node, below its header.
  uint32_t body_hover;
  uint32_t border;      ///< Node outline; translucent, so it suits any header.
  uint32_t shadow;      ///< One layer of the soft shadow under a node.
  uint32_t edge;
  uint32_t text;        ///< Row names.
  uint32_t text_muted;  ///< Values, and the shapes on edges.
  uint32_t accent;      ///< Selection, and the edges of the node under the pointer.
  uint32_t panel;       ///< Overlays on the canvas, such as the minimap.
};

const CanvasTheme& canvas_theme(bool dark);

}  // namespace netvis
