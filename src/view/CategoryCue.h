// SPDX-License-Identifier: Apache-2.0
// view/CategoryCue.h — the non-colour category cue, drawn (#104).
//
// CategoryStyle carries a border pattern as well as a colour: fifteen op
// categories cannot be separated by hue alone, so accessible mode adds a shape
// channel. This header is the one place that shape becomes pixels, so the
// canvas and the legend cannot draw different cues for the same category.
//
// Header-only and ImGui-dependent on purpose: CategoryStyle.h lives in
// netvis_core, which has no ImGui dependency (that is what lets the palette be
// unit-tested). Only view code includes this file.
/**
 * @file   CategoryCue.h
 * @brief  Draws a CategoryStyle's border pattern as an ImGui rect outline.
 */
#pragma once

#include <algorithm>
#include <cmath>

#include "imgui.h"
#include "view/CategoryStyle.h"

namespace netvis {

/// Draw a rectangle outline in a category's non-colour cue.
///
/// Solid is one plain stroke. DoubleLine adds an inset second stroke. Dashed and
/// Dotted walk the four edges in screen space, so the dash length stays constant
/// as the canvas zooms (a world-space dash would vanish at low zoom, exactly
/// where the cue is most needed). Rounding is ignored for the dashed variants:
/// a rounded dash sequence would need per-corner arc walking for a cue nobody
/// reads at that scale.
/// @param dl         Draw list to emit into.
/// @param a          Top-left corner, screen space.
/// @param b          Bottom-right corner, screen space.
/// @param col        Stroke colour.
/// @param rounding   Corner rounding for the solid and double variants.
/// @param pattern    The cue to draw.
/// @param thickness  Stroke width in pixels.
inline void add_cue_rect(ImDrawList* dl, ImVec2 a, ImVec2 b, ImU32 col,
                         float rounding, CategoryPattern pattern,
                         float thickness) {
  if (pattern == CategoryPattern::Solid) {
    dl->AddRect(a, b, col, rounding, 0, thickness);
    return;
  }
  if (pattern == CategoryPattern::DoubleLine) {
    dl->AddRect(a, b, col, rounding, 0, thickness);
    dl->AddRect(ImVec2(a.x + 2.0f, a.y + 2.0f),
                ImVec2(b.x - 2.0f, b.y - 2.0f),
                col, std::max(0.0f, rounding - 1.0f), 0, thickness);
    return;
  }
  const float on = pattern == CategoryPattern::Dotted ? 2.0f : 6.0f;
  const float off = pattern == CategoryPattern::Dotted ? 3.0f : 4.0f;
  auto edge = [&](ImVec2 s, ImVec2 e) {
    const float dx = e.x - s.x;
    const float dy = e.y - s.y;
    const float len = std::sqrt(dx * dx + dy * dy);
    if (len <= 0.0f) return;
    const float ux = dx / len;
    const float uy = dy / len;
    for (float t = 0.0f; t < len; t += on + off) {
      const float t1 = std::min(t + on, len);
      dl->AddLine(ImVec2(s.x + ux * t, s.y + uy * t),
                  ImVec2(s.x + ux * t1, s.y + uy * t1), col, thickness);
    }
  };
  edge(a, ImVec2(b.x, a.y));
  edge(ImVec2(b.x, a.y), b);
  edge(b, ImVec2(a.x, b.y));
  edge(ImVec2(a.x, b.y), a);
}

}  // namespace netvis
