// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cmath>
#include <vector>

#include "engine/Layout.h"

namespace netvis {

/// The height of every edge, from the box it leaves to the box it enters. A long edge is
/// several EdgeCurve entries, so one entry says nothing about the whole edge.
inline std::vector<float> edge_spans(const LayoutResult& r) {
  std::vector<float> out;
  float top = 0.0f;
  for (const EdgeCurve& e : r.edges) {
    if ((e.piece & kEdgeFirst) != 0) top = e.p0.y;
    if ((e.piece & kEdgeLast) != 0) out.push_back(std::abs(e.p3.y - top));
  }
  return out;
}

}  // namespace netvis
