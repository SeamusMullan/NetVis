// SPDX-License-Identifier: Apache-2.0
// engine/plugin/PassPlugin.h — FROZEN analysis-pass ABI (v0.6.0, issue #7).
//
// A PassPlugin computes named metrics over an already-parsed model + its
// CostReport. PURE (no payload): sees ir::Model structure + the engine CostReport
// (itself produced under inv 3), never a weight buffer. CostReport lives in
// engine/CostModel.h (ir + engine-leaf, view-free), so including it adds no UI dep.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "engine/CostModel.h"   // CostReport
#include "ir/IR.h"

namespace netvis::plugin {

/// ABI version a pass plugin must report from api_version().
inline constexpr uint32_t kPassPluginAbiVersion = 1;

/// One metric a pass reports; known=false renders as "—" (honest-unknown).
struct Metric {
  std::string name;  // unique within one PassResult
  double value = 0.0;  // meaningful only when `known`
  bool known = false;
  std::string unit;  // free label ("FLOP", "MB", "%")
};
/// The metrics one pass produced for one graph; may be empty.
struct PassResult { std::vector<Metric> metrics; };

/// Computes named metrics over a parsed model and its cost report. Pure: sees
/// ir::Model structure and the engine CostReport, never a weight buffer, and never
/// throws.
class PassPlugin {
 public:
  virtual ~PassPlugin() = default;
  /// Human-readable pass name, for the UI and logs.
  virtual std::string_view display_name() const = 0;
  /// `report` must be the cost report for `graph_index`.
  virtual PassResult run(const ir::Model& model, uint32_t graph_index,
                         const CostReport& report) const = 0;
  /// Must equal kPassPluginAbiVersion, else the plugin is refused.
  virtual uint32_t api_version() const = 0;
};

}  // namespace netvis::plugin
