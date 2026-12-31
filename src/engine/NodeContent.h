// SPDX-License-Identifier: Apache-2.0
// engine/NodeContent.h — what a node's box says.
//
// DECISION: the text of a node is decided HERE, once, with no ImGui in sight. The
// layout measures it, the canvas draws it and the SVG export writes it, so the box a
// layout reserved and the lines drawn into it cannot drift apart. It is also the
// only way netvis_tests, which links netvis_core only, can check the text.
//
// Structural data only: weight rows show the tensor's SHAPE, which the parser
// recorded. Nothing here reads a payload byte.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "engine/CollapseTree.h"
#include "ir/IR.h"

namespace netvis {

// Box geometry in world units (pixels at 100% zoom).
inline constexpr float kNodeHeaderH = 24.0f;   // the coloured strip with the op type
inline constexpr float kNodeRowH = 16.0f;      // one line below it
inline constexpr float kNodePadX = 8.0f;       // left and right of every line
inline constexpr float kNodeBodyPadY = 4.0f;   // above the first and below the last row
inline constexpr float kNodeRowGap = 6.0f;     // between a row's name and its value
inline constexpr float kIoExtraPadX = 3.0f;    // more, for the round ends of an input or output

inline constexpr float kArrowLen = 7.0f;       // edge arrowhead, tip to base
inline constexpr float kEdgeLabelPx = 12.0f;   // tensor shapes on the edges

/// Rows per node before the rest become one "+N more" row; bounds the box height.
inline constexpr size_t kMaxNodeRows = 8;

/// What a node box shows below its op type. The defaults are Netron's.
struct NodeContentOptions {
  bool weights = true;      ///< One row per weight input, with its shape.
  bool attributes = false;  ///< One row per attribute.
  bool names = false;       ///< The node's own name.

  /// Packed form: part of the layout cache key, because these change box sizes.
  uint32_t bits() const {
    return (weights ? 1u : 0u) | (attributes ? 2u : 0u) | (names ? 4u : 0u);
  }
  static NodeContentOptions from_bits(uint32_t b) {
    return NodeContentOptions{(b & 1u) != 0, (b & 2u) != 0, (b & 4u) != 0};
  }
  bool operator==(const NodeContentOptions& o) const { return bits() == o.bits(); }
  bool operator!=(const NodeContentOptions& o) const { return bits() != o.bits(); }
};

/// One line below the header.
struct NodeRow {
  std::string name;   ///< Input or attribute name; empty for a "+N more" row.
  std::string value;  ///< Shape, attribute value or count, ready to draw.
  int32_t initializer = -1;  ///< Index into Graph::initializers for a weight row.
};

/// Everything a node box says.
struct NodeContent {
  std::string title;     ///< Op type, or a collapsed group's label.
  std::string subtitle;  ///< Node name, or a group's "×N"; may be empty.
  std::vector<NodeRow> rows;

  /// Lines below the header, and the box height they need.
  size_t lines() const { return rows.size() + (subtitle.empty() ? 0 : 1); }
  float height() const;
};

/// Builds NodeContent for the nodes of one graph. Indexes the graph's weights once,
/// so build() costs only the node's own inputs. Keeps references: the model and the
/// collapse tree must outlive it.
class NodeContentBuilder {
 public:
  NodeContentBuilder(const ir::Model& model, uint32_t graph_index,
                     const CollapseTree& collapse, NodeContentOptions options);
  NodeContent build(const DisplayNode& d) const;

 private:
  const ir::Model& model_;
  const ir::Graph* graph_ = nullptr;  // null when graph_index is out of range
  const CollapseTree& collapse_;
  NodeContentOptions options_;
  bool named_slots_ = false;  // the format has a fixed input order we know
  std::unordered_map<uint32_t, uint32_t> weight_by_name_;  // StringId -> initializer
};

/// The documented name of input `slot` of an ONNX or TFLite operator ("W" for Conv
/// slot 1); empty when unknown. Files store inputs by position, not by name.
std::string_view op_input_name(std::string_view op_type, uint32_t slot);

/// The same for a node of `model`; also empty when the file's format has its own order.
std::string_view input_slot_name(const ir::Model& model, const ir::Node& n, uint32_t slot);

/// "64×3×7×7"; "?" for a dynamic dimension and "scalar" for no dimensions.
std::string dims_string(const SmallVec<int64_t, 6>& shape);

/// The shape text for an edge that carries `v`, written into `buf`. Empty when the shape
/// is unknown or too long to sit on an edge. No allocation: the canvas calls it per frame.
std::string_view edge_label(const ir::ValueInfo& v, char (&buf)[48]);

/// A one-line form of an attribute value, cut to `max_chars` with an ellipsis.
std::string attr_value_string(const ir::Model& model, const ir::AttrValue& v,
                              size_t max_chars);

/// `s` with its middle replaced by an ellipsis when longer than `max_chars`. Cuts on
/// UTF-8 character boundaries.
std::string elide_middle(std::string_view s, size_t max_chars);

}  // namespace netvis
