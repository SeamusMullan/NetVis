// SPDX-License-Identifier: Apache-2.0
// engine/CollapseTree.h — repeated-block detection + collapse state.
//
// DECISION (spec §7.1): modern models are dominated by repeated blocks (e.g. 32
// identical decoder layers). We detect them BEFORE layout so the default view
// lays out a handful of super-nodes instead of 100k leaves — this is what makes
// the default layout sub-second. Detection combines a structural fingerprint
// per node with ONNX name-prefix grouping (e.g. "/model/layers.0/...").
//
// The collapse view presents a flat "display node" list: each display node is
// either a single leaf IR node or a collapsed group labeled "Block ×N". The
// layout and canvas operate purely on display nodes.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/Hash.h"
#include "ir/IR.h"

namespace netvis {

/// A detected repeated group: node-index members sharing a structural fingerprint
/// or name-prefix pattern, repeated `instances` times.
struct CollapseGroup {
  std::string label;  // e.g. "DecoderBlock"
  uint32_t instances = 0;  // N in "×N"
  std::vector<uint32_t> member_nodes;  // every IR node index the group covers
  /// One representative instance, for incremental expand layout.
  std::vector<uint32_t> representative_nodes;
  uint64_t fingerprint = 0;
};

/// One entry in the flattened display list the canvas and layout consume.
struct DisplayNode {
  bool is_group = false;
  uint32_t group_index = UINT32_MAX;  // into CollapseTree::groups if is_group
  uint32_t ir_node = UINT32_MAX;      // into Graph::nodes if leaf
  bool expanded = false;              // groups only
  uint32_t io_value = UINT32_MAX;     // into Graph::values if a graph input or output
  bool io_output = false;             // with io_value: an output rather than an input

  /// A graph input or output: a box with no operator behind it.
  bool is_io() const { return io_value != UINT32_MAX; }
  /// An operator, so `ir_node` is set. "Not a group" is not enough to know that.
  bool is_leaf() const { return !is_group && !is_io(); }
};

/// Detects repeated blocks in one graph and owns the expand/collapse state that
/// flattens them into the display node list layout and canvas consume.
class CollapseTree {
 public:
  /// Build groups for one graph. Deterministic: the same graph groups the same way.
  void build(const ir::Model& model, uint32_t graph_index);

  /// Also list the graph's inputs and outputs, after the operators; off by default.
  /// Takes effect at the next build() and is part of collapse_hash().
  void set_show_io(bool show) { show_io_ = show; }

  /// Groups detected by the last build(), in detection order.
  const std::vector<CollapseGroup>& groups() const { return groups_; }

  /// The display-node list for the current expand/collapse state, one entry per
  /// visible box.
  const std::vector<DisplayNode>& display_nodes() const { return display_; }

  /// Toggle one group and rebuild the display list. True when the list changed, so
  /// the view knows to request a re-layout of the region.
  bool toggle_group(uint32_t group_index);

  /// Collapse every detected group. True when the display list actually changed, so
  /// the view re-lays out; false if already collapsed or there are no groups. Groups
  /// are flat, not nested, so there is no "expand to depth N".
  bool collapse_all();
  /// Expand every detected group; the default post-build state. True when the
  /// display list changed.
  bool expand_all();

  /// Per-group expanded flags, one entry per group.
  ///
  /// A snapshot is only meaningful for the same build(): group indices are assigned
  /// during detection, so one taken against a different model must not be applied.
  const std::vector<bool>& expanded_state() const { return expanded_; }

  /// False, changing nothing, when `state` does not match groups() one-for-one;
  /// restoring a stale snapshot would collapse arbitrary unrelated groups. Rebuilds
  /// the display list once, not once per group.
  bool set_expanded_state(const std::vector<bool>& state);

  /// Hash of which groups are expanded — half of the layout cache key. A
  /// fingerprint, not state: it can tell two configurations apart but cannot
  /// reconstruct either.
  uint64_t collapse_hash() const;

  /// Structural hash of the graph, independent of collapse state — the other half of
  /// the cache key.
  uint64_t structure_hash() const { return structure_hash_; }

 private:
  std::vector<CollapseGroup> groups_;
  std::vector<DisplayNode> display_;
  std::vector<bool> expanded_;  // per group
  uint64_t structure_hash_ = 0;
  bool show_io_ = false;
  std::vector<DisplayNode> io_;  // appended to display_ by every rebuild

  void rebuild_display(const ir::Graph& g);
  const ir::Model* model_ = nullptr;  // non-owning: valid only during a rebuild
  uint32_t graph_index_ = 0;
};

/// Structural fingerprint of a single node: a hash of op_type, attribute
/// names+values (node and doc names excluded) and input/output arity, so it is
/// independent of names and weights.
uint64_t node_fingerprint(const ir::Model& model, const ir::Graph& g,
                          const ir::Node& n);

/// The graph's inputs as value indices, without the weights that ONNX files of IR
/// version 3 and older list there too.
std::vector<uint32_t> true_graph_inputs(const ir::Graph& g);

}  // namespace netvis
