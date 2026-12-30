// SPDX-License-Identifier: Apache-2.0
// engine/ModelDiff.h — structural diff between two models (v0.2.0 model diff).
//
// DECISION: compare a primary model+graph against a comparison model+graph and
// classify each node Added / Removed / Changed / Same. Matching reuses the
// CollapseTree structural fingerprint (op_type + attrs + arity) plus node-name
// equality, compared by string CONTENT (model.str(id)) because the two models
// have INDEPENDENT StringArenas — a raw StringId is meaningless across models.
//
// SAFETY: diff reads only op_type / name / attributes / arity / topology
// (producer indices on ValueInfo). It NEVER reads ValueInfo.shape/dtype, so it is
// safe to compute while background shape inference mutates shapes on either model.
#pragma once

#include <cstdint>
#include <vector>

#include "ir/IR.h"

namespace netvis {

/// Per-node classification from a diff. `Same` matched with an identical
/// fingerprint, `Added` exists only in B, `Removed` only in A, and `Changed`
/// matched but its fingerprint differs.
enum class DiffStatus : uint8_t {
  Same,     // matched, identical fingerprint
  Added,    // present in B (comparison) only
  Removed,  // present in A (primary) only
  Changed,  // matched by name/position but fingerprint differs
};

/// #35 node-matching strategy. NameThenTopology (default) is the v0.2.0 behavior:
/// match content-unique node NAMES first, then fall back to structural fingerprint
/// aligned by topological position. TopologyOnly skips the name pass entirely and
/// matches purely by fingerprint+topo-rank — useful when the two models were
/// exported with different naming (e.g. a re-quantized model that renamed nodes)
/// so a name match would spuriously fail. Same classification rules otherwise.
enum class DiffMatch : uint8_t { NameThenTopology, TopologyOnly };

/// Per-node diff. a_status is parallel to graph A's node list; b_status to B's.
/// a_to_b[i] = the matched B node index for A node i, or -1. b_to_a symmetric.
struct ModelDiffResult {
  std::vector<DiffStatus> a_status;  ///< Per-node status, parallel to A.
  std::vector<DiffStatus> b_status;  ///< Per-node status, parallel to B.
  std::vector<int32_t> a_to_b;       ///< Matched B node for each A node, or -1.
  std::vector<int32_t> b_to_a;       ///< Matched A node for each B node, or -1.
  uint32_t same = 0, added = 0, removed = 0, changed = 0;  ///< Status tallies.
  bool valid = false;  // false if either graph index was out of range
};

/// Diff graph_a of model_a (primary) against graph_b of model_b (comparison).
/// Deterministic. See header notes for what is (not) read. `match` (#35) selects
/// the node-matching strategy; defaults to the v0.2.0 name-then-topology behavior
/// so existing callers are unchanged.
ModelDiffResult diff_models(const ir::Model& model_a, uint32_t graph_a,
                            const ir::Model& model_b, uint32_t graph_b,
                            DiffMatch match = DiffMatch::NameThenTopology);

}  // namespace netvis
