// SPDX-License-Identifier: Apache-2.0
// engine/TensorDiff.h — cross-model tensor matching + weight-stat deltas
// (#34 per-tensor weight-stat diff, #50 same-tensor side-by-side compare).
//
// DECISION (v0.9.1b): ModelDiff answers "which NODES changed" and deliberately
// reads no shapes and no payload. This file answers the other half — "how did the
// WEIGHTS change" — and therefore does read payload, so it is split out rather
// than bolted onto ModelDiff, and its two phases are kept strictly apart:
//
//   PHASE 1 (free): match_tensors / enumerate_tensors / find_tensor_by_name walk
//   names, shapes and dtypes only. Zero payload reads, safe to run every frame,
//   safe to run on the main thread. This is what fills the comparison table.
//
//   PHASE 2 (on demand): compute_tensor_stat_delta decodes ONE matched pair and
//   is the expensive part. It must run on a worker, exactly like the inspector's
//   TensorDecodeJob, and it is never run implicitly for a whole model — a 7B
//   checkpoint has thousands of tensors and "diff every weight" would read the
//   entire payload of BOTH models, which is precisely what the zero-payload
//   thesis exists to prevent. The view drives it one pair at a time.
//
// Matching is by name CONTENT (model.str(id)), never by StringId: the two models
// have independent StringArenas, so a raw id is meaningless across them. Same
// rule as ModelDiff.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/MappedFile.h"
#include "core/Result.h"
#include "engine/TensorStats.h"
#include "ir/IR.h"

namespace netvis {

/// Where a tensor lives: Model::flat_tensors (graph == -1, the graph-less
/// GGUF/SafeTensors/state-dict list) or a graph's initializers.
struct TensorLocator {
  int32_t graph = -1;  // -1 => Model::flat_tensors; else index into Model::graphs
  int32_t index = -1;  // index into that container
  /// True when `index` addresses a real tensor.
  bool valid() const { return index >= 0; }
  /// True when graph and index both match.
  bool operator==(const TensorLocator& o) const {
    return graph == o.graph && index == o.index;
  }
};

/// Resolve a locator; nullptr when it is invalid or out of range, so hostile or
/// stale input never indexes out of bounds.
const ir::TensorRef* resolve_tensor(const ir::Model& m, TensorLocator loc);

/// Every tensor in a STABLE order: flat_tensors first (graph = -1, ascending
/// index), then graph 0..N-1 initializers. Deterministic; zero payload reads.
std::vector<TensorLocator> enumerate_tensors(const ir::Model& m);

/// First tensor whose name equals `name` by content, in enumerate_tensors order;
/// invalid when absent. An empty name never matches, so unnamed tensors stay
/// unaddressable (otherwise every unnamed tensor in B would "match" one in A).
TensorLocator find_tensor_by_name(const ir::Model& m, std::string_view name);

/// A tensor present in BOTH models under the same name.
struct TensorMatch {
  TensorLocator a, b;  ///< Locators in model A and model B.
  bool shape_equal = false;   // identical rank + dims
  bool dtype_equal = false;   // identical ir::DType
  /// Element counts for a params-level delta that needs no payload; 0 when a dim is
  /// dynamic/unset (elem_count()'s own convention).
  int64_t a_elems = 0, b_elems = 0;
  uint64_t a_bytes = 0, b_bytes = 0;  ///< Byte sizes, same convention as elems.
};

/// Match named tensors by name CONTENT, ordered by `a`'s enumerate order. Tensors
/// in only one model are omitted (ModelDiff already reports added/removed
/// structure) and unnamed tensors are skipped. Zero payload reads.
std::vector<TensorMatch> match_tensors(const ir::Model& a, const ir::Model& b);

/// Both sides are attempted; either may fail independently (a quantized GGUF tensor
/// yields quantized_unsupported, a truncated file an error) and the panel shows the
/// half it got.
struct TensorStatDelta {
  bool a_ok = false, b_ok = false;  ///< Whether each side decoded.
  TensorStats a, b;                 ///< Decoded stats for each side.
  std::string a_error, b_error;  // non-empty iff the matching *_ok is false

  /// True when both sides decoded.
  bool both_ok() const { return a_ok && b_ok; }
  /// Deltas are B - A, the sign convention the #31 cost delta already uses; only
  /// meaningful when both_ok().
  double d_min() const { return b.min - a.min; }
  double d_max() const { return b.max - a.max; }
  double d_mean() const { return b.mean - a.mean; }
  double d_std() const { return b.std - a.std; }
  /// Counts are unsigned, so the delta is signed: a shrink reads negative rather
  /// than wrapping to ~1.8e19.
  int64_t d_zero_count() const {
    return static_cast<int64_t>(b.zero_count) - static_cast<int64_t>(a.zero_count);
  }
  /// Signed change in the NaN/Inf count, B minus A.
  int64_t d_nan_inf_count() const {
    return static_cast<int64_t>(b.nan_inf_count) -
           static_cast<int64_t>(a.nan_inf_count);
  }
};

/// Decode ONE matched pair into both sides' stats. PAYLOAD-READING — call from a
/// worker, never the main thread; mark_payload_read() runs once per side. An Error
/// only when neither side could even be attempted; a single-side failure lives in
/// the struct. Each side resolves through the normal compute_tensor_stats path.
Result<TensorStatDelta> compute_tensor_stat_delta(
    const ir::TensorRef& ta, const MappedFile& fa, const std::string& dir_a,
    const ir::Model* ma, const ir::TensorRef& tb, const MappedFile& fb,
    const std::string& dir_b, const ir::Model* mb);

}  // namespace netvis
