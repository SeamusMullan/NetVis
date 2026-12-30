// SPDX-License-Identifier: Apache-2.0
// ir/IR.h — the common intermediate representation all parsers target.
//
// DECISION (spec §3.2): cache-friendly struct-of-arrays. Nodes/values are POD
// with 32-bit indices instead of pointers, and every string is a StringId into
// the Model's arena. A Range { begin, count } indexes into a shared flat array
// (edge_refs / attributes) so a Node carries no owned containers — the whole IR
// is a handful of contiguous vectors, which is what lets us hold a 100k-node
// graph without pointer-chasing and hash its structure cheaply for the cache.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "core/SmallVec.h"
#include "core/StringArena.h"

namespace netvis::ir {

/// Element type of a tensor/value. Q4/Q8 cover GGUF quantized blocks (spec §6.4);
/// dequantization is out of scope for v1, so they are labels only.
enum class DType : uint8_t {
  F32, F16, BF16, F64,
  I8, I16, I32, I64,
  U8, U16, U32, U64,
  Bool, Q4, Q8, Unknown
};

/// Short lowercase name for panels/tables; "?" for unknown.
const char* dtype_name(DType d);
/// Bytes per element, 0 for quantized/unknown (block-based) types.
uint32_t dtype_size(DType d);

/// A half-open range [begin, begin+count) into a flat backing array.
struct Range {
  uint32_t begin = 0;  ///< First index of the range.
  uint32_t count = 0;  ///< Number of elements in the range.
};

/// A weight/initializer payload, readable lazily from the mmap. Only offset and
/// length are recorded at parse time — the payload is NEVER decoded (spec §2.1).
struct TensorRef {
  StringId name;  ///< Tensor name as written in the source file.
  DType dtype = DType::Unknown;  ///< Element type; Unknown until resolved.
  SmallVec<int64_t, 6> shape;   // -1 == dynamic dimension
  uint64_t file_offset = UINT64_MAX;  // into the mmap; UINT64_MAX if external/absent
  uint64_t byte_len = 0;  ///< Payload length in bytes.
  StringId external_path;       // ONNX external data path; empty otherwise

  /// v0.6.3 (#85), APPEND-ONLY. ir::DType is frozen at 16 enumerators (the plugin
  /// SDK static_asserts it), so an exact-but-unmapped element type rides as a human
  /// LABEL. Empty => panels fall back to dtype_name(dtype). Layout-inert: not in
  /// structure_hash, never serialized to the layout cache.
  StringId dtype_label;
  /// true => file_offset points at a CoreML MIL blob_metadata header (64 bytes,
  /// sentinel 0xDEADBEEF), NOT the raw payload; TensorStats follows it to the data.
  bool blob_indirect = false;

  /// v0.9.1b (#49), APPEND-ONLY. The EXACT source quantization type id when DType
  /// cannot express it: GGUF folds ~20 ggml layouts onto Q4/Q8, enough to label a
  /// tensor but not to decode one (Q4_0 and Q4_K share no layout). UINT32_MAX =>
  /// the parser had none; interpretation is PARSER-SPECIFIC, so check
  /// Model::format_name first. Layout-inert, like dtype_label.
  uint32_t quant_type_id = UINT32_MAX;

  /// Product of dims; 0 when any dim is dynamic or unset, so 0 is not a real count.
  int64_t elem_count() const {
    if (shape.empty()) return 0;
    int64_t n = 1;
    for (int64_t d : shape) {
      if (d < 0) return 0;
      n *= d;
    }
    return n;
  }
};

/// Tagged-union attribute value (spec §3.2); `kind` selects the active member.
struct AttrValue {
  enum class Kind : uint8_t {
    None, Int, Float, String, Ints, Floats, Strings, Tensor, Graph
  } kind = Kind::None;

  int64_t i = 0;  ///< Integer payload; valid when kind == Kind::Int.
  double f = 0.0;  ///< Float payload; valid when kind == Kind::Float.
  StringId s;  ///< String payload; valid when kind == Kind::String.
  std::vector<int64_t> ints;  ///< Int list; valid for Kind::Ints.
  std::vector<double> floats;  ///< Float list; valid for Kind::Floats.
  std::vector<StringId> strings;  ///< String list; valid for Kind::Strings.
  TensorRef tensor;        // Kind::Tensor
  int32_t graph = -1;      // Kind::Graph -> index into Model::graphs
};

/// A named attribute as stored in Graph::attributes.
struct Attribute {
  StringId name;  ///< Attribute name as written in the source file.
  AttrValue value;  ///< The attribute payload.
};

/// A compute node: inputs/outputs index Graph::edge_refs, attributes index
/// Graph::attributes, subgraph indexes Model::graphs (-1 when not a control node).
struct Node {
  StringId op_type;   // "Conv", "MatMul", ...
  StringId name;  ///< Node name; empty when the source omits one.
  Range inputs;       // -> Graph::edge_refs -> value indices
  Range outputs;  ///< Output slots into Graph::edge_refs.
  Range attributes;   // -> Graph::attributes
  int32_t subgraph = -1;  ///< Body graph index, or -1 when not a control node.
};

/// One SSA value (a graph edge / tensor flowing between nodes).
struct ValueInfo {
  StringId name;  ///< Value name; empty for unnamed intermediates.
  DType dtype = DType::Unknown;   // Unknown until shape inference (spec §7.3)
  SmallVec<int64_t, 6> shape;  ///< Dimensions; -1 marks a dynamic dimension.
  int32_t producer = -1;          // node index; -1 if graph input / initializer
};

/// One compute graph: its nodes, SSA values, attributes and weights.
struct Graph {
  StringId name;  ///< Graph name; empty for the top-level graph.
  std::vector<Node> nodes;  ///< Compute nodes in source order.
  std::vector<ValueInfo> values;  ///< Every SSA value in this graph.
  std::vector<uint32_t> edge_refs;   // node input/output slot -> value index
  std::vector<Attribute> attributes;  ///< Shared attribute storage for nodes.
  std::vector<TensorRef> initializers;  ///< Weight-like tensors in this graph.
  std::vector<uint32_t> graph_inputs;   // -> value indices
  std::vector<uint32_t> graph_outputs;  // -> value indices
};

/// A whole parsed model: its graphs, metadata and string arena.
struct Model {
  std::vector<Graph> graphs;   // graphs[0] == main
  std::vector<std::pair<StringId, StringId>> metadata;  ///< Key/value pairs.
  StringId format_name;        // "ONNX", "GGUF", ...
  StringId producer;  ///< Tool that produced the file, when recorded.
  StringId version_info;  ///< Producer version string, when recorded.

  /// false => tensor-table mode (GGUF, SafeTensors, state_dict-only PyTorch);
  /// flat_tensors then holds every tensor and there is no compute graph (spec §8.6).
  bool has_graph = true;
  std::vector<TensorRef> flat_tensors;  ///< Tensors when there is no graph.

  /// Weight-like values the parser knows exist but could not locate as TensorRefs
  /// (e.g. quantized tensors inside a TorchScript packed context). Non-zero =>
  /// parameter/weight totals are a LOWER BOUND, and every view showing them says so.
  uint64_t unlocated_weights = 0;

  StringArena strings;         // all StringIds above resolve here

  /// Intern into this model's arena.
  StringId intern(std::string_view s) { return strings.intern(s); }
  /// Resolve a StringId owned by this model; empty for an unknown id.
  std::string_view str(StringId id) const { return strings.get(id); }
};

}  // namespace netvis::ir
