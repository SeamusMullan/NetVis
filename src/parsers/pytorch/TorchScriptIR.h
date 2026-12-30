// SPDX-License-Identifier: Apache-2.0
// parsers/pytorch/TorchScriptIR.h — the TorchScript -> ir:: mapping layer.
//
// Shared by the PyTorch Mobile bytecode decoder (#137, MobileBytecode.h) and the
// desktop code/*.py front-end (#136), so both produce the same graph for the same
// model: the same node kinds and attribute names, the same module-parameter
// binding and canonical tensor names, the same constant-folding rules, and the
// same prim::If / prim::Loop subgraph + capture convention.
//
// Conventions (spec #137 §4):
//   - Node kinds are the exact TorchScript IR spellings (kind:: below).
//   - Node NAMES are empty: TorchScript carries none, and synthetic names with
//     digits would feed CollapseTree's name-prefix grouping fake "blocks".
//   - Value names: graph inputs use their schema names, initializers their module
//     path ("fc.weight") or "CONSTANTS.c<i>", prim::GetAttr outputs their path,
//     everything else "%<n>" from ONE NameCounter per method shared by the main
//     graph and all its subgraphs. Names are unique per graph ("#2" suffix rule).
//   - A non-tensor constant operand is folded into the consuming node as an
//     attribute "arg<k>" (k = 0-based operand position); it only becomes a
//     prim::Constant node where an edge is required.
//   - prim::If / prim::Loop: inputs are the structural operands followed by the
//     captured outer values; the "captures" attribute counts the captures. Each
//     subgraph's graph_inputs are its own captures (plus a loop body's
//     structural inputs first), named identically to the outer values.
//
// Nothing here reads tensor payloads: TensorRefs carry offset+length only.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "ir/IR.h"
#include "parsers/pytorch/PickleVM.h"

namespace netvis::pytorch::ts {

/// Canonical TorchScript IR node kinds, spelled exactly as in the IR.
namespace kind {  // canonical TorchScript IR node kinds (exact spellings)
inline constexpr const char* kIf = "prim::If";
inline constexpr const char* kLoop = "prim::Loop";
inline constexpr const char* kConstant = "prim::Constant";
inline constexpr const char* kGetAttr = "prim::GetAttr";
inline constexpr const char* kSetAttr = "prim::SetAttr";
inline constexpr const char* kCallMethod = "prim::CallMethod";
inline constexpr const char* kListConstruct = "prim::ListConstruct";
inline constexpr const char* kListUnpack = "prim::ListUnpack";
inline constexpr const char* kTupleConstruct = "prim::TupleConstruct";
inline constexpr const char* kTupleIndex = "prim::TupleIndex";
inline constexpr const char* kTupleSlice = "prim::TupleSlice";
inline constexpr const char* kDictConstruct = "prim::DictConstruct";
inline constexpr const char* kCreateObject = "prim::CreateObject";
inline constexpr const char* kIsInstance = "prim::isinstance";
inline constexpr const char* kRaiseException = "prim::RaiseException";
inline constexpr const char* kUninitialized = "prim::Uninitialized";
inline constexpr const char* kUncheckedCast = "prim::unchecked_cast";
inline constexpr const char* kNumToTensor = "prim::NumToTensor";
inline constexpr const char* kToList = "prim::tolist";
inline constexpr const char* kDtype = "prim::dtype";
inline constexpr const char* kDevice = "prim::device";
inline constexpr const char* kIsCuda = "prim::is_cuda";
inline constexpr const char* kDim = "aten::dim";
inline constexpr const char* kNot = "aten::__not__";
inline constexpr const char* kIs = "aten::__is__";
inline constexpr const char* kIsNot = "aten::__isnot__";
inline constexpr const char* kFormat = "aten::format";
inline constexpr const char* kWarn = "aten::warn";
inline constexpr const char* kGetItem = "aten::__getitem__";
inline constexpr const char* kUnresolved = "?";  // malformed operator entry
}  // namespace kind

/// Canonical ir::Attribute key names emitted by this layer.
namespace attr {
inline constexpr const char* kOverload = "overload";
inline constexpr const char* kName = "name";
inline constexpr const char* kSlot = "slot";
inline constexpr const char* kType = "type";
inline constexpr const char* kTypes = "types";
inline constexpr const char* kValue = "value";
inline constexpr const char* kThen = "then_branch";
inline constexpr const char* kElse = "else_branch";
inline constexpr const char* kBody = "body";
inline constexpr const char* kCaptures = "captures";
inline constexpr const char* kBeg = "beg";
inline constexpr const char* kEnd = "end";
inline constexpr const char* kUnresolved = "unresolved";
}  // namespace attr

/// Attribute key a folded constant operand is stored under: "arg<position>",
/// position being the zero-based operand index (e.g. "arg0").
std::string arg_attr_name(uint32_t position);

/// Pickled TorchScript object whose recorded state is a Dict: one attribute per
/// class slot, in dict-pair order.
bool is_torch_object(const Value& v);
/// Same, but the state is not a dict (a custom __getstate__, e.g. a torchbind
/// packed context). That state is data, not attributes: the traversal descends
/// it for weights, but nothing binds by slot.
bool is_packed_object(const Value& v);

// The deterministic traversal of a data.pkl value tree that both the parameter
// table (PytorchParser collect_tensors) and ModuleEnv's canonical tensor names
// use: dict and object-state insertion order, List/Tuple index order, keys
// joined with '.', containers and objects visited at most once (cycles and
// shared subtrees via the memo), depth <= kMaxTraversalDepth. Packed objects
// (is_packed_object) are descended through their state, so "conv.packed.0" is
// a prepacked weight. `fn` is called for every tensor leaf with its path; a
// tensor reachable from two containers is reported at each path.
inline constexpr int kMaxTraversalDepth = 256;
/// Visit every tensor leaf of a data.pkl tree in deterministic order, at most
/// once per container and never deeper than kMaxTraversalDepth. `fn` receives the
/// dotted path; a tensor reachable from several containers is reported at each.
void for_each_tensor(
    const ValuePtr& root,
    const std::function<void(const std::string& path, const Value& tensor)>& fn);

/// Caps applied when rendering a pickled constant as an attribute value.
struct ConstLimits {
  uint32_t max_list = 1024;  // longer lists render as "[… N items]"
  uint32_t max_repr = 256;   // repr bytes before truncation with "…"
  uint32_t max_depth = 16;   // nested containers deeper than this render "..."
};

/// Non-tensor pickled constant -> AttrValue; false (and `out` untouched) for
/// Kind::Tensor.
bool constant_to_attr(const Value& v, ir::Model& m, ir::AttrValue& out,
                      const ConstLimits& lim = {});
/// Python-style repr of a pickled value, bounded by `lim` (cycles render "...").
std::string constant_repr(const Value& v, const ConstLimits& lim = {});

/// Binds module attributes against the data.pkl object tree; all views into it
/// are non-owning.
class ModuleEnv {
 public:
  ModuleEnv() = default;                              // no data.pkl: nothing binds
  explicit ModuleEnv(const ValuePtr& data_pkl_root);  // keeps the tree alive

  /// nullptr unless the data.pkl root is a TorchScript object (is_torch_object).
  const Value* root() const { return root_; }
  /// "<module>.<name>" of the root object (e.g. "__torch__.Model"), or "".
  const std::string& root_class() const { return root_class_; }
  /// True when a data.pkl root was supplied, even a non-TorchScript one; this is
  /// how diagnostics tell "no data.pkl" from "unusable data.pkl".
  bool loaded() const { return loaded_; }

  /// One resolved module attribute. `kind` selects which member of `value` is
  /// meaningful; `name` is empty for Unknown.
  struct Attr {
    enum class Kind : uint8_t { Unknown, Tensor, Object, Constant, Opaque };
    Kind kind = Kind::Unknown;
    const Value* value = nullptr;
    std::string name;
  };
  /// Attribute `slot` of TorchScript object `obj` (bytecode GET_ATTR X); kind
  /// Unknown when out of range.
  Attr by_slot(const Value* obj, int64_t slot) const;
  /// Attribute `name` of `obj` (the #136 entry point: self.conv1.weight); kind
  /// Unknown when absent.
  Attr by_name(const Value* obj, std::string_view name) const;

  /// Canonical dotted name of a module tensor: the first path at which
  /// for_each_tensor reaches it from the root, so tied weights get one name;
  /// `fallback` when the tensor is unreachable.
  std::string tensor_path(const Value* tensor, std::string_view fallback) const;
  /// Number of distinct tensor Values reachable from the root.
  size_t module_tensor_count() const { return paths_.size(); }
  /// What the traversal found inside packed-object state (is_packed_object).
  struct PackedStats {
    size_t objects = 0;    // packed objects reached
    size_t tensors = 0;    // tensor leaves located inside their state
    /// Leaves whose data NetVis cannot locate: tensors rebuilt by an unsupported
    /// torch._utils._rebuild_*, bare persistent storages and byte blobs. Weights
    /// may hide here, so parameter totals are a lower bound when this is non-zero.
    size_t unlocated = 0;
  };
  const PackedStats& packed() const { return packed_; }

 private:
  ValuePtr keep_;                // keeps the data.pkl tree alive
  const Value* root_ = nullptr;  // root TorchScript object, or nullptr
  std::string root_class_;       // root class name, or ""
  bool loaded_ = false;          // true when a data.pkl root was supplied
  std::unordered_map<const Value*, std::string> paths_;  // lookup only
  PackedStats packed_;
};

/// Names bytecode tensor constants after the constants.pkl entry they share a
/// record with ("CONSTANTS.c<i>", the identifier code/*.py uses).
class TensorConstNames {
 public:
  /// Tolerant: a non-tuple or null value adds no names, and tensors without a
  /// located record (file_offset == UINT64_MAX) are never matched.
  void add_from_constants_pkl(const ValuePtr& tuple);
  /// "CONSTANTS.c<i>" for the lowest i whose tensor has an equal (file_offset,
  /// byte_len, dtype, shape); `fallback` when no record matches.
  std::string name_for(const ir::TensorRef& t, std::string_view fallback) const;

 private:
  struct Ent {
    ir::TensorRef ref;  // the record's tensor reference
    size_t index;       // index of the record in constants.pkl order
  };
  std::unordered_map<uint64_t, std::vector<Ent>> by_offset_;  // lookup only
};

/// "%1", "%2", ... One per method, shared by the method's graph and subgraphs.
class NameCounter {
 public:
  /// Take the next generated value name, e.g. "%3".
  std::string next();

 private:
  uint32_t n_ = 0;  // number of names handed out so far
};

/// Builds one ir::Graph incrementally. Nodes are STAGED (inputs, outputs and
/// attributes may be added in any order, e.g. after a branch is finalized) and
/// finish() lays them out as contiguous Ranges, in node creation order.
class GraphBuilder {
 public:
  /// Create a builder for one graph; `parent` is null for the main graph.
  GraphBuilder(ir::Model& m, NameCounter& names, std::string_view graph_name,
               uint32_t id, GraphBuilder* parent);

  uint32_t id() const { return id_; }
  GraphBuilder* parent() const { return parent_; }
  const std::string& name() const { return name_; }

  /// New graph input, appended to graph_inputs; an empty name asks NameCounter
  /// for one.
  uint32_t add_input(std::string_view name);
  /// Initializer value. The same pickled `identity` always maps to one
  /// initializer; otherwise an earlier request with the same name and the same
  /// located (file_offset, byte_len) is reused, unlocated refs never merge by
  /// name, and any other clash takes a "#2"-style suffix. dtype/shape come from `t`.
  uint32_t initializer(std::string_view name, const ir::TensorRef& t,
                       const void* identity = nullptr);
  /// Graph input standing for parent value `parent_value_idx`, cached per parent
  /// value and named `name`.
  uint32_t capture(uint32_t parent_value_idx, std::string_view name);
  /// Parent value indices captured so far, in capture order.
  const std::vector<uint32_t>& captured_parent_values() const { return captured_; }

  /// Stage a new node; returns its staged id.
  uint32_t node(std::string_view op_type);  // staged node id
  void add_edge(uint32_t node, uint32_t value);
  void add_attr(uint32_t node, ir::Attribute a);
  /// New output value of `node`; an empty name asks NameCounter for one.
  uint32_t add_output(uint32_t node, std::string_view name = {});
  /// Attach a subgraph by its model graph index, or -1 for none.
  void set_subgraph(uint32_t node, int32_t graph_index);
  void add_output_value(uint32_t value);  // graph_outputs
  /// Move `value` (already a graph input) to the front of graph_inputs; used for
  /// the lazily-added "self".
  void prepend_input(uint32_t value);

  std::string_view value_name(uint32_t value) const;
  size_t node_count() const { return nodes_.size(); }

  /// Lay the staged nodes out as contiguous Ranges in creation order; edge_refs
  /// are per node inputs then outputs.
  ir::Graph finish();

 private:
  /// One node being built, before finish() lays it out.
  struct Staged {
    StringId op_type;                  // node kind
    std::vector<uint32_t> in, out;     // input and output value indices
    std::vector<ir::Attribute> attrs;  // attributes, in add order
    int32_t subgraph = -1;             // subgraph index, or -1
  };
  std::string unique_name(std::string_view base);   // appends "#k" on a clash
  uint32_t new_value(std::string_view name);  // unique-ified, producer -1

  ir::Model& m_;          // model that owns the emitted graph
  NameCounter& names_;    // per-method value-name counter
  std::string name_;      // this graph's name
  uint32_t id_;           // this graph's index in the model
  GraphBuilder* parent_;  // enclosing builder, or nullptr

  std::vector<Staged> nodes_;          // staged nodes, in creation order
  std::vector<ir::ValueInfo> values_;  // value table for this graph
  std::vector<ir::TensorRef> inits_;   // initializer table
  std::vector<uint32_t> inputs_, outputs_;  // graph_inputs / graph_outputs
  std::vector<uint32_t> captured_;     // captured parent value indices
  // Lookup-only maps; no emitted order ever comes from iterating them.
  std::unordered_map<std::string, uint32_t> by_name_;      // name -> value
  std::unordered_map<std::string, uint32_t> next_suffix_;  // base -> next #k
  std::unordered_map<uint32_t, uint32_t> init_of_value_;   // value -> init idx
  std::unordered_map<const void*, uint32_t> init_by_identity_;  // identity -> value
  std::unordered_map<std::string, uint32_t> init_by_record_;     // name+record -> value
  std::unordered_map<uint32_t, uint32_t> capture_of_;      // parent value -> value
};

}  // namespace netvis::pytorch::ts
