// SPDX-License-Identifier: Apache-2.0
// engine/plugin/OpHandler.h — FROZEN op-level plugin ABI (v0.6.0, issue #7).
//
// An OpHandler answers "what is this op": color category, optional explicit color,
// FLOP estimate, and output-shape propagation — from STRUCTURE ONLY. OpContext has
// NO byte-access term, so the zero-payload thesis (invariant 3) is a property of
// the TYPE, not a convention: a handler literally cannot read a weight. The one
// bytes-adjacent accessor (input_const_ints) is HOST-mediated, bounded to <=64
// I32/I64 metadata elems, and never bumps the payload counter — see below.
//
// This mirrors compute_flops() in CostModel.cpp, the reference implementation
// every built-in handler ports from. PURITY: includes ir/IR.h + engine leaf
// headers only — identical include set to CostModel.cpp. No view/ImGui/parser dep.
//
// See docs/v0.6.0-design.md Part 2.1 + the Part 3 coverage-proof table.
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "core/SmallVec.h"
#include "engine/HeatmapGradient.h"   // Rgba8 (leaf: <cstdint> only)
#include "engine/OpCategory.h"        // OpCategory, categorize_op
#include "engine/plugin/ShapeMath.h"  // Shape, elem_count, partial_product
#include "ir/IR.h"                    // ir::DType, ir::Model, ir::Graph, ir::Node

namespace netvis::plugin {

/// Payload-format ABI version for DSL manifests and WASM modules. Not a C++
/// vtable version: every handler is compiled into the one binary, so no vtable
/// layout is ever crossed. A mismatch refuses the plugin rather than half-
/// registering it.
inline constexpr uint32_t kOpHandlerAbiVersion = 1;

/// Initializer record for an input slot that names a Graph::initializers entry.
/// byte_len is the only correct byte source for quantized dtypes, where
/// dtype_size() is 0; weight-byte handlers must read it, not shape*dtype_size.
struct InitRef {
  /// Element count of the initializer; >0 when known.
  int64_t elem_count = 0;  // TensorRef::elem_count()
  /// Recorded byte length — the truth for quantized dtypes.
  uint64_t byte_len = 0;
  ir::DType dtype = ir::DType::Unknown;
};

// ---------------------------------------------------------------------------
// OpContext — READ-ONLY node view. OpContext has NO byte-access term, so a
// handler literally cannot read a weight (inv 3 is a property of the type).
// ---------------------------------------------------------------------------
/// Read-only, bounds-checked view of one IR node given to a handler. Accessors
/// return a "not available" sentinel rather than throwing, and a null or empty
/// shape means unresolved (honest-unknown). Borrows (model, graph, node).
class OpContext {
 public:
  // --- Identity -----------------------------------------------------------
  /// Normalized op type: the lowercased last dot-segment, e.g. "qlinearconv".
  /// The exact-tier registry key.
  std::string_view op_type() const;  // == CostModel.cpp's norm_op
  /// Op type exactly as written in the model, e.g. "com.microsoft.QLinearConv".
  std::string_view op_raw() const;
  /// Domain prefix, e.g. "com.microsoft"; "" when the op has none.
  std::string_view domain() const;
  /// categorize_op(op_raw()) — the color tier and the generic-formula branch
  /// selector (Norm/Activation/Elementwise -> |O|, Reduce -> |in0|, ...).
  OpCategory default_category() const;

  // --- Slot counts / shapes / dtypes -------------------------------------
  uint32_t input_count() const;
  uint32_t output_count() const;
  /// nullptr when the slot, edge or value is out of range.
  const Shape* input_shape(uint32_t slot) const;
  /// nullptr when the slot, edge or value is out of range.
  const Shape* output_shape(uint32_t slot) const;
  /// DType::Unknown when the slot is absent.
  ir::DType input_dtype(uint32_t slot) const;
  /// DType::Unknown when the slot is absent.
  ir::DType output_dtype(uint32_t slot) const;

  // --- Initializer (weight) membership + record --------------------------
  /// True when the slot names a Graph::initializers entry.
  bool input_is_initializer(uint32_t slot) const;
  /// nullopt when the slot is not an initializer.
  std::optional<InitRef> input_initializer(uint32_t slot) const;

  // --- Attributes (mirror CostModel.cpp's three helpers EXACTLY) ----------
  /// True when the attribute is present and of a supported kind.
  bool has_attr(std::string_view name) const;
  /// `default_val` also covers an attribute of the wrong kind.
  int64_t attr_int(std::string_view name, int64_t default_val) const;
  /// `default_val` also covers an attribute of the wrong kind.
  std::string_view attr_string(std::string_view name,
                               std::string_view default_val) const;
  /// nullptr when absent or of another kind.
  const std::vector<int64_t>* attr_ints(std::string_view name) const;
  /// nullopt when absent or not a float.
  std::optional<double> attr_float(std::string_view name) const;

  // --- Constant integer INPUT (shape/index/axes tensors) — the ONE bytes-
  // adjacent accessor, reconciling with ShapeInferenceExt's constant-driven
  // rules (Reshape/Slice/Gather/Expand/Tile/Resize).
  /// Read-only constant integer input, for shape/index/axes math. Resolves only
  /// a raw_data I32/I64 initializer with 0 < elem_count <= 64, and only when the
  /// context was built with an mmap (the cost driver leaves it null). Never marks
  /// the payload counter: a <=64-element shape tensor is metadata.
  const std::vector<int64_t>* input_const_ints(uint32_t slot) const;

  // --- Raw handles for BuiltinOpHandler's delegation to compute_flops -------
  const ir::Model& model() const { return *model_; }
  const ir::Graph& graph() const { return *graph_; }
  const ir::Node& node() const { return *node_; }

 private:
  const ir::Model* model_ = nullptr;
  const ir::Graph* graph_ = nullptr;
  const ir::Node* node_ = nullptr;
  const uint8_t* mmap_base_ = nullptr;  // set only by the shape-inference driver
  uint64_t mmap_size_ = 0;
  mutable std::vector<int64_t> const_scratch_;
  friend class Registry;
};

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------
/// FLOP count for one node; honest-unknown by default.
struct FlopResult {
  uint64_t flops = 0;  ///< meaningful only when `known`
  bool known = false;
  static FlopResult unknown() { return {}; }
  /// A known count; MAC=2 scaling is the caller's job.
  static FlopResult of(uint64_t f) { return {f, true}; }
};

/// Explicit color override for one node; defaults to the category color.
struct ColorResult {
  bool overridden = false;  ///< true when `rgba` should replace the category color
  Rgba8 rgba;
  static ColorResult use_category() { return {}; }
  static ColorResult explicit_color(Rgba8 c) { return {true, c}; }
};

/// Shape and dtype propagation for the output slots of one node.
///
/// Applied by the registry adapter: a shape is written only if the target value's
/// shape is empty, and a dtype carried only if it is Unknown, so a handler can
/// never clobber an already-resolved value. A dim of -1 is a legal dynamic dim.
struct ShapeResult {
  /// One resolved output slot.
  struct Out {
    uint32_t slot = 0;
    Shape shape;                        ///< empty means leave this slot's shape alone
    ir::DType dtype = ir::DType::Unknown;  ///< Unknown means do not carry a dtype
  };
  std::vector<Out> outputs;  ///< empty means the handler resolved nothing
  static ShapeResult none() { return {}; }
};

// ---------------------------------------------------------------------------
// OpHandler — implemented by BuiltinOpHandler, DeclarativeOpHandler, WasmOpHandler.
// ---------------------------------------------------------------------------
/// One op-type behaviour: category, optional color, FLOPs, shape rules.
///
/// category() is required; the rest default to use-category / unknown / none, so
/// adding a defaulted virtual later is a non-breaking, non-version-bumping change.
class OpHandler {
 public:
  virtual ~OpHandler() = default;
  /// The only required override: colors the node and selects its formula branch.
  virtual OpCategory category(const OpContext& ctx) const = 0;
  virtual ColorResult color(const OpContext&) const { return ColorResult::use_category(); }
  virtual FlopResult flops(const OpContext&) const { return FlopResult::unknown(); }
  virtual ShapeResult infer_shape(const OpContext&) const { return ShapeResult::none(); }
  /// Must equal kOpHandlerAbiVersion, else the handler is refused.
  virtual uint32_t api_version() const = 0;
};

}  // namespace netvis::plugin
