// SPDX-License-Identifier: Apache-2.0
// engine/OpCategory.h — map an op_type string to a coloring category.
//
// DECISION (spec §8.1): node header strips are colored by op category. The
// classification is pure logic (op string -> enum), so it lives in the engine
// and the view only maps category -> color. Keeps the palette decision in one
// place and testable without a GUI.
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace netvis {

/// Other MUST stay the LAST enumerator: the legend loop iterates up to Other and the
/// palette is indexed by enum value with an Other clamp. Insert new categories before
/// it; nothing serializes this enum, so their numeric values may shift.
enum class OpCategory : uint8_t {
  Conv,        // Conv, ConvTranspose, QLinearConv, ConvInteger
  MatMul,      // MatMul, Gemm, Linear, Einsum, QLinearMatMul, MatMulInteger, QGemm
  Activation,  // Relu, Gelu, Sigmoid, Tanh, Softmax, ...
  Norm,        // BatchNorm, LayerNorm, GroupNorm, RMSNorm, ...
  Pool,        // MaxPool, AveragePool, GlobalAveragePool, QLinear*Pool
  Elementwise, // Add, Mul, Sub, Div, Pow, Sqrt, QLinearAdd/Mul, ...
  Shape,       // Reshape, Transpose, Concat, Slice, Gather, Squeeze, ...
  Reduce,      // ReduceSum, ReduceMean, ReduceL1/L2, ArgMax/ArgMin, CumSum, ...
  Tensor,      // Constant, Cast, initializer-ish
  ControlFlow, // If, Loop, Scan
  IO,          // graph input/output markers
  Attention,   // (v0.4.0) Attention, MultiHeadAttention
  Recurrent,   // (v0.4.0) LSTM, GRU, RNN
  Quantize,    // (v0.4.0) QuantizeLinear/DequantizeLinear/DynamicQuantizeLinear markers
  Other,       // anything not matched above; must stay last
};

/// Classify an op_type, case-insensitively on the leading token and tolerating a
/// framework prefix such as "com.microsoft."; Other when nothing matches.
OpCategory categorize_op(std::string_view op_type);

/// Stable label for tests and legends, not the palette; "Other" when out of range.
const char* category_name(OpCategory c);

/// Inverse of category_name. nullopt for an unknown name, so a manifest typo is
/// rejected rather than silently becoming Other.
std::optional<OpCategory> category_from_name(std::string_view s);

}  // namespace netvis
