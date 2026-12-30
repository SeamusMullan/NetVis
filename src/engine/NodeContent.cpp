// SPDX-License-Identifier: Apache-2.0
// engine/NodeContent.cpp — see NodeContent.h for the contract.
#include "engine/NodeContent.h"

#include <algorithm>
#include <cstdio>
#include <initializer_list>

namespace netvis {

namespace {

constexpr const char* kEllipsis = "\xE2\x80\xA6";
constexpr const char* kTimes = "\xC3\x97";
constexpr size_t kMaxTitleChars = 28;
constexpr size_t kMaxNameChars = 32;
constexpr size_t kMaxRowNameChars = 18;
constexpr size_t kMaxAttrChars = 20;

struct OpInputs {
  std::string_view op;
  std::initializer_list<std::string_view> names;
};

// Input names by position, from the ONNX operator documentation and the TFLite
// kernels. Only operators that commonly take a weight or constant input are worth a
// row; anything else falls back to the tensor's own name.
const OpInputs kOpInputs[] = {
    {"Conv", {"X", "W", "B"}},
    {"ConvTranspose", {"X", "W", "B"}},
    {"ConvInteger", {"x", "w", "x_zero_point", "w_zero_point"}},
    {"QLinearConv",
     {"x", "x_scale", "x_zero_point", "w", "w_scale", "w_zero_point", "y_scale",
      "y_zero_point", "B"}},
    {"Gemm", {"A", "B", "C"}},
    {"MatMul", {"A", "B"}},
    {"MatMulInteger", {"A", "B", "a_zero_point", "b_zero_point"}},
    {"QLinearMatMul",
     {"a", "a_scale", "a_zero_point", "b", "b_scale", "b_zero_point", "y_scale",
      "y_zero_point"}},
    {"BatchNormalization", {"X", "scale", "B", "mean", "var"}},
    {"InstanceNormalization", {"input", "scale", "B"}},
    {"LayerNormalization", {"X", "Scale", "B"}},
    {"GroupNormalization", {"X", "scale", "bias"}},
    {"PRelu", {"X", "slope"}},
    {"LSTM",
     {"X", "W", "R", "B", "sequence_lens", "initial_h", "initial_c", "P"}},
    {"GRU", {"X", "W", "R", "B", "sequence_lens", "initial_h"}},
    {"RNN", {"X", "W", "R", "B", "sequence_lens", "initial_h"}},
    {"Add", {"A", "B"}},
    {"Sub", {"A", "B"}},
    {"Mul", {"A", "B"}},
    {"Div", {"A", "B"}},
    {"Pow", {"X", "Y"}},
    {"Equal", {"A", "B"}},
    {"Greater", {"A", "B"}},
    {"GreaterOrEqual", {"A", "B"}},
    {"Less", {"A", "B"}},
    {"LessOrEqual", {"A", "B"}},
    {"And", {"A", "B"}},
    {"Or", {"A", "B"}},
    {"Where", {"condition", "X", "Y"}},
    {"Clip", {"input", "min", "max"}},
    {"Gather", {"data", "indices"}},
    {"GatherElements", {"data", "indices"}},
    {"GatherND", {"data", "indices"}},
    {"ScatterElements", {"data", "indices", "updates"}},
    {"ScatterND", {"data", "indices", "updates"}},
    {"Reshape", {"data", "shape"}},
    {"Expand", {"input", "shape"}},
    {"Tile", {"input", "repeats"}},
    {"Slice", {"data", "starts", "ends", "axes", "steps"}},
    {"Split", {"input", "split"}},
    {"Squeeze", {"data", "axes"}},
    {"Unsqueeze", {"data", "axes"}},
    {"Pad", {"data", "pads", "constant_value", "axes"}},
    {"Resize", {"X", "roi", "scales", "sizes"}},
    {"TopK", {"X", "K"}},
    {"OneHot", {"indices", "depth", "values"}},
    {"Range", {"start", "limit", "delta"}},
    {"CumSum", {"x", "axis"}},
    {"ReduceSum", {"data", "axes"}},
    {"ReduceMean", {"data", "axes"}},
    {"ReduceMax", {"data", "axes"}},
    {"ReduceMin", {"data", "axes"}},
    {"QuantizeLinear", {"x", "y_scale", "y_zero_point"}},
    {"DequantizeLinear", {"x", "x_scale", "x_zero_point"}},
    {"CONV_2D", {"input", "filter", "bias"}},
    {"DEPTHWISE_CONV_2D", {"input", "filter", "bias"}},
    {"TRANSPOSE_CONV", {"output_shape", "weights", "input", "bias"}},
    {"FULLY_CONNECTED", {"input", "weights", "bias"}},
    {"RESHAPE", {"tensor", "shape"}},
    {"PAD", {"tensor", "paddings"}},
    {"TRANSPOSE", {"input", "perm"}},
    {"MEAN", {"input", "axis"}},
};

// True for the bytes that START a UTF-8 character.
bool utf8_start(char c) { return (static_cast<unsigned char>(c) & 0xC0u) != 0x80u; }

size_t utf8_length(std::string_view s) {
  return static_cast<size_t>(std::count_if(s.begin(), s.end(), utf8_start));
}

// Byte offset of character `n`, or the size when there are fewer.
size_t utf8_offset(std::string_view s, size_t n) {
  size_t seen = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    if (!utf8_start(s[i])) continue;
    if (seen == n) return i;
    ++seen;
  }
  return s.size();
}

std::string cut_end(std::string_view s, size_t max_chars) {
  if (utf8_length(s) <= max_chars) return std::string(s);
  return std::string(s.substr(0, utf8_offset(s, max_chars))) + kEllipsis;
}

// The part of a tensor name after its module path: "features.0.weight" -> "weight".
std::string_view leaf_name(std::string_view s) {
  const size_t at = s.find_last_of("/.");
  return at == std::string_view::npos || at + 1 >= s.size() ? s : s.substr(at + 1);
}

// Joins list items until the text is already too long to show, so a million-entry
// attribute costs no more than a short one.
template <typename V, typename Fn>
std::string join(const V& items, size_t max_chars, Fn&& text) {
  std::string out;
  for (size_t i = 0; i < items.size(); ++i) {
    if (i) out += ", ";
    out += text(items[i]);
    if (out.size() > max_chars * 4) break;  // 4 bytes per character at most
  }
  return out;
}

std::string float_text(double f) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%g", f);
  return buf;
}

}  // namespace

float NodeContent::height() const {
  const size_t n = lines();
  if (n == 0) return kNodeHeaderH;
  return kNodeHeaderH + 2.0f * kNodeBodyPadY + static_cast<float>(n) * kNodeRowH;
}

std::string_view op_input_name(std::string_view op_type, uint32_t slot) {
  for (const OpInputs& o : kOpInputs)
    if (o.op == op_type)
      return slot < o.names.size() ? *(o.names.begin() + slot) : std::string_view{};
  return {};
}

std::string dims_string(const SmallVec<int64_t, 6>& shape) {
  if (shape.empty()) return "scalar";
  std::string out;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i) out += kTimes;
    out += shape[i] < 0 ? std::string("?") : std::to_string(shape[i]);
  }
  return out;
}

std::string_view edge_label(const ir::ValueInfo& v, char (&buf)[48]) {
  constexpr size_t kMaxChars = 20;  // "1×1500×1024" fits; a line of six dims does not
  size_t len = 0, chars = 0;
  for (size_t i = 0; i < v.shape.size(); ++i) {
    char dim[24];
    const int n = v.shape[i] < 0
                      ? std::snprintf(dim, sizeof(dim), "?")
                      : std::snprintf(dim, sizeof(dim), "%lld", static_cast<long long>(v.shape[i]));
    const std::string_view times = i > 0 ? std::string_view(kTimes) : std::string_view();
    chars += static_cast<size_t>(n) + (i > 0 ? 1 : 0);
    if (chars > kMaxChars || len + times.size() + static_cast<size_t>(n) > sizeof(buf)) return {};
    std::copy(times.begin(), times.end(), buf + len);
    len += times.size();
    std::copy(dim, dim + n, buf + len);
    len += static_cast<size_t>(n);
  }
  return {buf, len};
}

std::string elide_middle(std::string_view s, size_t max_chars) {
  const size_t len = utf8_length(s);
  if (len <= max_chars) return std::string(s);
  if (max_chars < 3) return cut_end(s, max_chars);
  const size_t head = (max_chars - 1) / 2;
  const size_t tail = max_chars - 1 - head;
  std::string out(s.substr(0, utf8_offset(s, head)));
  out += kEllipsis;
  out += s.substr(utf8_offset(s, len - tail));
  return out;
}

std::string attr_value_string(const ir::Model& model, const ir::AttrValue& v,
                              size_t max_chars) {
  using Kind = ir::AttrValue::Kind;
  std::string out;
  switch (v.kind) {
    case Kind::None: break;
    case Kind::Int: out = std::to_string(v.i); break;
    case Kind::Float: out = float_text(v.f); break;
    case Kind::String: out = std::string(model.str(v.s).substr(0, max_chars * 4 + 4)); break;
    case Kind::Ints:
      out = join(v.ints, max_chars, [](int64_t i) { return std::to_string(i); });
      break;
    case Kind::Floats: out = join(v.floats, max_chars, float_text); break;
    case Kind::Strings:
      out = join(v.strings, max_chars, [&](StringId s) {
        return std::string(model.str(s).substr(0, max_chars * 4 + 4));
      });
      break;
    case Kind::Tensor: out = dims_string(v.tensor.shape); break;
    case Kind::Graph: out = "graph"; break;
  }
  // A line break inside a string attribute would spill out of the row.
  std::replace_if(out.begin(), out.end(), [](char c) { return c == '\n' || c == '\r' || c == '\t'; },
                  ' ');
  return cut_end(out, max_chars);
}

static bool has_named_slots(const ir::Model& model) {
  const std::string_view format = model.str(model.format_name);
  return format == "ONNX" || format == "TFLite";
}

std::string_view input_slot_name(const ir::Model& model, const ir::Node& n, uint32_t slot) {
  return has_named_slots(model) ? op_input_name(model.str(n.op_type), slot) : std::string_view{};
}

NodeContentBuilder::NodeContentBuilder(const ir::Model& model, uint32_t graph_index,
                                       const CollapseTree& collapse,
                                       NodeContentOptions options)
    : model_(model), collapse_(collapse), options_(options) {
  if (graph_index >= model.graphs.size()) return;
  graph_ = &model.graphs[graph_index];
  named_slots_ = has_named_slots(model);
  if (!options_.weights) return;
  weight_by_name_.reserve(graph_->initializers.size());
  for (uint32_t i = 0; i < graph_->initializers.size(); ++i) {
    const StringId name = graph_->initializers[i].name;
    if (name.valid()) weight_by_name_.emplace(name.id, i);
  }
}

NodeContent NodeContentBuilder::build(const DisplayNode& d) const {
  NodeContent c;
  if (d.is_group) {
    const std::vector<CollapseGroup>& groups = collapse_.groups();
    if (d.group_index < groups.size()) {
      const CollapseGroup& g = groups[d.group_index];
      c.title = elide_middle(g.label, kMaxTitleChars);
      c.subtitle = kTimes + std::to_string(g.instances);
    }
    if (c.title.empty()) c.title = "node";
    return c;
  }
  if (d.is_io()) {
    if (graph_ != nullptr && d.io_value < graph_->values.size())
      c.title = elide_middle(model_.str(graph_->values[d.io_value].name), kMaxTitleChars);
    if (c.title.empty()) c.title = d.io_output ? "output" : "input";
    return c;
  }
  if (graph_ == nullptr || d.ir_node >= graph_->nodes.size()) {
    c.title = "node";
    return c;
  }

  const ir::Graph& g = *graph_;
  const ir::Node& n = g.nodes[d.ir_node];
  const std::string_view op = model_.str(n.op_type);
  c.title = op.empty() ? std::string("node") : elide_middle(op, kMaxTitleChars);
  if (options_.names) c.subtitle = elide_middle(model_.str(n.name), kMaxNameChars);

  size_t hidden = 0;
  auto add = [&](std::string_view name, std::string value, int32_t initializer) {
    c.rows.push_back(NodeRow{elide_middle(name, kMaxRowNameChars), std::move(value), initializer});
  };

  if (options_.weights) {
    for (uint32_t s = 0; s < n.inputs.count; ++s) {
      const size_t ref = static_cast<size_t>(n.inputs.begin) + s;
      if (ref >= g.edge_refs.size()) break;
      const uint32_t v = g.edge_refs[ref];
      if (v >= g.values.size()) continue;
      const auto it = weight_by_name_.find(g.values[v].name.id);
      if (it == weight_by_name_.end()) continue;
      if (c.rows.size() >= kMaxNodeRows) {
        ++hidden;
        continue;
      }
      std::string_view name = named_slots_ ? op_input_name(op, s) : std::string_view{};
      if (name.empty()) name = leaf_name(model_.str(g.values[v].name));
      add(name, dims_string(g.initializers[it->second].shape), static_cast<int32_t>(it->second));
    }
  }

  if (options_.attributes) {
    // By name, as Netron does: the order in the file is the exporter's accident.
    std::vector<const ir::Attribute*> attrs;
    for (uint32_t a = 0; a < n.attributes.count; ++a) {
      const size_t i = static_cast<size_t>(n.attributes.begin) + a;
      if (i >= g.attributes.size()) break;
      attrs.push_back(&g.attributes[i]);
    }
    std::stable_sort(attrs.begin(), attrs.end(), [&](const auto* a, const auto* b) {
      return model_.str(a->name) < model_.str(b->name);
    });
    for (const ir::Attribute* a : attrs) {
      if (c.rows.size() >= kMaxNodeRows) {
        ++hidden;
        continue;
      }
      add(model_.str(a->name), "= " + attr_value_string(model_, a->value, kMaxAttrChars), -1);
    }
  }
  if (hidden > 0) c.rows.push_back(NodeRow{{}, "+" + std::to_string(hidden) + " more", -1});
  return c;
}

}  // namespace netvis
