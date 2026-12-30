// SPDX-License-Identifier: Apache-2.0
// view/PropertiesPanel.cpp — the "Properties" inspector panel (spec §8.2).
//
// What the FILE says about the selection, in Netron's order: a node's type, name,
// attributes, inputs and outputs, where each input opens in place and a weight can be
// inspected from there; a model input or output; a collapsed group; or, with nothing
// selected, the model with its inputs, outputs and metadata. What NetVis computes is in
// the Analyzer panel (CostPanel.cpp).
//
// PERF/DECISION: this panel reads ONLY structural IR (already parsed and
// published on the main thread) — never a tensor payload. The Inspect button on
// a Tensor attribute defers to App::inspect_tensor(), which kicks the single
// payload-reading job (spec §2.1). Param counts sum TensorRef::elem_count(),
// which is pure shape arithmetic, so "total params" costs nothing at the bytes
// level even for multi-GB models.
#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "imgui.h"

// LayoutEngine.h defines SizeFn, which the frozen ModelSession.h (pulled in by
// App.h) references without including it; include it first so App.h compiles.
#include "engine/LayoutEngine.h"
#include "engine/NodeContent.h"
#include "engine/OpCategory.h"
#include "engine/ViewFile.h"  // kAttrFilterUiBytes
#include "engine/plugin/Registry.h"
#include "ir/IR.h"
#include "parsers/gguf/GgufMetadata.h"  // #44: well-known GGUF KV grouping
#include "view/App.h"
#include "view/GraphNav.h"
#include "view/PanelHelpers.h"

namespace netvis {

namespace {

using panel_detail::copyable_text;
using panel_detail::copyable_text_fmt;
using panel_detail::grouped_count;
using panel_detail::human_bytes;
using panel_detail::node_to_json;
using panel_detail::resolve_edge_value;
using panel_detail::shape_string;

constexpr float kKeyColumn = 90.0f;  // where the value of a key/value line starts

// One "key  value" line. Only the value is a copy box (#152): nobody pastes the key.
void kv(const char* key, std::string_view value) {
  ImGui::TextDisabled("%s", key);
  ImGui::SameLine(kKeyColumn * ImGui::GetFontSize() / 15.0f);
  copyable_text(key, value.empty() ? std::string_view("-") : value);
}

std::string type_string(const ir::Model& model, ir::DType dtype, StringId label) {
  if (dtype == ir::DType::Unknown && label.valid()) return std::string(model.str(label));
  return ir::dtype_name(dtype);
}

// The initializer behind each input of the selected node, or -1. Kept for one node, so
// the search through every weight of the graph runs once per selection.
const std::vector<int32_t>& weights_of_node(const App& app, const ir::Model& model,
                                            const ir::Graph& g, uint32_t node_index) {
  struct Cache {
    const ir::Model* model = nullptr;
    uint64_t generation = 0;
    const ir::Graph* graph = nullptr;
    uint32_t node = UINT32_MAX;
    std::vector<int32_t> slots;
  };
  static Cache c;  // main thread only
  const uint64_t gen = const_cast<App&>(app).session().generation();
  if (c.model == &model && c.generation == gen && c.graph == &g && c.node == node_index)
    return c.slots;
  c = Cache{&model, gen, &g, node_index, {}};
  const ir::Node& n = g.nodes[node_index];
  c.slots.assign(n.inputs.count, -1);
  for (uint32_t s = 0; s < n.inputs.count; ++s) {
    const uint32_t v = resolve_edge_value(g, n.inputs, s);
    if (v >= g.values.size() || g.values[v].producer >= 0) continue;
    for (size_t t = 0; t < g.initializers.size(); ++t) {
      if (g.initializers[t].name != g.values[v].name) continue;
      c.slots[s] = static_cast<int32_t>(t);
      break;
    }
  }
  return c.slots;
}

// One input or output: its role, then the value's name, which opens in place to the type,
// the shape and where the value comes from. `weight` is an index into the initializers, or
// -1. The arrow at the right goes to the box the value comes from.
void draw_value_row(App& app, const ir::Model& model, const ir::Graph& g, uint32_t value_idx,
                    std::string_view role, int32_t weight, int row_id) {
  ImGui::PushID(row_id);
  ImGui::AlignTextToFramePadding();
  ImGui::TextDisabled("%.*s", static_cast<int>(role.size()), role.data());
  ImGui::SameLine(kKeyColumn * ImGui::GetFontSize() / 15.0f);
  if (value_idx >= g.values.size()) {
    ImGui::TextDisabled("(none)");  // an optional input the model leaves out
    ImGui::PopID();
    return;
  }
  const ir::ValueInfo& vi = g.values[value_idx];
  const ir::TensorRef* t = weight >= 0 && static_cast<size_t>(weight) < g.initializers.size()
                               ? &g.initializers[static_cast<size_t>(weight)]
                               : nullptr;
  const std::string_view name = model.str(vi.name);
  const std::string shape = t != nullptr      ? dims_string(t->shape)
                            : vi.shape.empty() ? std::string()
                                               : dims_string(vi.shape);

  // A node's own output comes from the node itself: nowhere to go.
  const int32_t sel = app.view().selected_display;
  const auto& display = app.session().collapse().display_nodes();
  const bool own_output = sel >= 0 && static_cast<size_t>(sel) < display.size() &&
                          display[static_cast<size_t>(sel)].is_leaf() && vi.producer >= 0 &&
                          display[static_cast<size_t>(sel)].ir_node ==
                              static_cast<uint32_t>(vi.producer);
  const bool has_source =
      t == nullptr && !own_output && (vi.producer >= 0 || panel_detail::display_index_for_io(
                                               app.session().collapse(), value_idx) >= 0);
  const float arrow_w = ImGui::GetFrameHeight();
  const float right = ImGui::GetContentRegionAvail().x + ImGui::GetCursorPosX();
  const std::string label =
      elide_middle(name.empty() ? std::string_view("(unnamed)") : name, 40) + "###value";
  // The shape follows the name when there is room for it.
  const float shape_x = ImGui::GetCursorPosX() + ImGui::GetTreeNodeToLabelSpacing() +
                        ImGui::CalcTextSize(label.c_str(), nullptr, true).x +
                        ImGui::GetFontSize() * 0.8f;
  const bool open = ImGui::TreeNodeEx(
      label.c_str(), ImGuiTreeNodeFlags_SpanAvailWidth | ImGuiTreeNodeFlags_AllowOverlap |
                         ImGuiTreeNodeFlags_FramePadding);
  if (!shape.empty() && shape_x + ImGui::CalcTextSize(shape.c_str()).x < right - arrow_w) {
    ImGui::SameLine(shape_x);
    ImGui::TextDisabled("%s", shape.c_str());
  }
  if (has_source) {
    ImGui::SameLine(right - arrow_w);
    if (ImGui::ArrowButton("go", ImGuiDir_Right)) {
      app.view().selected_value = static_cast<int32_t>(value_idx);
      nav_jump_to_value_producer(app, value_idx);
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Go to where this value comes from");
  }
  if (open) {
    if (!name.empty()) kv("name", name);
    kv("type", t != nullptr ? type_string(model, t->dtype, t->dtype_label)
                            : std::string(ir::dtype_name(vi.dtype)));
    kv("shape", shape.empty() ? std::string_view("unknown") : std::string_view(shape));
    if (t != nullptr) {
      kv("size", human_bytes(t->byte_len));
      if (t->external_path.valid()) kv("file", model.str(t->external_path));
      if (ImGui::SmallButton("Inspect values")) app.inspect_tensor(*t);
    } else if (vi.producer >= 0 && static_cast<size_t>(vi.producer) < g.nodes.size()) {
      const ir::Node& from = g.nodes[static_cast<size_t>(vi.producer)];
      std::string text(model.str(from.op_type));
      if (const std::string_view fn = model.str(from.name); !fn.empty())
        (text += "  ") += fn;
      kv("from", text);
    }
    ImGui::TreePop();
  }
  ImGui::PopID();
}

// Render the typed attribute table for a node (spec §8.2). #60: a filter box lets
// the user narrow long attribute lists by name (match on attr name; a common ask
// for big fused ops with dozens of attrs). Filter state lives in the active tab's
// ViewState (per-tab, v0.8.0 #62) so switching tabs never carries a stale filter
// onto another model; it is also cleared whenever the selected node changes.
void draw_attributes(App& app, const ir::Model& model, const ir::Graph& g,
                     const ir::Node& node) {
  if (node.attributes.count == 0) {
    ImGui::TextDisabled("(no attributes)");
    return;
  }

  ViewState& vs = app.view();

  // Reset the filter when the selected node changes so the box never carries a
  // stale filter onto a different node. Keyed by (graph,node).
  const uint64_t this_key = panel_detail::attr_filter_key(
      app.session().current_graph(), static_cast<uint32_t>(&node - g.nodes.data()));
  if (this_key != vs.attr_filter_key) {
    vs.attr_filter_key = this_key;
    vs.attr_filter.clear();
  }

  // Only show the filter box once there are enough attributes to warrant it.
  // Char buffer synced to vs.attr_filter (imgui_stdlib not built), as in the
  // tensor table.
  const bool show_filter = node.attributes.count > 6;
  if (show_filter) {
    char filter_buf[kAttrFilterUiBytes];  // a restored filter is cut to fit (ViewFile.h)
    std::snprintf(filter_buf, sizeof(filter_buf), "%s", vs.attr_filter.c_str());
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::InputTextWithHint("##attr_filter", "filter attributes...",
                                 filter_buf, sizeof(filter_buf)))
      vs.attr_filter = filter_buf;
  }
  const std::string_view needle(vs.attr_filter);  // icontains folds case both sides

  // By name, as in the node boxes: the order in the file is the exporter's accident.
  std::vector<uint32_t> order;
  for (uint32_t a = 0; a < node.attributes.count; ++a) {
    const size_t ai = static_cast<size_t>(node.attributes.begin) + a;
    if (ai >= g.attributes.size()) break;  // defensive: malformed range
    order.push_back(static_cast<uint32_t>(ai));
  }
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    return model.str(g.attributes[a].name) < model.str(g.attributes[b].name);
  });

  const ImGuiTableFlags flags = ImGuiTableFlags_Resizable | ImGuiTableFlags_NoSavedSettings;
  if (!ImGui::BeginTable("attrs", 2, flags)) return;
  ImGui::TableSetupColumn("name", ImGuiTableColumnFlags_WidthFixed,
                          130.0f * ImGui::GetFontSize() / 15.0f);
  ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch);

  uint32_t shown = 0;
  for (const uint32_t ai : order) {
    const ir::Attribute& attr = g.attributes[ai];
    if (!needle.empty() && !panel_detail::icontains(model.str(attr.name), needle))
      continue;  // #60: filtered out by name
    ++shown;
    ImGui::TableNextRow();
    // #152: the ID scope now opens BEFORE column 0 because the attribute NAME is
    // copyable too, and its copy-box needs an id unique to this row.
    ImGui::PushID(static_cast<int>(ai));
    ImGui::TableSetColumnIndex(0);
    std::string_view aname = model.str(attr.name);
    copyable_text("aname", aname.empty() ? std::string_view("(unnamed)") : aname);

    ImGui::TableSetColumnIndex(1);
    const ir::AttrValue& v = attr.value;
    switch (v.kind) {
      case ir::AttrValue::Kind::None:
        ImGui::TextDisabled("-");
        break;
      case ir::AttrValue::Kind::Int:
        copyable_text_fmt("v", "%lld", static_cast<long long>(v.i));
        break;
      case ir::AttrValue::Kind::Float:
        copyable_text_fmt("v", "%g", v.f);
        break;
      case ir::AttrValue::Kind::String: {
        copyable_text("v", model.str(v.s));
        break;
      }
      // Ints/Floats/Strings stay ImGui::TextWrapped: ImGui's multiline
      // InputText has no word wrap, so a #152 copy-box would turn a wrapped
      // "[1, 1, 2, 2, ...]" into one horizontally-scrolling line. The #57 "Copy
      // as JSON" button above this table already lifts every attribute out.
      case ir::AttrValue::Kind::Ints: {
        std::string s = "[";
        for (size_t i = 0; i < v.ints.size(); ++i) {
          if (i) s += ", ";
          s += std::to_string(v.ints[i]);
        }
        s += "]";
        ImGui::TextWrapped("%s", s.c_str());
        break;
      }
      case ir::AttrValue::Kind::Floats: {
        std::string s = "[";
        char buf[32];
        for (size_t i = 0; i < v.floats.size(); ++i) {
          if (i) s += ", ";
          std::snprintf(buf, sizeof(buf), "%g", v.floats[i]);
          s += buf;
        }
        s += "]";
        ImGui::TextWrapped("%s", s.c_str());
        break;
      }
      case ir::AttrValue::Kind::Strings: {
        std::string s = "[";
        for (size_t i = 0; i < v.strings.size(); ++i) {
          if (i) s += ", ";
          s += std::string(model.str(v.strings[i]));
        }
        s += "]";
        ImGui::TextWrapped("%s", s.c_str());
        break;
      }
      case ir::AttrValue::Kind::Tensor: {
        // One-line "dtype shape" + an Inspect button (the ONLY route to payload
        // bytes — deferred to the async decode job, spec §2.1).
        std::string line = ir::dtype_name(v.tensor.dtype);
        line += " ";
        line += shape_string(v.tensor.shape);
        copyable_text("v", line);
        ImGui::SameLine();
        if (ImGui::SmallButton("Inspect")) app.inspect_tensor(v.tensor);
        break;
      }
      case ir::AttrValue::Kind::Graph: {
        ImGui::TextDisabled("subgraph");
        ImGui::SameLine();
        if (ImGui::SmallButton("Dive in") && v.graph >= 0) {
          app.enter_subgraph(static_cast<uint32_t>(v.graph));
        }
        break;
      }
    }
    ImGui::PopID();
  }
  ImGui::EndTable();
  if (shown == 0 && !needle.empty())
    ImGui::TextDisabled("(no attributes match \"%s\")", vs.attr_filter.c_str());
}

// The MODEL ROOT view shown when nothing is selected (spec §8.2).
void draw_model_root(App& app, const ir::Model& model) {
  ImGui::SeparatorText("Model");
  kv("format", model.str(model.format_name));
  kv("producer", model.str(model.producer));
  kv("version", model.str(model.version_info));

  // The inputs and outputs of the graph on screen. The input and output boxes at the end
  // of the display list are that list, already without the weights.
  const uint32_t gi = app.session().current_graph();
  const auto& display = app.session().collapse().display_nodes();
  if (gi < model.graphs.size() && !display.empty() && display.back().is_io()) {
    size_t first = display.size();
    while (first > 0 && display[first - 1].is_io()) --first;
    for (const bool output : {false, true}) {
      ImGui::SeparatorText(output ? "Outputs" : "Inputs");
      int n = 0;
      for (size_t i = first; i < display.size(); ++i) {
        if (display[i].io_output != output) continue;
        draw_value_row(app, model, model.graphs[gi], display[i].io_value, std::to_string(n),
                       -1, static_cast<int>(i));
        ++n;
      }
      if (n == 0) ImGui::TextDisabled("(none)");
    }
  }

  // #44: GGUF metadata summary. GGUF is table-mode (has_graph==false), so this
  // model-root view is what a GGUF user sees in Properties (the tensor table
  // never selects a node). The parser already dropped every KV into
  // model.metadata; here we pull the well-known keys (arch / quant / rope /
  // attention / context length / block count …) into labelled groups ABOVE the
  // raw KV table so the model's shape reads at a glance. Empty when not GGUF or
  // when none of the recognised keys are present, so it self-hides.
  {
    // Cache the grouped summary per (model ptr, generation) — it's a pure function
    // of the immutable metadata, so rebuilding its ~28×N key scans + string allocs
    // every frame (this is the view a GGUF user sits on) is pure waste. Same
    // (pointer, generation) cache pattern as the cost/detect caches.
    static const ir::Model* gg_model = nullptr;
    static uint64_t gg_gen = UINT64_MAX;
    static std::vector<gguf::GgufSummaryGroup> gg_groups;
    const uint64_t gen = app.session().generation();
    if (gg_model != &model || gg_gen != gen) {
      gg_model = &model;
      gg_gen = gen;
      gg_groups = gguf::summarize_gguf_metadata(model);
    }
    const std::vector<gguf::GgufSummaryGroup>& groups = gg_groups;
    if (!groups.empty()) {
      ImGui::SeparatorText("GGUF");
      const ImGuiTableFlags gflags =
          ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg;
      for (const gguf::GgufSummaryGroup& grp : groups) {
        // Groups open by default so the summary is visible without a click.
        if (!ImGui::CollapsingHeader(grp.title.c_str(),
                                     ImGuiTreeNodeFlags_DefaultOpen))
          continue;
        ImGui::PushID(grp.title.c_str());
        if (ImGui::BeginTable("ggufgrp", 2, gflags)) {
          ImGui::TableSetupColumn("key", ImGuiTableColumnFlags_WidthFixed, 180.0f);
          ImGui::TableSetupColumn("value");
          for (const gguf::GgufSummaryItem& it : grp.items) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(it.label.c_str());
            ImGui::TableSetColumnIndex(1);
            ImGui::TextWrapped("%s", it.value.c_str());
          }
          ImGui::EndTable();
        }
        ImGui::PopID();
      }
    }
  }

  // Metadata table (opset / ir version etc. live here per parser convention).
  if (!model.metadata.empty()) {
    ImGui::SeparatorText("Metadata");
    const ImGuiTableFlags flags = ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg;
    if (ImGui::BeginTable("meta", 2, flags)) {
      ImGui::TableSetupColumn("key", ImGuiTableColumnFlags_WidthFixed, 160.0f);
      ImGui::TableSetupColumn("value");
      ImGui::TableHeadersRow();
      for (const auto& [k, val] : model.metadata) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::TextUnformatted(std::string(model.str(k)).c_str());
        ImGui::TableSetColumnIndex(1);
        ImGui::TextWrapped("%s", std::string(model.str(val)).c_str());
      }
      ImGui::EndTable();
    }
  }

  // Cheap graph stats: no payload reads — elem_count() is shape arithmetic only.
  ImGui::SeparatorText("Graph stats");
  uint64_t node_count = 0, edge_count = 0;
  int64_t total_params = 0;
  for (const ir::Graph& g : model.graphs) {
    node_count += g.nodes.size();
    edge_count += g.edge_refs.size();
    for (const ir::TensorRef& t : g.initializers) total_params += t.elem_count();
  }
  // has_graph == false models keep their tensors flat (spec §8.6).
  for (const ir::TensorRef& t : model.flat_tensors) total_params += t.elem_count();

  // #152: label and value are submitted as two items so the copy-box wraps the
  // number ALONE — pasting "nodes:   12,345" into a spreadsheet helps nobody.
  // SameLine(0,0) adds no spacing, so the column alignment baked into the
  // trailing spaces of each label is exactly what it was.
  auto stat = [](const char* id, const char* label, std::string_view val) {
    ImGui::TextUnformatted(label);
    ImGui::SameLine(0.0f, 0.0f);
    copyable_text(id, val);
  };
  stat("graphs", "graphs:  ", std::to_string(model.graphs.size()));
  stat("nodes", "nodes:   ", grouped_count(static_cast<int64_t>(node_count)));
  stat("edges", "edges:   ", grouped_count(static_cast<int64_t>(edge_count)));
  stat("params", "params:  ", grouped_count(total_params));
  if (model.unlocated_weights > 0)
    ImGui::TextDisabled("(lower bound: %llu packed value(s) not located)",
                        static_cast<unsigned long long>(model.unlocated_weights));
}

}  // namespace

// Draw the Properties panel. Called once per frame from App::frame() (spec §8.2).
void draw_properties_panel(App& app) {
  if (!ImGui::Begin("Properties")) {
    ImGui::End();
    return;
  }

  ModelSession& session = app.session();
  const ir::Model* model = session.model();
  if (!model) {
    ImGui::TextDisabled("No model loaded.");
    ImGui::End();
    return;
  }

  const int32_t sel = app.view().selected_display;
  const CollapseTree& collapse = session.collapse();
  const auto& display = collapse.display_nodes();

  // Nothing (validly) selected -> MODEL ROOT.
  if (sel < 0 || static_cast<size_t>(sel) >= display.size()) {
    draw_model_root(app, *model);
    ImGui::End();
    return;
  }

  const DisplayNode& dn = display[static_cast<size_t>(sel)];

  // GROUP selection (spec §8.2): label / instances / member count / toggle.
  if (dn.is_group) {
    const auto& groups = collapse.groups();
    if (dn.group_index >= groups.size()) {
      draw_model_root(app, *model);
      ImGui::End();
      return;
    }
    const CollapseGroup& grp = groups[dn.group_index];
    ImGui::SeparatorText("Collapsed group");
    ImGui::TextUnformatted("label:    ");
    ImGui::SameLine(0.0f, 0.0f);
    copyable_text("grplabel",
                  grp.label.empty() ? std::string_view("(group)")
                                    : std::string_view(grp.label));
    ImGui::TextUnformatted("instances: ");
    ImGui::SameLine(0.0f, 0.0f);
    copyable_text_fmt("grpinst", "%u", grp.instances);
    ImGui::TextUnformatted("members:  ");
    ImGui::SameLine(0.0f, 0.0f);
    copyable_text_fmt("grpmem", "%zu nodes", grp.member_nodes.size());
    const char* btn = dn.expanded ? "Collapse" : "Expand";
    if (ImGui::Button(btn)) session.toggle_group(dn.group_index);
    ImGui::End();
    return;
  }

  // A graph input or output: the value it stands for.
  if (dn.is_io() && session.current_graph() < model->graphs.size() &&
      dn.io_value < model->graphs[session.current_graph()].values.size()) {
    const ir::ValueInfo& v = model->graphs[session.current_graph()].values[dn.io_value];
    const std::string_view name = model->str(v.name);
    ImGui::SeparatorText(dn.io_output ? "Output" : "Input");
    kv("name", name);
    kv("type", ir::dtype_name(v.dtype));
    kv("shape", v.shape.empty() ? std::string("unknown") : dims_string(v.shape));
    ImGui::End();
    return;
  }

  // LEAF NODE selection: op_type / name / category / attrs / inputs / outputs.
  uint32_t gi = session.current_graph();
  if (gi >= model->graphs.size() || dn.ir_node >= model->graphs[gi].nodes.size()) {
    draw_model_root(app, *model);
    ImGui::End();
    return;
  }
  const ir::Graph& g = model->graphs[gi];
  const ir::Node& node = g.nodes[dn.ir_node];

  std::string_view op = model->str(node.op_type);
  std::string_view name = model->str(node.name);
  OpCategory cat = plugin::resolve_category(*model, g, node);  // v0.6.0 #8

  ImGui::SeparatorText("Node");
  kv("type", op.empty() ? std::string_view("?") : op);
  kv("name", name.empty() ? std::string_view("(unnamed)") : name);
  kv("category", category_name(cat));

  // #57: copy the whole node (op/attrs/input-output shapes) as JSON.
  if (ImGui::SmallButton("Copy as JSON")) {
    std::string js = panel_detail::node_to_json(*model, g, node);
    ImGui::SetClipboardText(js.c_str());
  }

  if (node.attributes.count > 0) {
    ImGui::SeparatorText("Attributes");
    draw_attributes(app, *model, g, node);
  }

  ImGui::SeparatorText("Inputs");
  const std::vector<int32_t>& weights = weights_of_node(app, *model, g, dn.ir_node);
  for (uint32_t s = 0; s < node.inputs.count; ++s) {
    std::string role(input_slot_name(*model, node, s));
    if (role.empty()) role = std::to_string(s);
    draw_value_row(app, *model, g, resolve_edge_value(g, node.inputs, s), role,
                   s < weights.size() ? weights[s] : -1, static_cast<int>(s));
  }
  if (node.inputs.count == 0) ImGui::TextDisabled("(none)");

  ImGui::SeparatorText("Outputs");
  // Offset ids, so that input and output rows never share one.
  for (uint32_t s = 0; s < node.outputs.count; ++s)
    draw_value_row(app, *model, g, resolve_edge_value(g, node.outputs, s), std::to_string(s), -1,
                   static_cast<int>(s) + 100000);
  if (node.outputs.count == 0) ImGui::TextDisabled("(none)");

  ImGui::End();
}

}  // namespace netvis
