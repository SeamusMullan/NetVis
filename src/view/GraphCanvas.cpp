// SPDX-License-Identifier: Apache-2.0
// view/GraphCanvas.cpp — the interactive graph view (spec §8.1).
//
// DECISION (spec §8.1): the ENTIRE graph is drawn inside ONE ImGui child region
// using a single ImDrawList — there is NOT one ImGui widget per node. A 100k-node
// graph would die under 100k Buttons; instead we cull to the visible world rect
// and emit raw draw commands, so per-frame cost is O(visible), not O(nodes).
// Hit-testing is likewise done against the culled boxes, not via ImGui items.
//
// #99 (v0.9.3): "cull to the visible rect" originally meant TESTING every box and
// every edge against that rect each frame — the emit was O(visible) but the sweep
// was O(total), so zooming into a corner of a 100k-node graph cost exactly what
// showing all of it did. A SpatialIndex over the published layout now supplies the
// candidates, and the per-frame label allocations are gone with it.
#define IMGUI_DEFINE_MATH_OPERATORS
#include "engine/LayoutEngine.h"
#include "engine/TextMetrics.h"
#include "view/App.h"
#include "view/CanvasTheme.h"
#include "view/CategoryCue.h"  // #104: draws the non-colour category cue
#include "view/CostPanel.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "imgui.h"
#include "imgui_internal.h"  // ImBezierCubicClosestPoint (#18 edge hit-test)

#include "engine/CostModel.h"    // #14: CostReport per-node flops (path weights)
#include "engine/NodeContent.h"
#include "engine/GraphAdjacency.h"  // #14: longest_cost_path
#include "engine/OpCategory.h"
#include "engine/SpatialIndex.h"  // #99: O(visible) box/edge queries
#include "engine/plugin/Registry.h"
#include "view/DiffPanel.h"
#include "view/GraphNav.h"
#include "view/PanelHelpers.h"
#include "view/PlatformGestures.h"  // #158: macOS precise-scroll flag (stub elsewhere)
#include "view/TextContrast.h"  // #150: per-node label colour from the fill

namespace netvis {

namespace {

struct ReadabilityCache {
  uint64_t key_generation = UINT64_MAX;
  uint32_t key_graph = UINT32_MAX;
  uint64_t key_collapse = UINT64_MAX;
  bool valid = false;
  std::vector<uint8_t> is_const_source;   // indexed by display id
  std::vector<uint16_t> const_badge;      // indexed by display id
};

// #153: node_is_const_source USED to be defined here. The layered layout now
// sinks constants to the layer above their consumer and needs the same notion of
// "constant", and two copies of the predicate would let the canvas hide a box the
// layout had not treated as a constant. It lives in engine/LayoutEngine.h now;
// this file just calls it.

const ReadabilityCache& readability_cache(App& app) {
  static ReadabilityCache cache;
  ModelSession& s = app.session();
  const uint64_t gen = s.generation();
  const uint32_t gi = s.current_graph();
  const uint64_t ch = s.collapse().collapse_hash();
  if (cache.valid && cache.key_generation == gen && cache.key_graph == gi &&
      cache.key_collapse == ch)
    return cache;

  cache.key_generation = gen;
  cache.key_graph = gi;
  cache.key_collapse = ch;
  cache.valid = true;

  const auto& disp = s.collapse().display_nodes();
  const size_t n = disp.size();
  cache.is_const_source.assign(n, 0);
  cache.const_badge.assign(n, 0);

  const ir::Model* m = s.model();
  if (m == nullptr || gi >= m->graphs.size()) return cache;
  const ir::Graph& g = m->graphs[gi];

  // Per-IR-node const-source classification + set of initializer value names.
  std::vector<uint8_t> node_const(g.nodes.size(), 0);
  for (size_t i = 0; i < g.nodes.size(); ++i)
    node_const[i] = node_is_const_source(*m, g.nodes[i]) ? 1 : 0;
  // Initializer value NAMES: a consumer input with no producer whose value name
  // matches an initializer is a hidden constant input (counted in the badge).
  std::vector<StringId> init_names;
  init_names.reserve(g.initializers.size());
  for (const ir::TensorRef& t : g.initializers) init_names.push_back(t.name);
  auto is_init_name = [&](StringId id) {
    for (StringId in : init_names)
      if (in == id) return true;
    return false;
  };

  for (size_t i = 0; i < n; ++i) {
    const DisplayNode& dn = disp[i];
    if (dn.is_group) continue;  // only leaf nodes are const sources.
    if (dn.ir_node >= g.nodes.size()) continue;
    if (node_const[dn.ir_node]) cache.is_const_source[i] = 1;

    // Count this consumer's hidden constant/initializer inputs.
    const ir::Node& node = g.nodes[dn.ir_node];
    uint32_t badge = 0;
    for (uint32_t slot = 0; slot < node.inputs.count; ++slot) {
      uint32_t vidx = panel_detail::resolve_edge_value(g, node.inputs, slot);
      if (vidx == UINT32_MAX || vidx >= g.values.size()) continue;
      const ir::ValueInfo& vi = g.values[vidx];
      if (vi.producer >= 0) {
        if (static_cast<size_t>(vi.producer) < node_const.size() &&
            node_const[vi.producer])
          ++badge;
      } else if (is_init_name(vi.name)) {
        ++badge;  // initializer input (no producing node / no edge).
      }
    }
    if (badge > 0)
      cache.const_badge[i] = static_cast<uint16_t>(std::min<uint32_t>(badge, 0xFFFFu));
  }
  return cache;
}

struct LayerBandCache {
  uint64_t key_structure = UINT64_MAX;
  uint64_t key_collapse = UINT64_MAX;
  bool valid = false;
  std::vector<float> lo, hi;  // indexed by layer
};

const LayerBandCache& layer_band_cache(const LayoutResult& layout) {
  static LayerBandCache cache;
  if (cache.valid && cache.key_structure == layout.structure_hash &&
      cache.key_collapse == layout.collapse_hash)
    return cache;
  cache.key_structure = layout.structure_hash;
  cache.key_collapse = layout.collapse_hash;
  cache.valid = true;
  cache.lo.clear();
  cache.hi.clear();
  for (const NodeBox& b : layout.boxes) {
    if (b.layer < 0) continue;
    size_t L = static_cast<size_t>(b.layer);
    if (L >= cache.lo.size()) {
      cache.lo.resize(L + 1, FLT_MAX);
      cache.hi.resize(L + 1, -FLT_MAX);
    }
    cache.lo[L] = std::min(cache.lo[L], b.pos.y);
    cache.hi[L] = std::max(cache.hi[L], b.pos.y + b.size.y);
  }
  return cache;
}

struct CriticalPathCache {
  uint64_t key_generation = UINT64_MAX;
  uint32_t key_graph = UINT32_MAX;
  uint64_t key_collapse = UINT64_MAX;
  const void* key_report = nullptr;   // CostReport pointer identity
  bool valid = false;
  std::vector<uint8_t> on;            // indexed by display id
};

const CriticalPathCache& critical_path_cache(App& app, const CostReport* report,
                                             const GraphAdjacency* adj) {
  static CriticalPathCache cache;
  ModelSession& s = app.session();
  const uint64_t gen = s.generation();
  const uint32_t gi = s.current_graph();
  const uint64_t ch = s.collapse().collapse_hash();
  if (cache.valid && cache.key_generation == gen && cache.key_graph == gi &&
      cache.key_collapse == ch && cache.key_report == report)
    return cache;
  cache.key_generation = gen;
  cache.key_graph = gi;
  cache.key_collapse = ch;
  cache.key_report = report;
  cache.valid = true;

  const auto& disp = s.collapse().display_nodes();
  cache.on.assign(disp.size(), 0);
  if (report == nullptr || adj == nullptr || report->per_node.empty()) return cache;

  // Per-node FLOP weights (0 where unknown). longest_cost_path returns the IR-node
  // chain maximizing summed weight; map each to its display node.
  std::vector<uint64_t> weight(report->per_node.size());
  for (size_t i = 0; i < report->per_node.size(); ++i)
    weight[i] = report->per_node[i].flops_known ? report->per_node[i].flops : 0;
  std::vector<uint32_t> chain = adj->longest_cost_path(weight);

  // Build a reverse index (IR node -> display id) in ONE O(display) pass rather
  // than a per-chain-node linear scan (which would be O(chain × display) — a
  // multi-second freeze on a deep 100k-node graph). A leaf display node maps its
  // ir_node directly; a collapsed group maps every member to the group's display
  // id (so a chain node hidden in a group lights the group, matching the old
  // display_index_for_node fallback).
  const auto& groups = s.collapse().groups();
  std::vector<int32_t> rev(report->per_node.size(), -1);
  for (size_t i = 0; i < disp.size(); ++i) {
    const DisplayNode& dn = disp[i];
    if (!dn.is_group) {
      if (dn.ir_node < rev.size()) rev[dn.ir_node] = static_cast<int32_t>(i);
    } else if (dn.group_index < groups.size()) {
      for (uint32_t member : groups[dn.group_index].member_nodes)
        if (member < rev.size() && rev[member] < 0)
          rev[member] = static_cast<int32_t>(i);
    }
  }
  for (uint32_t ir_node : chain) {
    if (ir_node >= rev.size()) continue;
    int32_t d = rev[ir_node];
    if (d >= 0 && static_cast<size_t>(d) < cache.on.size())
      cache.on[static_cast<size_t>(d)] = 1;
  }
  return cache;
}

float text_px_for_badge(float zoom) {
  return std::clamp(11.0f * zoom, 11.0f * 0.5f, 11.0f * 3.0f);
}

ImU32 with_alpha_mul(ImU32 col, float mul) {
  ImVec4 c = ImGui::ColorConvertU32ToFloat4(col);
  c.w *= mul;
  return ImGui::ColorConvertFloat4ToU32(c);
}

constexpr float kZoomFull = 0.50f;   ///< full node: labels + edge labels
constexpr float kZoomMid = 0.30f;    ///< op_type text only
constexpr float kZoomFlat = 0.08f;   ///< flat rect, no text
// kMinZoom / kMaxZoom come from view/CanvasInput.h (via App.h) since #158; a
// local copy here would be ambiguous with netvis::kMinZoom.

float ease(float t) { return t * t * (3.0f - 2.0f * t); }

bool aabb_overlap(ImVec2 amin, ImVec2 amax, ImVec2 bmin, ImVec2 bmax) {
  return amin.x <= bmax.x && amax.x >= bmin.x && amin.y <= bmax.y &&
         amax.y >= bmin.y;
}

float dist_sq_point_bezier(ImVec2 p, ImVec2 p0, ImVec2 p1, ImVec2 p2, ImVec2 p3,
                           int steps) {
  ImVec2 c = ImBezierCubicClosestPoint(p0, p1, p2, p3, p, steps);
  float dx = c.x - p.x, dy = c.y - p.y;
  return dx * dx + dy * dy;
}

ImU32 lerp_col(ImU32 a, ImU32 b, float t) {
  ImVec4 ca = ImGui::ColorConvertU32ToFloat4(a);
  ImVec4 cb = ImGui::ColorConvertU32ToFloat4(b);
  ImVec4 r(ca.x + (cb.x - ca.x) * t, ca.y + (cb.y - ca.y) * t,
           ca.z + (cb.z - ca.z) * t, ca.w + (cb.w - ca.w) * t);
  return ImGui::ColorConvertFloat4ToU32(r);
}

constexpr std::string_view kEmptyLabel{""};

struct NodeLabel {
  std::string_view primary = kEmptyLabel;
  std::string_view secondary = kEmptyLabel;
  OpCategory cat = OpCategory::Other;
  char scratch[16] = {};  // "x" + a uint32 decimal (10 digits) + NUL needs 12

  NodeLabel() = default;
  NodeLabel(const NodeLabel&) = delete;
  NodeLabel& operator=(const NodeLabel&) = delete;
};

void fill_label(const App& app, uint32_t display_id, NodeLabel& out) {
  out.primary = kEmptyLabel;
  out.secondary = kEmptyLabel;
  out.cat = OpCategory::Other;
  ModelSession& s = const_cast<App&>(app).session();
  const auto& disp = s.collapse().display_nodes();
  // An out-of-range id keeps the EMPTY primary rather than the "node" fallback
  // below — matching label_for's early return, which skipped that fallback.
  if (display_id >= disp.size()) return;
  const DisplayNode& dn = disp[display_id];
  const ir::Model* m = s.model();
  if (dn.is_group) {
    const auto& groups = s.collapse().groups();
    if (dn.group_index < groups.size()) {
      const CollapseGroup& g = groups[dn.group_index];
      out.primary = g.label;
      int n = std::snprintf(out.scratch, sizeof(out.scratch), "x%u",
                            static_cast<unsigned>(g.instances));
      // snprintf returns the length it WANTED to write; a negative or truncated
      // result must never become a view running off the end of the buffer.
      if (n > 0 && static_cast<size_t>(n) < sizeof(out.scratch))
        out.secondary = std::string_view(out.scratch, static_cast<size_t>(n));
      // Category from the group's first representative node op, if resolvable.
      if (m != nullptr && !g.representative_nodes.empty()) {
        uint32_t gi = s.current_graph();
        if (gi < m->graphs.size()) {
          const auto& nodes = m->graphs[gi].nodes;
          uint32_t ni = g.representative_nodes.front();
          if (ni < nodes.size())
            out.cat = plugin::resolve_category(*m, m->graphs[gi], nodes[ni]);
        }
      }
    }
  } else if (dn.is_io()) {
    out.cat = OpCategory::IO;
    const uint32_t gi = s.current_graph();
    if (m != nullptr && gi < m->graphs.size() && dn.io_value < m->graphs[gi].values.size())
      out.primary = m->str(m->graphs[gi].values[dn.io_value].name);
    if (out.primary.empty()) out.primary = dn.io_output ? "output" : "input";
  } else if (m != nullptr) {
    uint32_t gi = s.current_graph();
    if (gi < m->graphs.size()) {
      const auto& nodes = m->graphs[gi].nodes;
      if (dn.ir_node < nodes.size()) {
        const ir::Node& n = nodes[dn.ir_node];
        out.primary = m->str(n.op_type);
        out.secondary = m->str(n.name);
        out.cat = plugin::resolve_category(*m, m->graphs[gi], n);
      }
    }
  }
  if (out.primary.empty()) out.primary = "node";
}

// A cubic curve, or a line when it is one. ImGui's own step count leaves visible corners on
// a high-density screen; this one follows the length, so far-out graphs stay cheap.
void add_edge_curve(ImDrawList* dl, ImVec2 a, ImVec2 b, ImVec2 c, ImVec2 d, ImU32 col, float th) {
  const float dx = d.x - a.x, dy = d.y - a.y;
  const float len = std::sqrt(dx * dx + dy * dy);
  const float off_b = std::fabs((b.x - a.x) * dy - (b.y - a.y) * dx);
  const float off_c = std::fabs((c.x - a.x) * dy - (c.y - a.y) * dx);
  if (off_b + off_c <= 0.25f * len) {  // both control points within a quarter pixel
    dl->AddLine(a, d, col, th);
    return;
  }
  const int steps = static_cast<int>(std::clamp(1.6f * std::sqrt(len), 4.0f, 48.0f));
  dl->AddBezierCubic(a, b, c, d, col, th, steps);
}

// A filled arrowhead with its tip at `tip`, pointing along `dir`.
void add_arrowhead(ImDrawList* dl, ImVec2 tip, ImVec2 dir, float len, ImU32 col) {
  const float d = std::sqrt(dir.x * dir.x + dir.y * dir.y);
  if (d < 1e-3f) return;
  const ImVec2 u(dir.x / d * len, dir.y / d * len);
  const float w = 0.45f;  // half width, as a part of the length
  dl->AddTriangleFilled(tip, ImVec2(tip.x - u.x - u.y * w, tip.y - u.y + u.x * w),
                        ImVec2(tip.x - u.x + u.y * w, tip.y - u.y - u.x * w), col);
}

struct CanvasIndexCache {
  SpatialIndex index;
  const LayoutResult* key_layout = nullptr;
  uint64_t key_structure = UINT64_MAX;
  uint64_t key_collapse = UINT64_MAX;
  size_t key_boxes = 0;
  size_t key_edges = 0;
  bool valid = false;
};

const SpatialIndex& canvas_index(const LayoutResult& layout) {
  static CanvasIndexCache c;
  if (c.valid && c.key_layout == &layout &&
      c.key_structure == layout.structure_hash &&
      c.key_collapse == layout.collapse_hash &&
      c.key_boxes == layout.boxes.size() &&
      c.key_edges == layout.edges.size() &&
      static_cast<size_t>(c.index.indexed_boxes()) == layout.boxes.size() &&
      static_cast<size_t>(c.index.indexed_edges()) == layout.edges.size())
    return c.index;
  c.key_layout = &layout;
  c.key_structure = layout.structure_hash;
  c.key_collapse = layout.collapse_hash;
  c.key_boxes = layout.boxes.size();
  c.key_edges = layout.edges.size();
  c.valid = true;
  c.index.build(layout);
  return c.index;
}

void fill_all_indices(std::vector<uint32_t>& out, size_t n) {
  if (out.size() == n &&
      (n == 0 || out.back() == static_cast<uint32_t>(n - 1)))
    return;
  out.resize(n);
  for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint32_t>(i);
}

struct SearchPulseCache {
  const void* key_entries = nullptr;
  size_t key_entry_count = 0;
  std::string key_query;
  int key_active = -1;
  const LayoutResult* key_layout = nullptr;
  uint64_t key_structure = UINT64_MAX;
  uint64_t key_collapse = UINT64_MAX;
  uint64_t key_live_collapse = UINT64_MAX;
  size_t key_boxes = 0;
  bool valid = false;
  int64_t box = -1;
};

int64_t search_pulse_box(ModelSession& session, const LayoutResult& layout,
                         const std::string& query, int active_result) {
  static SearchPulseCache c;
  const SearchIndex& si = session.search();
  const void* entries = static_cast<const void*>(si.entries().data());
  const uint64_t live_collapse = session.collapse().collapse_hash();
  if (c.valid && c.key_entries == entries &&
      c.key_entry_count == si.entries().size() && c.key_query == query &&
      c.key_active == active_result && c.key_layout == &layout &&
      c.key_structure == layout.structure_hash &&
      c.key_collapse == layout.collapse_hash &&
      c.key_live_collapse == live_collapse &&
      c.key_boxes == layout.boxes.size())
    return c.box;
  c.key_entries = entries;
  c.key_entry_count = si.entries().size();
  c.key_query = query;
  c.key_active = active_result;
  c.key_layout = &layout;
  c.key_structure = layout.structure_hash;
  c.key_collapse = layout.collapse_hash;
  c.key_live_collapse = live_collapse;
  c.key_boxes = layout.boxes.size();
  c.valid = true;
  c.box = -1;

  std::vector<SearchHit> hits = si.query(query, 64);
  if (hits.empty()) return c.box;
  int idx = std::clamp(active_result, 0, static_cast<int>(hits.size()) - 1);
  const uint32_t entry = hits[static_cast<size_t>(idx)].entry;
  if (entry >= si.entries().size()) return c.box;
  const SearchEntry& se = si.entries()[entry];
  int32_t io = -1;
  if (se.kind == SearchKind::Value && se.graph == session.current_graph())
    io = panel_detail::display_index_for_io(session.collapse(), se.ref);
  if (se.kind != SearchKind::Node && io < 0) return c.box;

  // Map the hit to its display box: an operator, or a model input or output.
  const auto& disp = session.collapse().display_nodes();
  for (size_t i = 0; i < layout.boxes.size(); ++i) {
    const uint32_t did = layout.boxes[i].display_id;
    if (did >= disp.size()) continue;
    const DisplayNode& dn = disp[did];
    if (io >= 0 ? did == static_cast<uint32_t>(io) : dn.is_leaf() && dn.ir_node == se.ref) {
      c.box = static_cast<int64_t>(i);
      break;
    }
  }
  return c.box;
}

// The text of the nodes on screen, built on first sight. Only nodes drawn at full
// detail land here, so the map stays small on a 100k-node graph; it is dropped when
// anything the text depends on changes, or when a long pan has filled it.
const NodeContent& node_content(const ModelSession& s, const LayoutResult& layout,
                                uint32_t display_id) {
  struct Cache {
    const ir::Model* model = nullptr;
    uint64_t generation = 0, structure = 0, collapse = 0;
    uint32_t graph = 0, style = 0;
    std::unique_ptr<NodeContentBuilder> builder;
    std::unordered_map<uint32_t, NodeContent> nodes;
  };
  static Cache c;  // main thread only
  constexpr size_t kMaxNodes = 4096;
  const uint64_t collapse = s.collapse().collapse_hash();
  if (c.builder == nullptr || c.model != s.model() || c.generation != s.generation() ||
      c.graph != s.current_graph() || c.structure != layout.structure_hash ||
      c.collapse != collapse || c.style != layout.style) {
    c.model = s.model();
    c.generation = s.generation();
    c.graph = s.current_graph();
    c.structure = layout.structure_hash;
    c.collapse = collapse;
    c.style = layout.style;
    c.builder = std::make_unique<NodeContentBuilder>(
        *s.model(), s.current_graph(), s.collapse(),
        NodeContentOptions::from_bits(layout.style));
    c.nodes.clear();
  }
  const auto it = c.nodes.find(display_id);
  if (it != c.nodes.end()) return it->second;
  if (c.nodes.size() >= kMaxNodes) c.nodes.clear();
  const auto& disp = s.collapse().display_nodes();
  return c.nodes
      .emplace(display_id, c.builder->build(display_id < disp.size() ? disp[display_id]
                                                                     : DisplayNode{}))
      .first->second;
}

// The row above the canvas while a subgraph is open: a Back button and the path from
// the main graph. Without it the only way out of a subgraph is a key.
void draw_graph_path(App& app) {
  ModelSession& s = app.session();
  const ir::Model* m = s.model();
  if (m == nullptr || s.graph_stack().empty()) return;
  const ImGuiStyle& style = ImGui::GetStyle();
  ImGui::SetCursorPos(ImGui::GetCursorPos() + style.FramePadding);
  const bool back = ImGui::SmallButton("< Back");
  if (ImGui::IsItemHovered()) ImGui::SetTooltip("Back to the parent graph (Backspace)");
  std::string path;
  auto append = [&](uint32_t gi) {
    if (gi >= m->graphs.size()) return;
    if (!path.empty()) path += "  /  ";
    const std::string_view name = m->str(m->graphs[gi].name);
    if (!name.empty()) path += name;
    else path += gi == 0 ? std::string("main") : "graph " + std::to_string(gi);
  };
  for (uint32_t gi : s.graph_stack()) append(gi);
  append(s.current_graph());
  ImGui::SameLine();
  ImGui::TextUnformatted(path.c_str());
  ImGui::Dummy(ImVec2(0.0f, style.FramePadding.y - style.ItemSpacing.y));
  if (back) app.leave_subgraph();
}

}  // namespace

// Draw the graph canvas. Called once per frame from App::frame() when a compute
// graph is loaded. All drawing is ImDrawList; input/animation are handled here.
void draw_graph_canvas(App& app) {
  ViewState& vs = app.view();
  ModelSession& session = app.session();

  // #170 --canvas-only: the capture frame fills the viewport with this window, so
  // it must have no title bar, no resize/move grip, no docking tab, and must not
  // persist or restyle itself. In every other mode the flags are None, i.e. the
  // old unconditional `Begin("Graph")`.
  ImGuiWindowFlags graph_flags = ImGuiWindowFlags_None;
  if (app.canvas_only()) {
    graph_flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                  ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings |
                  ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoBringToFrontOnFocus |
                  ImGuiWindowFlags_NoNav;
  }
  // The graph runs to the edges of its panel, on its own background.
  const CanvasTheme& theme = canvas_theme(vs.dark_theme);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
  ImGui::PushStyleColor(ImGuiCol_WindowBg, theme.canvas);
  panel_detail::begin_main_view("Graph", graph_flags);
  ImGui::PopStyleColor();
  ImGui::PopStyleVar();
  if (!app.canvas_only()) draw_graph_path(app);
  // Single child region: everything below is manual ImDrawList output.
  // NoNav: the canvas has its own keyboard handling (arrows pan, F fits, Home
  // resets), so ImGui's keyboard navigation must not focus its one invisible
  // button and move the nav cursor around while the user pans (#104).
  ImGui::BeginChild("canvas", ImVec2(0, 0), ImGuiChildFlags_None,
                    ImGuiWindowFlags_NoScrollbar |
                        ImGuiWindowFlags_NoScrollWithMouse |
                        ImGuiWindowFlags_NoNav);

  ImDrawList* dl = ImGui::GetWindowDrawList();
  const ImVec2 origin = ImGui::GetCursorScreenPos();  // canvas top-left (screen)
  const ImVec2 avail = ImGui::GetContentRegionAvail();
  const ImVec2 canvas_size(std::max(avail.x, 1.0f), std::max(avail.y, 1.0f));

  // An invisible full-region button captures hover/clicks for the canvas without
  // per-node widgets, and lets us know when interaction targets empty space.
  ImGui::InvisibleButton("canvas_btn", canvas_size,
                         ImGuiButtonFlags_MouseButtonLeft |
                             ImGuiButtonFlags_MouseButtonRight |
                             ImGuiButtonFlags_MouseButtonMiddle);
  const bool canvas_hovered = ImGui::IsItemHovered();
  const bool canvas_active = ImGui::IsItemActive();        // #158: the press began on the canvas
  const bool canvas_released = ImGui::IsItemDeactivated();  // #158: ...and ended this frame
  ImGuiIO& io = ImGui::GetIO();

  Camera& cam = vs.cam;
  vs.canvas_size = canvas_size;

  // --- Input (#158: Netron-style navigation) ---------------------------------
  // Every decision below (pan or zoom, the anchor, the clamp, hostile deltas) is
  // made by the pure functions in view/CanvasInput.h, which netvis_tests covers.
  // This block only reads the signals, calls them and applies the result.
  //
  // Precedence within a frame, top wins, each rule reading the camera the previous
  // one left: pinch, wheel, keyboard/menu requests, drag-pan. Every one of them
  // cancels a running fly-to (vs.animating = false) BEFORE the animation step
  // below can write the camera, exactly as the old zoom/pan input did.
  auto pose = [&] { return CamPose{cam.pan.x, cam.pan.y, cam.zoom}; };
  auto set_pose = [&](const CamPose& p) {
    cam.pan = ImVec2(p.pan_x, p.pan_y);
    cam.zoom = p.zoom;
  };
  // Canvas-relative anchor for pointer zooms.
  const float ax = io.MousePos.x - origin.x, ay = io.MousePos.y - origin.y;

  // A press that starts on an overlay drawn over the canvas belongs to that
  // overlay: it must not pan, select or expand on the canvas underneath it. The
  // overlays are the minimap and the pinned-node chips. They are draw-list only, so
  // the canvas item is what ImGui activates under them.
  ImVec2 mm_min, mm_max;
  const bool have_mm = minimap_rect(app, mm_min, mm_max);
  const ImVec2 lp = io.MouseClickedPos[ImGuiMouseButton_Left];
  const bool left_press_in_mm = have_mm && lp.x >= mm_min.x && lp.x <= mm_max.x &&
                                lp.y >= mm_min.y && lp.y <= mm_max.y;
  // The pinned strip acts on the PRESS (flies to the node, or unpins it), while the
  // canvas selects on RELEASE. Without this the release would overwrite the
  // selection the chip just made, and a drag that began on a chip would pan and
  // cancel its fly-to. The hit-test runs ON the press frame and is latched until
  // the next press: by the release the chip may be gone (its "x" removed the pin)
  // or have moved, so re-testing then would answer a different question.
  static bool s_press_on_pinned_chip = false;  // main thread only; one canvas
  if (ImGui::IsMouseClicked(ImGuiMouseButton_Left))
    s_press_on_pinned_chip = pinned_strip_hit(app, origin, canvas_size, lp);
  const bool left_press_in_overlay = left_press_in_mm || s_press_on_pinned_chip;

  // Pinch (macOS trackpad; 0 elsewhere). Independent of the wheel mode, like
  // Netron's gesture handler.
  if (canvas_hovered && app.frame_pinch_log() != 0.0f) {
    set_pose(zoom_about(pose(), ax, ay, pinch_factor(app.frame_pinch_log())));
    vs.animating = false;
  }

  // Wheel: pan or zoom per ViewState::wheel_mode.
  if (canvas_hovered && (io.MouseWheel != 0.0f || io.MouseWheelH != 0.0f)) {
    WheelInput in;
    in.wheel_x = io.MouseWheelH;
    in.wheel_y = io.MouseWheel;
    in.shift = io.KeyShift;
#ifdef __APPLE__
    constexpr bool kIsMac = true;
#else
    constexpr bool kIsMac = false;
#endif
    // On macOS ImGui has swapped the keys (KeyCtrl is Command, KeySuper is
    // Control), so this accepts both there and only Ctrl elsewhere.
    in.zoom_mod = wheel_zoom_modifier(io.KeyCtrl, io.KeySuper, kIsMac);
    in.precise = platform_last_scroll_precise();
    const WheelResult r = map_wheel(in, vs.wheel_mode);
    if (r.action == WheelAction::Zoom) {
      set_pose(zoom_about(pose(), ax, ay, r.zoom_factor));
      vs.animating = false;
    } else if (r.action == WheelAction::Pan) {
      cam.pan.x += r.pan_dx;
      cam.pan.y += r.pan_dy;
      vs.animating = false;
    }
  }

  // Keyboard / menu requests: centre-anchored, because only the canvas knows its
  // centre. Set by App::handle_shortcuts, the View menu and the command palette.
  if (vs.request_actual_size || vs.request_zoom_steps != 0) {
    const float cx = canvas_size.x * 0.5f, cy = canvas_size.y * 0.5f;
    CamPose p = pose();
    if (vs.request_actual_size) p = zoom_to(p, cx, cy, 1.0f);
    if (vs.request_zoom_steps != 0)
      p = zoom_about(p, cx, cy, key_zoom_factor(vs.request_zoom_steps));
    set_pose(p);
    vs.animating = false;
    vs.request_actual_size = false;
    vs.request_zoom_steps = 0;
  }
  if (vs.request_pan_x != 0.0f || vs.request_pan_y != 0.0f) {
    cam.pan.x += vs.request_pan_x;
    cam.pan.y += vs.request_pan_y;
    vs.animating = false;
    vs.request_pan_x = vs.request_pan_y = 0.0f;
  }

  // Drag-pan: left (not from an overlay), middle, or Space+left. Uses the
  // canvas item's ACTIVE state (held since a press that began on it), not hover,
  // so the pan keeps going when the cursor leaves the canvas — Netron's pointer
  // capture. Middle beats left when both are held.
  static DragPanState s_drag;  // main thread only; there is one canvas
  const ImGuiMouseButton btn =
      ImGui::IsMouseDown(ImGuiMouseButton_Middle) ? ImGuiMouseButton_Middle
                                                  : ImGuiMouseButton_Left;
  const bool drag_down = canvas_active && ImGui::IsMouseDown(btn) &&
                         !(btn == ImGuiMouseButton_Left && left_press_in_overlay);
  const ImVec2 drag_total = ImGui::GetMouseDragDelta(btn, 0.0f);
  const PanDelta dp = drag_pan_step(s_drag, drag_down, ImGui::IsMouseDragPastThreshold(btn),
                                    drag_total.x, drag_total.y, io.MouseDelta.x,
                                    io.MouseDelta.y);
  if (dp.dx != 0.0f || dp.dy != 0.0f) {
    cam.pan.x += dp.dx;
    cam.pan.y += dp.dy;
    vs.animating = false;
  }
  if (s_drag.active) ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
  const bool space = ImGui::IsKeyDown(ImGuiKey_Space);  // used by the click test below

  // --- Camera animation step (fly-to) ---------------------------------------
  if (vs.animating) {
    // Advance ~over ~0.35s; ease and snap when close to avoid a lingering crawl.
    vs.anim_t += io.DeltaTime / 0.35f;
    if (vs.anim_t >= 1.0f) {
      vs.anim_t = 1.0f;
      vs.animating = false;
    }
    float e = ease(std::clamp(vs.anim_t, 0.0f, 1.0f));
    cam.zoom = vs.anim_from_zoom + (vs.anim_to_zoom - vs.anim_from_zoom) * e;
    cam.pan.x = vs.anim_from_pan.x + (vs.anim_to_pan.x - vs.anim_from_pan.x) * e;
    cam.pan.y = vs.anim_from_pan.y + (vs.anim_to_pan.y - vs.anim_from_pan.y) * e;
  }

  const LayoutResult* layout = session.layout();

  // --- Opening view (first layout of a graph, Home key) ----------------------
  // Only a layout of the CURRENT display list counts: after a dive the session keeps
  // publishing the parent's layout until the subgraph's own is ready.
  const bool layout_live = layout != nullptr && !layout->boxes.empty() &&
                           layout->structure_hash == session.collapse().structure_hash() &&
                           layout->collapse_hash == session.collapse().collapse_hash();
  if (layout_live) {
    const uint64_t gen = session.generation();
    const uint32_t gi = session.current_graph();
    if (vs.opened_generation != gen || vs.opened_graph != gi) {
      if (vs.opened_generation == gen)
        vs.graph_cams[vs.opened_graph] = cam;
      else
        vs.graph_cams.clear();
      vs.opened_generation = gen;
      vs.opened_graph = gi;
      vs.home_valid = false;
      const auto saved = vs.graph_cams.find(gi);
      const auto picked = std::find_if(
          layout->boxes.begin(), layout->boxes.end(), [&](const NodeBox& b) {
            return vs.selected_display >= 0 &&
                   b.display_id == static_cast<uint32_t>(vs.selected_display);
          });
      if (picked != layout->boxes.end()) {
        // A search hit in another graph: entering a graph clears the selection, so
        // one that exists by now was made for this graph. Show it.
        cam.zoom = 1.0f;
        cam.pan = ImVec2(
            canvas_size.x * 0.5f - (picked->pos.x + picked->size.x * 0.5f),
            canvas_size.y * 0.5f - (picked->pos.y + picked->size.y * 0.5f));
        vs.animating = false;
      } else if (saved != vs.graph_cams.end()) {
        cam = saved->second;
        vs.animating = false;
      } else if (!vs.camera_restored) {
        vs.request_home = true;
      }
      vs.camera_restored = false;
    } else if (vs.home_valid && !vs.animating && cam.pan.x == vs.home_cam.pan.x &&
               cam.pan.y == vs.home_cam.pan.y && cam.zoom == vs.home_cam.zoom &&
               (canvas_size.x != vs.home_canvas.x || canvas_size.y != vs.home_canvas.y)) {
      vs.request_home = true;  // untouched since it was placed: follow the resize
    }
    // A re-layout of the same graph moved everything: put the held node back.
    if (vs.held_display >= 0 && vs.held_from != layout) {
      for (const NodeBox& b : layout->boxes) {
        if (static_cast<int32_t>(b.display_id) != vs.held_display) continue;
        if (vs.home_valid && cam.pan.x == vs.home_cam.pan.x &&
            cam.pan.y == vs.home_cam.pan.y && cam.zoom == vs.home_cam.zoom) {
          vs.request_home = true;  // still at the opening view: stay there
        } else {
          cam.pan.x = vs.held_screen.x - (b.pos.x + b.size.x * 0.5f) * cam.zoom;
          cam.pan.y = vs.held_screen.y - b.pos.y * cam.zoom;
        }
        break;
      }
      vs.held_display = -1;
    }
    const ir::Model* m = session.model();
    if (vs.request_home && m != nullptr && gi < m->graphs.size()) {
      const Vec2 a = opening_anchor(m->graphs[gi], session.collapse(), *layout);
      set_pose(opening_pose(a.x, a.y, layout->bounds_min.x, layout->bounds_min.y,
                            layout->bounds_max.x, layout->bounds_max.y, canvas_size.x,
                            canvas_size.y));
      vs.animating = false;
      vs.home_valid = true;
      vs.home_cam = cam;
      vs.home_canvas = canvas_size;
      vs.request_home = false;
    }
  }

  // --- Fit request (F key) ---------------------------------------------------
  if (vs.request_fit) {
    if (layout != nullptr) {
      fit_camera(vs, ImVec2(layout->bounds_min.x, layout->bounds_min.y),
                 ImVec2(layout->bounds_max.x, layout->bounds_max.y),
                 canvas_size);
    }
    vs.request_fit = false;
  }

  // Clip drawing to the canvas rect.
  const ImVec2 canvas_max(origin.x + canvas_size.x, origin.y + canvas_size.y);
  dl->PushClipRect(origin, canvas_max, true);

  if (layout == nullptr || layout->boxes.empty()) {
    // Nothing to draw: say WHY, centered in the canvas. A layout that exists and has no
    // boxes is a finished layout of a graph with nothing in it, which must not read as
    // "still working" (#170: a capture of such a model would otherwise state that).
    const ir::Model* mdl = session.model();
    const char* msg = "Open a model (File > Open, or drop a file)";
    if (mdl != nullptr) {
      if (layout == nullptr) {
        msg = "Laying out graph...";
      } else {
        const uint32_t gi = session.current_graph();
        const bool no_nodes = gi < mdl->graphs.size() && mdl->graphs[gi].nodes.empty();
        msg = no_nodes ? "This graph has no nodes" : "Nothing to draw";
      }
    }
    ImVec2 ts = ImGui::CalcTextSize(msg);
    dl->AddText(ImVec2(origin.x + (canvas_size.x - ts.x) * 0.5f,
                       origin.y + (canvas_size.y - ts.y) * 0.5f),
                ImGui::GetColorU32(ImGuiCol_TextDisabled), msg);
    dl->PopClipRect();
    draw_minimap(app);
    ImGui::EndChild();
    ImGui::End();
    return;
  }

  // --- Compute the visible world rect (for culling) --------------------------
  // PERF: transform the canvas corners back to world space once. This AABB is
  // both the precise per-item cull test AND the rect handed to the #99 spatial
  // index, which is what makes the loops below O(visible) rather than O(total) —
  // testing every item against this rect was still a full sweep of the arrays.
  ImVec2 vw_min = screen_to_world(cam, origin, origin);
  ImVec2 vw_max = screen_to_world(cam, origin, canvas_max);
  if (vw_min.x > vw_max.x) std::swap(vw_min.x, vw_max.x);
  if (vw_min.y > vw_max.y) std::swap(vw_min.y, vw_max.y);

  const float zoom = cam.zoom;
  const bool dark = vs.dark_theme;
  const double now = ImGui::GetTime();
  // Pulse factor for search-hit highlight (0..1), driven by wall time.
  const float pulse =
      0.5f + 0.5f * static_cast<float>(std::sin(now * 4.0));

  const ImU32 col_edge = theme.edge;
  const ImU32 col_edge_hi = theme.accent;
  const ImU32 col_accent = theme.accent;
  // #150: there is deliberately NO theme-wide `col_text` any more. The node's
  // op_type is drawn on the category-coloured header strip, so a single
  // near-white/near-black pair was wrong for one end of the palette in each theme
  // (white on Okabe-Ito Yellow is 1.4:1). That label colour is now derived
  // per-node from the fill it lands on — see readable_label_color() below.
  // The rows are drawn on the node BODY, a fixed colour of the theme, so their colours
  // are fixed too; tests/test_text_contrast.cpp checks each against that body.
  const ImU32 col_text_muted = theme.text_muted;
  const ImU32 col_row_name = theme.text;  // never on the header: see above
  const ImU32 col_border = theme.border;

  // #150: what a nav-dimmed node actually shows through to. Dimming multiplies
  // the header AND body alpha by kDimAlpha, so the effective fill under a label
  // is the canvas background, not the palette colour — a label colour picked
  // from the unblended header can be the WRONG one once that blend happens.
  const ImU32 col_canvas_bg = theme.canvas;

  const Fonts& fonts = app.fonts();

  // --- #14 critical path: display nodes on the heaviest FLOP chain -----------
  // Computed (cached) from the cost report + graph adjacency when the toggle is on.
  const CriticalPathCache* crit = nullptr;
  if (vs.show_critical_path) {
    const GraphAdjacency* adj = vs.nav ? vs.nav->adj.get() : nullptr;
    crit = &critical_path_cache(app, vs.cost.get(), adj);
  }
  auto on_critical = [&](uint32_t did) -> bool {
    return crit != nullptr && did < crit->on.size() && crit->on[did] != 0;
  };

  // --- #20 Depth ruler: faint per-layer bands --------------------------------
  // Reads NodeBox::layer (already produced by the Sugiyama layout). We derive each
  // layer's world-space vertical extent [top,bottom] in one O(boxes) pass, then
  // draw alternating faint bands so graph DEPTH is legible at a glance. Toggle via
  // view().show_layer_bands (View menu). Skipped at very low zoom (bands would be
  // sub-pixel) and drawn UNDER edges/nodes.
  if (vs.show_layer_bands && zoom >= kZoomFlat) {
    // Per-layer extents are cached (rebuilt only on a new layout), so per frame we
    // just transform + draw O(layers) bands — no O(boxes) rescan.
    const LayerBandCache& lb = layer_band_cache(*layout);
    const ImU32 band = dark ? IM_COL32(255, 255, 255, 8)
                            : IM_COL32(20, 30, 50, 10);
    for (size_t L = 0; L < lb.lo.size(); ++L) {
      if (L % 2 == 1) continue;             // every other layer gets a tint.
      if (lb.lo[L] == FLT_MAX) continue;    // empty layer.
      // World y-range -> screen; the band spans the full canvas width.
      ImVec2 top = world_to_screen(cam, origin, ImVec2(vw_min.x, lb.lo[L]));
      ImVec2 bot = world_to_screen(cam, origin, ImVec2(vw_max.x, lb.hi[L]));
      // Cull bands fully outside the canvas vertically.
      if (bot.y < origin.y || top.y > canvas_max.y) continue;
      dl->AddRectFilled(ImVec2(origin.x, top.y), ImVec2(canvas_max.x, bot.y), band);
    }
  }

  // --- Navigation masks + readability cache (display-id indexed) -------------
  // ensure_nav() (called from App::frame before us) keeps these in sync; guard
  // for a null nav or a stale-size mask across a display-list rebuild this frame.
  const GraphNavState* nav = vs.nav.get();
  const size_t disp_count = session.collapse().display_nodes().size();
  auto nav_hidden = [&](uint32_t did) -> bool {
    return nav != nullptr && did < nav->hidden.size() &&
           nav->hidden.size() == disp_count && nav->hidden[did] != 0;
  };
  auto nav_dim = [&](uint32_t did) -> bool {
    return nav != nullptr && did < nav->dim.size() &&
           nav->dim.size() == disp_count && nav->dim[did] != 0;
  };
  const bool hide_const = vs.hide_const_edges;
  const ReadabilityCache& rc = readability_cache(app);
  auto is_const_source = [&](uint32_t did) -> bool {
    return hide_const && did < rc.is_const_source.size() &&
           rc.is_const_source.size() == disp_count &&
           rc.is_const_source[did] != 0;
  };
  // A display box is culled entirely when nav hides it OR it is a hidden const
  // source. A box is de-emphasized when nav dims it.
  auto box_culled = [&](uint32_t did) -> bool {
    return nav_hidden(did) || is_const_source(did);
  };
  const float kDimAlpha = 0.18f;

  // --- #99 Viewport query: the candidate boxes/edges for THIS frame -----------
  // Everything below (hover hit-test, edge draw, node draw) used to walk the FULL
  // boxes/edges arrays and AABB-test each — O(total), so zooming into a corner of
  // a 100k-node graph cost exactly as much as showing all of it. The grid narrows
  // that to the items overlapping the view rect; the precise AABB tests are kept
  // verbatim below, because a grid returns CANDIDATES (an item overlapping the
  // queried CELLS), never exact hits.
  //
  // The two candidate vectors are function-local statics so their heap buffers
  // survive between frames — SpatialIndex::query_* clears and refills whatever it
  // is handed, and a fresh vector per frame would reintroduce precisely the
  // allocation this change removes. Main-thread only, like the whole canvas.
  static std::vector<uint32_t> vis_boxes;
  static std::vector<uint32_t> vis_edges;
  {
    // A viewport that already covers most of the layout has almost nothing to
    // cull, and there the grid is pure overhead — it walks every bucket, visits
    // each item once per cell it spans, and hands back nearly the whole array
    // regardless. Measured on a 100k-box synthetic layout, the crossover is
    // ~25% of the bounds AREA: below it the grid runs 1.1x-670x faster than the
    // old full scan, above it up to 3x SLOWER. So past the threshold we
    // enumerate everything, which is what the pre-#99 loops did anyway. Both
    // paths feed the same ascending candidate list into the same precise tests,
    // so which one runs is invisible in the picture.
    constexpr double kIndexAreaFraction = 0.25;
    const double lw = static_cast<double>(layout->bounds_max.x) -
                      static_cast<double>(layout->bounds_min.x);
    const double lh = static_cast<double>(layout->bounds_max.y) -
                      static_cast<double>(layout->bounds_min.y);
    const double ow = std::min(static_cast<double>(vw_max.x),
                               static_cast<double>(layout->bounds_max.x)) -
                      std::max(static_cast<double>(vw_min.x),
                               static_cast<double>(layout->bounds_min.x));
    const double oh = std::min(static_cast<double>(vw_max.y),
                               static_cast<double>(layout->bounds_max.y)) -
                      std::max(static_cast<double>(vw_min.y),
                               static_cast<double>(layout->bounds_min.y));
    // Zero-extent bounds count as fully covered (and would divide by zero).
    const bool covers_most =
        !(lw > 0.0) || !(lh > 0.0) ||
        std::max(ow, 0.0) * std::max(oh, 0.0) >= kIndexAreaFraction * lw * lh;

    // Building the grid is deferred to the first frame that actually queries it,
    // so opening a model fit-to-screen never pays for an index it never reads.
    bool queried = false;
    if (!covers_most) {
      const SpatialIndex& sindex = canvas_index(*layout);
      if (sindex.valid()) {
        const WorldRect view_rect{vw_min.x, vw_min.y, vw_max.x, vw_max.y};
        sindex.query_boxes(view_rect, vis_boxes);
        sindex.query_edges(view_rect, vis_edges);
        queried = true;
      }
    }
    if (!queried) {
      fill_all_indices(vis_boxes, layout->boxes.size());
      fill_all_indices(vis_edges, layout->edges.size());
    }
  }

  // --- Hover hit-test (against culled boxes) ---------------------------------
  const ImVec2 mouse = io.MousePos;
  int32_t hover_box = -1;
  if (canvas_hovered) {
    // Iterate reverse so topmost (later) boxes win ties. The index returns
    // candidates in ASCENDING order, so this walks the candidate list BACKWARDS
    // to reproduce the old `for (i = boxes.size(); i-- > 0;)` tie-break exactly.
    // Walking it forwards would silently hand the hover to the BOTTOM box of any
    // overlapping stack — a visible behaviour change, not a perf detail.
    for (size_t k = vis_boxes.size(); k-- > 0;) {
      const uint32_t bi = vis_boxes[k];
      if (bi >= layout->boxes.size()) continue;  // never index a stale grid
      const NodeBox& b = layout->boxes[bi];
      if (box_culled(b.display_id)) continue;  // can't hover a culled box.
      ImVec2 bmin(b.pos.x, b.pos.y);
      ImVec2 bmax(b.pos.x + b.size.x, b.pos.y + b.size.y);
      if (!aabb_overlap(bmin, bmax, vw_min, vw_max)) continue;
      ImVec2 smin = world_to_screen(cam, origin, bmin);
      ImVec2 smax = world_to_screen(cam, origin, bmax);
      if (mouse.x >= smin.x && mouse.x <= smax.x && mouse.y >= smin.y &&
          mouse.y <= smax.y) {
        hover_box = static_cast<int32_t>(b.display_id);
        break;
      }
    }
  }
  vs.hovered_display = hover_box;

  // --- Draw edges first (under nodes) ----------------------------------------
  // PERF: skip any edge whose endpoints' bounding box is fully outside view.
  const float edge_thick = std::clamp(1.25f * zoom, 0.75f, 2.5f);
  // #18 edge hover: only hit-test edges when the tooltip is enabled, the canvas is
  // hovered, and NO node is under the cursor (nodes win). Track the nearest edge.
  const bool want_edge_hover =
      vs.edge_tooltips && canvas_hovered && hover_box < 0 && zoom >= kZoomFlat;
  int32_t hover_edge = -1;
  float hover_edge_d2 = FLT_MAX;
  // Shape labels are drawn after every edge, so that no line runs through one.
  struct PendingLabel {
    ImVec2 center;
    uint32_t value;
    ImU32 col;
  };
  static std::vector<PendingLabel> edge_labels;  // main thread only; keeps its buffer
  edge_labels.clear();
  const bool want_labels = zoom > kZoomFull && fonts.body != nullptr;
  const float kEdgePickPx = 6.0f;  // pointer must be within this many px of a curve
  // #99: ascending candidate indices, so edges still emit in layout order — the
  // grid de-duplicates an edge spanning several cells precisely so this holds.
  for (const uint32_t edge_idx : vis_edges) {
    if (edge_idx >= layout->edges.size()) continue;  // never index a stale grid
    const EdgeCurve& e = layout->edges[edge_idx];
    // Feature 2: skip edges whose source is a hidden constant/initializer box.
    // Also cull edges touching a nav-hidden endpoint.
    if (is_const_source(e.from_display_id)) continue;
    if (nav_hidden(e.from_display_id) || nav_hidden(e.to_display_id)) continue;
    const bool edge_dim =
        nav_dim(e.from_display_id) || nav_dim(e.to_display_id);
    ImVec2 emin(std::min(std::min(e.p0.x, e.p1.x), std::min(e.p2.x, e.p3.x)),
                std::min(std::min(e.p0.y, e.p1.y), std::min(e.p2.y, e.p3.y)));
    ImVec2 emax(std::max(std::max(e.p0.x, e.p1.x), std::max(e.p2.x, e.p3.x)),
                std::max(std::max(e.p0.y, e.p1.y), std::max(e.p2.y, e.p3.y)));
    if (!aabb_overlap(emin, emax, vw_min, vw_max)) continue;
    ImVec2 p0 = world_to_screen(cam, origin, ImVec2(e.p0.x, e.p0.y));
    ImVec2 p1 = world_to_screen(cam, origin, ImVec2(e.p1.x, e.p1.y));
    ImVec2 p2 = world_to_screen(cam, origin, ImVec2(e.p2.x, e.p2.y));
    ImVec2 p3 = world_to_screen(cam, origin, ImVec2(e.p3.x, e.p3.y));
    const bool touches_hover =
        hover_box >= 0 && (static_cast<int32_t>(e.from_display_id) == hover_box ||
                           static_cast<int32_t>(e.to_display_id) == hover_box);
    ImU32 ec = touches_hover ? col_edge_hi : col_edge;
    float th = touches_hover ? edge_thick + 0.75f : edge_thick;
    if (edge_dim && !touches_hover) ec = with_alpha_mul(ec, kDimAlpha);
    // #22: route the edge per the chosen style. Bezier uses the layout control
    // points; Orthogonal is a 3-segment Manhattan path (down / across / down);
    // Straight is a direct line. All share the same p0->p3 endpoints.
    switch (vs.edge_routing) {
      case 1: {  // orthogonal (Manhattan)
        float midy = (p0.y + p3.y) * 0.5f;
        dl->AddLine(p0, ImVec2(p0.x, midy), ec, th);
        dl->AddLine(ImVec2(p0.x, midy), ImVec2(p3.x, midy), ec, th);
        dl->AddLine(ImVec2(p3.x, midy), p3, ec, th);
        break;
      }
      case 2:  // straight
        dl->AddLine(p0, p3, ec, th);
        break;
      default:  // bezier
        add_edge_curve(dl, p0, p1, p2, p3, ec, th);
        break;
    }

    // The arrow points where the data goes, which is up for an edge that closes a cycle.
    // Only a bezier can arrive at an angle; the last leg of the Manhattan path is vertical.
    if (zoom >= kZoomMid && (e.piece & (e.reversed ? kEdgeFirst : kEdgeLast)) != 0) {
      const ImVec2 tip = e.reversed ? p0 : p3;
      ImVec2 dir(0.0f, e.reversed ? -1.0f : 1.0f);
      if (vs.edge_routing == 2) dir = e.reversed ? p0 - p3 : p3 - p0;
      else if (vs.edge_routing != 1) dir = e.reversed ? p0 - p1 : p3 - p2;
      add_arrowhead(dl, tip, dir, kArrowLen * zoom, ec);
    }
    if (want_labels && !edge_dim && (e.piece & kEdgeLabel) != 0 && e.value_index != UINT32_MAX) {
      const bool curved = vs.edge_routing != 1 && vs.edge_routing != 2;
      edge_labels.push_back({curved ? ImBezierCubicCalc(p0, p1, p2, p3, 0.5f)
                                    : ImVec2((p0.x + p3.x) * 0.5f, (p0.y + p3.y) * 0.5f),
                             e.value_index, touches_hover ? col_edge_hi : col_text_muted});
    }

    // #18: track the nearest edge under the cursor (screen space). Hit-test uses
    // the bezier approximation regardless of routing (close enough for picking).
    if (want_edge_hover) {
      float d2 = dist_sq_point_bezier(mouse, p0, p1, p2, p3, 12);
      if (d2 < hover_edge_d2) {
        hover_edge_d2 = d2;
        hover_edge = static_cast<int32_t>(edge_idx);
      }
    }
  }

  // Tensor shapes on the edges, as Netron prints them. A label that would cover another
  // one is left out: a pile of them says nothing, and the tooltip still has the shape.
  if (const ir::Model* m = session.model();
      m != nullptr && !edge_labels.empty() && session.current_graph() < m->graphs.size()) {
    const auto& values = m->graphs[session.current_graph()].values;
    constexpr size_t kMaxLabels = 512;  // the overlap test is quadratic
    static std::vector<ImRect> placed;
    placed.clear();
    const float px = kEdgeLabelPx * zoom;
    for (const PendingLabel& l : edge_labels) {
      if (placed.size() >= kMaxLabels) break;
      if (l.value >= values.size()) continue;
      char buf[48];
      const std::string_view t = edge_label(values[l.value], buf);
      if (t.empty()) continue;
      const ImVec2 ts =
          fonts.body->CalcTextSizeA(px, FLT_MAX, 0.0f, t.data(), t.data() + t.size());
      const ImVec2 at(l.center.x - ts.x * 0.5f, l.center.y - ts.y * 0.5f);
      const ImRect r(ImVec2(at.x - 3.0f * zoom, at.y), ImVec2(at.x + ts.x + 3.0f * zoom, at.y + ts.y));
      if (std::any_of(placed.begin(), placed.end(), [&](const ImRect& q) { return q.Overlaps(r); }))
        continue;
      placed.push_back(r);
      dl->AddRectFilled(r.Min, r.Max, col_canvas_bg, 3.0f * zoom);
      dl->AddText(fonts.body, px, at, l.col, t.data(), t.data() + t.size());
    }
  }

  // #18: shape/dtype tooltip for the hovered edge. Uses the value_index the layout
  // recorded on the edge (frozen Layout.h contract) to look up the ValueInfo in the
  // current graph — pure structural read, no payload bytes.
  if (want_edge_hover && hover_edge >= 0 &&
      hover_edge_d2 <= kEdgePickPx * kEdgePickPx) {
    const EdgeCurve& e = layout->edges[static_cast<size_t>(hover_edge)];
    const ir::Model* m = session.model();
    uint32_t gi = session.current_graph();
    if (m != nullptr && gi < m->graphs.size() &&
        e.value_index != UINT32_MAX &&
        e.value_index < m->graphs[gi].values.size()) {
      const ir::ValueInfo& vi = m->graphs[gi].values[e.value_index];
      std::string_view nm = m->str(vi.name);
      ImGui::BeginTooltip();
      if (!nm.empty()) ImGui::TextUnformatted(std::string(nm).c_str());
      ImGui::Text("%s  %s", panel_detail::shape_string(vi.shape).c_str(),
                  ir::dtype_name(vi.dtype));
      ImGui::EndTooltip();
    }
  }

  // --- Draw nodes (LOD by zoom) ----------------------------------------------
  // #99: both tiers walk the ascending candidate list (layout order preserved)
  // and reuse ONE NodeLabel across the loop, so no node costs an allocation.
  NodeLabel lab;
  const auto& display = session.collapse().display_nodes();
  auto is_io_box = [&](uint32_t did) { return did < display.size() && display[did].is_io(); };
  // A model input or output is a pill, so the ends of the graph stand out by shape.
  auto node_rounding = [&](uint32_t did) {
    return zoom < kZoomMid ? 3.0f : (is_io_box(did) ? kNodeHeaderH * 0.5f : 6.0f) * zoom;
  };
  if (zoom < kZoomFlat) {
    // Lowest LOD: one blob per collapse group / node, tinted by category.
    for (const uint32_t bi : vis_boxes) {
      if (bi >= layout->boxes.size()) continue;  // never index a stale grid
      const NodeBox& b = layout->boxes[bi];
      if (box_culled(b.display_id)) continue;
      ImVec2 bmin(b.pos.x, b.pos.y);
      ImVec2 bmax(b.pos.x + b.size.x, b.pos.y + b.size.y);
      if (!aabb_overlap(bmin, bmax, vw_min, vw_max)) continue;
      fill_label(app, b.display_id, lab);
      ImVec2 c = world_to_screen(
          cam, origin,
          ImVec2((bmin.x + bmax.x) * 0.5f, (bmin.y + bmax.y) * 0.5f));
      float r = std::max(2.0f, 0.25f * b.size.x * zoom);
      // Diff overlay overrides the category color at the low-LOD blob site.
      // #104: the blob reads the LIVE style, so accessible mode's palette
      // reaches the lowest LOD too (the cue itself is invisible at blob size).
      ImU32 blob = app.category_style_for(lab.cat).color;
      // Diff overlay wins; else cost heatmap; else category color.
      DiffTint tint = diff_tint_for_display(app, static_cast<int32_t>(b.display_id));
      if (tint.active) {
        blob = tint.color;
      } else {
        CostTint ct = cost_tint_for_display(app, static_cast<int32_t>(b.display_id));
        if (ct.active) blob = ct.color;
      }
      if (nav_dim(b.display_id)) blob = with_alpha_mul(blob, kDimAlpha);
      dl->AddCircleFilled(c, r, blob, 8);
    }
  } else {
    for (const uint32_t bi : vis_boxes) {
      if (bi >= layout->boxes.size()) continue;  // never index a stale grid
      const NodeBox& b = layout->boxes[bi];
      if (box_culled(b.display_id)) continue;
      ImVec2 bmin(b.pos.x, b.pos.y);
      ImVec2 bmax(b.pos.x + b.size.x, b.pos.y + b.size.y);
      if (!aabb_overlap(bmin, bmax, vw_min, vw_max)) continue;

      ImVec2 smin = world_to_screen(cam, origin, bmin);
      ImVec2 smax = world_to_screen(cam, origin, bmax);
      const bool selected =
          vs.selected_display == static_cast<int32_t>(b.display_id);
      const bool hovered = hover_box == static_cast<int32_t>(b.display_id);
      const bool dimmed = nav_dim(b.display_id);
      fill_label(app, b.display_id, lab);
      // #104: the live style, not the fixed palette — accessible mode swaps the
      // colour AND the border cue, and the cue is drawn below with the outline.
      const CategoryStyle style = app.category_style_for(lab.cat);
      ImU32 header = style.color;
      // Diff overlay wins; else cost heatmap; else category color.
      DiffTint tint = diff_tint_for_display(app, static_cast<int32_t>(b.display_id));
      if (tint.active) {
        header = tint.color;
      } else {
        CostTint ct = cost_tint_for_display(app, static_cast<int32_t>(b.display_id));
        if (ct.active) header = ct.color;
      }
      if (dimmed) header = with_alpha_mul(header, kDimAlpha);

      ImU32 body = hovered ? theme.body_hover : theme.body;
      if (dimmed) body = with_alpha_mul(body, kDimAlpha);

      // #150: the op_type sits INSIDE the header strip, so its colour is derived
      // from that strip, after every override that can change it (diff tint, cost
      // heatmap, nav dim) has already been applied above. Computed here rather
      // than hoisted out of the loop precisely because it is per-node: two
      // adjacent nodes legitimately get opposite label colours.
      //
      // The strip is drawn ON TOP of the body rect, so a dimmed (translucent)
      // header composites over the body, which itself composites over the canvas.
      // Passing the body-over-canvas colour as the backdrop is what makes the
      // ratio the maths reports the ratio the user actually sees.
      //
      const ImU32 col_label =
          readable_label_color(header, composite_over(body, col_canvas_bg));

      if (zoom < kZoomMid) {
        // Flat rect, no text.
        dl->AddRectFilled(smin, smax, body, 3.0f);
        add_cue_rect(dl, smin, smax, header, 3.0f, style.pattern, 2.0f);
      } else {
        // Rounded body and coloured header. A node with nothing below its op type is
        // all header, like Netron's.
        const float header_h = std::min(kNodeHeaderH * zoom, smax.y - smin.y);
        const bool has_body = smax.y - smin.y > header_h + 1.0f;
        const bool io_box = is_io_box(b.display_id);
        const float rounding = node_rounding(b.display_id);
        if (zoom > kZoomFull && !dimmed) {
          // Two faint layers make a soft edge; a real blur would need a texture.
          dl->AddRectFilled(ImVec2(smin.x - zoom, smin.y + zoom),
                            ImVec2(smax.x + zoom, smax.y + 3.0f * zoom), theme.shadow,
                            rounding + zoom);
          dl->AddRectFilled(ImVec2(smin.x, smin.y + zoom), ImVec2(smax.x, smax.y + 2.0f * zoom),
                            theme.shadow, rounding);
        }
        if (has_body) dl->AddRectFilled(smin, smax, body, rounding);
        dl->AddRectFilled(smin, ImVec2(smax.x, smin.y + header_h), header, rounding,
                          has_body ? ImDrawFlags_RoundCornersTop : ImDrawFlags_RoundCornersAll);
        if (hovered && !has_body)
          dl->AddRectFilled(smin, smax, IM_COL32(255, 255, 255, 28), rounding);
        // #104: the cue must be legible, so a non-solid pattern is stroked in
        // the category colour rather than the theme's neutral border. A dark
        // grey dash on a dark body is invisible, which would make accessible
        // mode look enabled while encoding nothing. On a header-only box the colour
        // is the fill, so the stroke takes the label's colour instead.
        const bool cued = style.pattern != CategoryPattern::Solid;
        const ImU32 cue = has_body ? header : col_label;
        add_cue_rect(dl, smin, smax, cued ? cue : col_border, rounding,
                     style.pattern, cued ? 1.5f : 1.0f);

        // Text is sized in world units, so it always fits the box the layout measured.
        // The canvas clips it, which matters only while a new layout is on its way.
        auto text = [&](ImFont* f, float px, ImVec2 at, ImU32 col, std::string_view t) {
          if (f != nullptr && !t.empty())
            dl->AddText(f, px * zoom, at, col, t.data(), t.data() + t.size());
        };
        auto fade = [&](ImU32 col) { return dimmed ? with_alpha_mul(col, kDimAlpha) : col; };
        const float left = smin.x + (kNodePadX + (io_box ? kIoExtraPadX : 0.0f)) * zoom;
        dl->PushClipRect(smin, smax, true);
        if (zoom > kZoomFull) {
          const NodeContent& c = node_content(session, *layout, b.display_id);
          text(fonts.bold, kNodeTitlePx,
               ImVec2(left, smin.y + (kNodeHeaderH - kNodeTitlePx) * 0.5f * zoom), col_label,
               c.title);
          float y = smin.y + (kNodeHeaderH + kNodeBodyPadY + (kNodeRowH - kNodeRowPx) * 0.5f) * zoom;
          if (!c.subtitle.empty()) {
            text(fonts.body, kNodeRowPx, ImVec2(left, y), fade(col_text_muted), c.subtitle);
            y += kNodeRowH * zoom;
          }
          for (const NodeRow& r : c.rows) {
            float x = left;
            if (!r.name.empty()) {
              text(fonts.body, kNodeRowPx, ImVec2(x, y), fade(col_row_name), r.name);
              x += (text_width(FontWeight::Regular, kNodeRowPx, r.name) + kNodeRowGap) * zoom;
            }
            text(fonts.body, kNodeRowPx, ImVec2(x, y), fade(col_text_muted), r.value);
            y += kNodeRowH * zoom;
          }
        } else {
          text(fonts.bold, kNodeTitlePx,
               ImVec2(left, smin.y + (kNodeHeaderH - kNodeTitlePx) * 0.5f * zoom), col_label,
               lab.primary);
        }
        dl->PopClipRect();
      }

      // #14: critical-path glow — a warm outline on nodes of the heaviest FLOP
      // chain (drawn under the selection outline so selection still reads on top).
      if (on_critical(b.display_id)) {
        const ImU32 glow = IM_COL32(255, 170, 60, 235);
        dl->AddRect(ImVec2(smin.x - 3, smin.y - 3), ImVec2(smax.x + 3, smax.y + 3),
                    glow, 7.0f, 0, 3.0f);
      }

      // Selection / search-hit outlines.
      if (selected) {
        const float round = node_rounding(b.display_id) + 3.0f;
        dl->AddRect(ImVec2(smin.x - 3, smin.y - 3), ImVec2(smax.x + 3, smax.y + 3),
                    col_accent, round, 0, 2.0f);
      }

      // Feature 2: "+N" badge counting this consumer's hidden constant/
      // initializer inputs (only when the hide-const toggle is on and we're at a
      // legible LOD).
      if (hide_const && zoom >= kZoomFlat &&
          b.display_id < rc.const_badge.size() &&
          rc.const_badge.size() == disp_count && rc.const_badge[b.display_id] > 0 &&
          fonts.body != nullptr) {
        char badge[16];
        std::snprintf(badge, sizeof(badge), "+%u",
                      static_cast<unsigned>(rc.const_badge[b.display_id]));
        float bs = text_px_for_badge(zoom);
        ImVec2 ts = fonts.body->CalcTextSizeA(bs, FLT_MAX, 0.0f, badge);
        ImVec2 bp(smin.x - ts.x - 4.0f, smin.y);
        dl->AddRectFilled(ImVec2(bp.x - 2, bp.y - 1),
                          ImVec2(bp.x + ts.x + 2, bp.y + ts.y + 1),
                          IM_COL32(60, 66, 78, 230), 3.0f);
        dl->AddText(fonts.body, bs, bp, col_text_muted, badge);
      }
    }

    // Search-hit pulse: outline the current search target if it maps to a box.
    // #99: the target box is resolved once and cached (see search_pulse_box);
    // this used to re-run the fuzzy query AND scan every box, allocating a
    // NodeLabel per box, every single frame the overlay was open.
    if (vs.search_open && !vs.search_query.empty()) {
      const int64_t target = search_pulse_box(session, *layout, vs.search_query,
                                              vs.search_active_result);
      if (target >= 0 && static_cast<size_t>(target) < layout->boxes.size()) {
        const NodeBox& b = layout->boxes[static_cast<size_t>(target)];
        ImVec2 smin = world_to_screen(cam, origin, ImVec2(b.pos.x, b.pos.y));
        ImVec2 smax = world_to_screen(
            cam, origin, ImVec2(b.pos.x + b.size.x, b.pos.y + b.size.y));
        ImU32 pc = lerp_col(col_accent, IM_COL32(255, 220, 120, 255), pulse);
        dl->AddRect(ImVec2(smin.x - 3, smin.y - 3),
                    ImVec2(smax.x + 3, smax.y + 3), pc, 7.0f, 0, 3.0f);
      }
    }
  }

  dl->PopClipRect();

  // --- Interactions ----------------------------------------------------------
  // #17: record a leaf-node selection in the focus history so back/forward can
  // step through visited nodes. Maps a display id to its stable IR node index.
  auto record_focus_for_display = [&](int32_t disp_id) {
    if (disp_id < 0) return;
    const auto& disp = session.collapse().display_nodes();
    if (static_cast<size_t>(disp_id) >= disp.size()) return;
    const DisplayNode& dn = disp[static_cast<size_t>(disp_id)];
    if (dn.is_leaf()) nav_record_focus(app, dn.ir_node);
  };

  if (canvas_hovered) {
    // #158: select on RELEASE, and only if the press began on the canvas outside
    // the overlays (minimap, pinned chips) and never passed the drag threshold.
    // Selecting on press meant a drag that started on a node selected it (and
    // dimmed the rest of the graph) before panning; now a pan never selects.
    const bool left_click = canvas_click_selects(
        canvas_released && ImGui::IsMouseReleased(ImGuiMouseButton_Left),
        ImGui::IsMouseDragPastThreshold(ImGuiMouseButton_Left), left_press_in_overlay,
        space);
    if (left_click) {
      vs.selected_display = hover_box;  // -1 clears when clicking empty space.
      record_focus_for_display(hover_box);
    }
    if (ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left) && hover_box >= 0 &&
        !left_press_in_overlay) {
      const auto& disp = session.collapse().display_nodes();
      if (static_cast<size_t>(hover_box) < disp.size()) {
        const DisplayNode& dn = disp[static_cast<size_t>(hover_box)];
        if (dn.is_group && dn.group_index != UINT32_MAX)
          session.toggle_group(dn.group_index);  // expand/collapse (spec §7.2.6).
      }
    }
    if (ImGui::IsMouseClicked(ImGuiMouseButton_Right) && hover_box >= 0) {
      vs.selected_display = hover_box;
      ImGui::OpenPopup("canvas_ctx");
    }
  }

  if (ImGui::BeginPopup("canvas_ctx")) {
    if (vs.selected_display >= 0) {
      NodeLabel ctx_lab;
      fill_label(app, static_cast<uint32_t>(vs.selected_display), ctx_lab);
      ImGui::TextDisabled("%.*s", static_cast<int>(ctx_lab.primary.size()),
                          ctx_lab.primary.data());
      ImGui::Separator();
      if (ImGui::MenuItem("Copy name")) {
        // The clipboard API needs a NUL-terminated buffer, so this ONE call site
        // materializes a string — on a click, not per frame, so it is free.
        std::string_view nm =
            ctx_lab.secondary.empty() ? ctx_lab.primary : ctx_lab.secondary;
        ImGui::SetClipboardText(std::string(nm).c_str());
      }
      // #57: copy the node's op/attrs/input-output shapes as JSON to the clipboard.
      const ir::Model* cm = session.model();
      uint32_t cgi = session.current_graph();
      const auto& cdisp = session.collapse().display_nodes();
      if (cm != nullptr && cgi < cm->graphs.size() &&
          static_cast<size_t>(vs.selected_display) < cdisp.size()) {
        const DisplayNode& cdn = cdisp[static_cast<size_t>(vs.selected_display)];
        if (cdn.is_leaf() && cdn.ir_node < cm->graphs[cgi].nodes.size() &&
            ImGui::MenuItem("Copy as JSON")) {
          const ir::Graph& cg = cm->graphs[cgi];
          std::string js =
              panel_detail::node_to_json(*cm, cg, cg.nodes[cdn.ir_node]);
          ImGui::SetClipboardText(js.c_str());
        }
      }
      const auto& disp = session.collapse().display_nodes();
      if (static_cast<size_t>(vs.selected_display) < disp.size()) {
        const DisplayNode& dn = disp[static_cast<size_t>(vs.selected_display)];
        if (dn.is_group && ImGui::MenuItem("Expand / collapse"))
          session.toggle_group(dn.group_index);

        // #15 path-between + #19 pin operate on a leaf node's STABLE IR index (a
        // display id would be repointed by a later collapse/expand — see #15 in
        // GraphNav.h). vs.nav is non-null here (ensure_nav ran before the canvas).
        if (dn.is_leaf() && vs.nav) {
          ImGui::Separator();
          if (ImGui::MenuItem("Path: set as A"))
            vs.nav->path_a = static_cast<int32_t>(dn.ir_node);
          if (ImGui::MenuItem("Path: set as B"))
            vs.nav->path_b = static_cast<int32_t>(dn.ir_node);
          if (vs.nav->path_active() && ImGui::MenuItem("Path: clear")) {
            vs.nav->path_a = -1;
            vs.nav->path_b = -1;
          }
          ImGui::Separator();
          const bool pinned =
              std::find(vs.nav->pinned.begin(), vs.nav->pinned.end(),
                        dn.ir_node) != vs.nav->pinned.end();
          if (ImGui::MenuItem(pinned ? "Unpin node" : "Pin node"))
            nav_toggle_pin(app, dn.ir_node);
        }
      }
    }
    ImGui::EndPopup();
  }

  // #19: pinned-node strip along the canvas top edge (screen-space overlay). Drawn
  // over nodes so pins stay visible while panning a huge graph.
  draw_pinned_strip(app, origin, canvas_size);

  // Minimap is drawn inside the same child region, inset bottom-right.
  draw_minimap(app);

  // Heatmap legend, inset top-left (only when the cost heatmap is active).
  draw_heatmap_legend(app);

  ImGui::EndChild();
  ImGui::End();
}

}  // namespace netvis
