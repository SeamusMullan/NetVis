// SPDX-License-Identifier: Apache-2.0
// view/SvgExport.cpp — #55 vector (SVG) export of the current graph.
//
// DECISION: SVG is emitted from the WORLD-SPACE layout (boxes + routed edges +
// node labels), NOT the screen framebuffer — so the export is a clean, resolution-
// independent vector of the ENTIRE graph regardless of the current pan/zoom (unlike
// export_view_png, which reads back the visible window). It reuses the same
// per-category header color the canvas draws (App::category_color) so the vector
// matches the on-screen palette. Pure over published engine state (layout +
// collapse + model); no ImGui, no payload reads.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>
#include <unordered_set>

#include "engine/LayoutEngine.h"
#include "engine/NodeContent.h"
#include "engine/OpCategory.h"
#include "engine/TextMetrics.h"
#include "engine/plugin/Registry.h"
#include "ir/IR.h"
#include "view/App.h"
#include "view/CanvasTheme.h"
#include "view/TextContrast.h"

namespace netvis {

namespace {

std::string xml_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    switch (c) {
      case '&': out += "&amp;"; break;
      case '<': out += "&lt;"; break;
      case '>': out += "&gt;"; break;
      case '"': out += "&quot;"; break;
      case '\'': out += "&apos;"; break;
      default: out.push_back(c);
    }
  }
  return out;
}

std::string hex_color(ImU32 c) {
  unsigned r = (c >> IM_COL32_R_SHIFT) & 0xFF;
  unsigned g = (c >> IM_COL32_G_SHIFT) & 0xFF;
  unsigned b = (c >> IM_COL32_B_SHIFT) & 0xFF;
  char buf[8];
  std::snprintf(buf, sizeof(buf), "#%02x%02x%02x", r, g, b);
  return buf;
}

}  // namespace

void App::export_view_svg(const std::string& path) {
  ModelSession& s = session();
  const LayoutResult* layout = s.layout();
  const ir::Model* model = s.model();
  if (layout == nullptr || layout->boxes.empty() || model == nullptr) {
    add_toast("Nothing to export (no layout)", true);
    return;
  }

  const uint32_t gi = s.current_graph();
  const auto& disp = s.collapse().display_nodes();
  const bool dark = view().dark_theme;

  // World bounds -> SVG canvas with a small margin.
  const float margin = 40.0f;
  const float minx = layout->bounds_min.x - margin;
  const float miny = layout->bounds_min.y - margin;
  const float w = (layout->bounds_max.x - layout->bounds_min.x) + 2 * margin;
  const float h = (layout->bounds_max.y - layout->bounds_min.y) + 2 * margin;

  std::string svg;
  svg.reserve(64 * 1024);
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"%.0f\" "
                "height=\"%.0f\" viewBox=\"%.1f %.1f %.1f %.1f\">\n",
                w, h, minx, miny, w, h);
  svg += buf;
  // Background.
  svg += "<rect x=\"";
  std::snprintf(buf, sizeof(buf), "%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\"",
                minx, miny, w, h);
  svg += buf;
  const CanvasTheme& theme = canvas_theme(dark);
  const std::string canvas_col = hex_color(theme.canvas);
  svg += " fill=\"" + canvas_col + "\"/>\n";

  const std::string edge = hex_color(theme.edge);
  const char* edge_col = edge.c_str();
  // Edges as cubic bezier paths (matches the default on-screen routing).
  for (const EdgeCurve& e : layout->edges) {
    std::snprintf(buf, sizeof(buf),
                  "<path d=\"M %.1f %.1f C %.1f %.1f %.1f %.1f %.1f %.1f\" "
                  "fill=\"none\" stroke=\"%s\" stroke-width=\"1.25\"/>\n",
                  e.p0.x, e.p0.y, e.p1.x, e.p1.y, e.p2.x, e.p2.y, e.p3.x, e.p3.y,
                  edge_col);
    svg += buf;
    // The arrowhead the canvas draws, at the end the data goes to.
    if ((e.piece & (e.reversed ? kEdgeFirst : kEdgeLast)) == 0) continue;
    const Vec2 tip = e.reversed ? e.p0 : e.p3;
    const Vec2 from = e.reversed ? e.p1 : e.p2;
    float dx = tip.x - from.x, dy = tip.y - from.y;
    const float len = std::sqrt(dx * dx + dy * dy);
    if (len < 1e-3f) continue;
    dx *= kArrowLen / len;
    dy *= kArrowLen / len;
    std::snprintf(buf, sizeof(buf),
                  "<path d=\"M %.1f %.1f L %.1f %.1f L %.1f %.1f Z\" fill=\"%s\"/>\n", tip.x,
                  tip.y, tip.x - dx - dy * 0.45f, tip.y - dy + dx * 0.45f,
                  tip.x - dx + dy * 0.45f, tip.y - dy - dx * 0.45f, edge_col);
    svg += buf;
  }

  // Node boxes: body rect + colored header strip + op label.
  const std::string body_hex = hex_color(theme.body), text_hex = hex_color(theme.text),
                    muted_hex = hex_color(theme.text_muted);
  const char* body_fill = body_hex.c_str();
  const char* text_col = text_hex.c_str();
  const char* muted_col = muted_hex.c_str();
  // The canvas's border is translucent; not every SVG viewer handles that in a colour.
  const std::string border_hex = hex_color(composite_over(theme.border, theme.body));
  const char* border = border_hex.c_str();

  // Every line states its width: a viewer without the app's font falls back to another,
  // and browsers then fit the line into the box that was measured for it.
  auto width = [](FontWeight f, float px, std::string_view t) { return text_width(f, px, t); };
  constexpr FontWeight small = FontWeight::Regular;
  constexpr const char* kFamily = "Inter, system-ui, Segoe UI, DejaVu Sans, sans-serif";
  auto text = [&](float x, float y, float px, float fit, const char* col, std::string_view t,
                  const char* extra = "") {
    if (t.empty()) return;
    svg += "<text x=\"";
    std::snprintf(buf, sizeof(buf), "%.1f\" y=\"%.1f\" font-size=\"%.1f\" fill=\"%s\"", x, y, px * kEmPerLine,
                  col);
    svg += buf;
    if (fit > 0.0f) {
      std::snprintf(buf, sizeof(buf), " textLength=\"%.1f\" lengthAdjust=\"spacingAndGlyphs\"", fit);
      svg += buf;
    }
    svg += extra;
    svg += " font-family=\"";
    svg += kFamily;
    svg += "\">";
    svg += xml_escape(t);
    svg += "</text>\n";
  };

  // Tensor shapes on the edges. As on the canvas, one that would cover another is left
  // out; the whole graph is written here, so taken space is kept as coarse cells.
  if (gi < model->graphs.size()) {
    const auto& values = model->graphs[gi].values;
    std::unordered_set<uint64_t> taken;
    std::string halo = " stroke=\"";
    halo += canvas_col;
    halo += "\" stroke-width=\"4\" paint-order=\"stroke\"";
    for (const EdgeCurve& e : layout->edges) {
      if ((e.piece & kEdgeLabel) == 0 || e.value_index >= values.size()) continue;
      char label[48];
      const std::string_view t = edge_label(values[e.value_index], label);
      if (t.empty()) continue;
      const float tw = width(small, kEdgeLabelPx, t);
      const float cx = (e.p0.x + 3.0f * (e.p1.x + e.p2.x) + e.p3.x) / 8.0f;
      const float cy = (e.p0.y + 3.0f * (e.p1.y + e.p2.y) + e.p3.y) / 8.0f;
      constexpr float kCell = 14.0f;
      const auto cell = [](float v) { return static_cast<int32_t>(std::floor(v / kCell)); };
      const uint64_t row = static_cast<uint64_t>(static_cast<uint32_t>(cell(cy))) << 32;
      const int32_t c0 = cell(cx - tw * 0.5f), c1 = cell(cx + tw * 0.5f);
      bool free = true;
      for (int32_t c = c0; c <= c1; ++c) free = free && taken.count(row | static_cast<uint32_t>(c)) == 0;
      if (!free) continue;
      for (int32_t c = c0; c <= c1; ++c) taken.insert(row | static_cast<uint32_t>(c));
      text(cx - tw * 0.5f, cy + kEdgeLabelPx * 0.35f, kEdgeLabelPx, tw, muted_col, t, halo.c_str());
    }
  }
  const NodeContentBuilder content(*model, gi, s.collapse(),
                                   NodeContentOptions::from_bits(layout->style));
  for (const NodeBox& b : layout->boxes) {
    // Resolve the op category + label for this display node.
    OpCategory cat = OpCategory::Other;
    std::string label = "node";
    if (b.display_id < disp.size()) {
      const DisplayNode& dn = disp[b.display_id];
      if (dn.is_group) {
        const auto& groups = s.collapse().groups();
        if (dn.group_index < groups.size()) {
          label = groups[dn.group_index].label.empty() ? "group"
                                                       : groups[dn.group_index].label;
          if (gi < model->graphs.size() &&
              !groups[dn.group_index].representative_nodes.empty()) {
            uint32_t ni = groups[dn.group_index].representative_nodes.front();
            if (ni < model->graphs[gi].nodes.size())
              cat = plugin::resolve_category(*model, model->graphs[gi],
                                             model->graphs[gi].nodes[ni]);
          }
        }
      } else if (dn.is_io()) {
        cat = OpCategory::IO;
      } else if (gi < model->graphs.size() &&
                 dn.ir_node < model->graphs[gi].nodes.size()) {
        const ir::Node& node = model->graphs[gi].nodes[dn.ir_node];
        std::string_view op = model->str(node.op_type);
        if (!op.empty()) label = std::string(op);
        cat = plugin::resolve_category(*model, model->graphs[gi], node);
      }
    }
    // #104: the live style, so an accessible-palette export matches the canvas
    // rather than silently falling back to the fixed palette.
    const CategoryStyle st = category_style_for(cat);
    const std::string header = hex_color(st.color);
    // The non-colour cue becomes a stroke pattern: SVG can carry it, so the
    // exported file keeps the same encoding the window shows.
    const char* dash = "";
    if (st.pattern == CategoryPattern::Dotted)
      dash = " stroke-dasharray=\"2 3\"";
    else if (st.pattern == CategoryPattern::Dashed)
      dash = " stroke-dasharray=\"6 4\"";
    const float hdr_h = std::min(kNodeHeaderH, b.size.y);
    const bool io_box = b.display_id < disp.size() && disp[b.display_id].is_io();
    const float rx = io_box ? hdr_h * 0.5f : 6.0f;

    // Body.
    std::snprintf(buf, sizeof(buf),
                  "<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" "
                  "rx=\"%.0f\" fill=\"%s\" stroke=\"%s\" stroke-width=\"1\"%s/>\n",
                  b.pos.x, b.pos.y, b.size.x, b.size.y, rx, body_fill, border, dash);
    svg += buf;
    if (st.pattern == CategoryPattern::DoubleLine) {
      std::snprintf(buf, sizeof(buf),
                    "<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" "
                    "rx=\"3\" fill=\"none\" stroke=\"%s\" stroke-width=\"1\"/>\n",
                    b.pos.x + 2.0f, b.pos.y + 2.0f, b.size.x - 4.0f,
                    b.size.y - 4.0f, border);
      svg += buf;
    }
    // Header strip. Only its top corners are round when there are rows below it.
    if (b.size.y > hdr_h + 1.0f) {
      std::snprintf(buf, sizeof(buf),
                    "<path d=\"M %.1f %.1f v %.1f a %.0f %.0f 0 0 1 %.0f -%.0f h %.1f "
                    "a %.0f %.0f 0 0 1 %.0f %.0f v %.1f Z\" fill=\"%s\"/>\n",
                    b.pos.x, b.pos.y + hdr_h, rx - hdr_h, rx, rx, rx, rx, b.size.x - 2.0f * rx,
                    rx, rx, rx, rx, hdr_h - rx, header.c_str());
    } else {
      std::snprintf(buf, sizeof(buf),
                    "<rect x=\"%.1f\" y=\"%.1f\" width=\"%.1f\" height=\"%.1f\" "
                    "rx=\"%.0f\" fill=\"%s\"/>\n",
                    b.pos.x, b.pos.y, b.size.x, hdr_h, rx, header.c_str());
    }
    svg += buf;
    // Op type in the header, in the colour the canvas would pick for that fill, then
    // the same lines the canvas draws below it.
    const NodeContent c = content.build(b.display_id < disp.size() ? disp[b.display_id]
                                                                   : DisplayNode{});
    const float left = b.pos.x + kNodePadX + (io_box ? kIoExtraPadX : 0.0f);
    const std::string title_col = hex_color(readable_label_color(st.color, st.color));
    text(left, b.pos.y + kNodeHeaderH * 0.5f + 5.0f, kNodeTitlePx,
         width(FontWeight::SemiBold, kNodeTitlePx, c.title), title_col.c_str(), c.title,
         " font-weight=\"600\"");
    float y = b.pos.y + kNodeHeaderH + kNodeBodyPadY + kNodeRowPx;
    if (!c.subtitle.empty()) {
      text(left, y, kNodeRowPx, width(small, kNodeRowPx, c.subtitle), muted_col, c.subtitle);
      y += kNodeRowH;
    }
    for (const NodeRow& r : c.rows) {
      const float name_w = width(small, kNodeRowPx, r.name);
      text(left, y, kNodeRowPx, width(small, kNodeRowPx, r.name), text_col, r.name);
      text(left + (name_w > 0.0f ? name_w + kNodeRowGap : 0.0f), y, kNodeRowPx,
           width(small, kNodeRowPx, r.value), muted_col, r.value);
      y += kNodeRowH;
    }
  }

  svg += "</svg>\n";

  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    add_toast("Could not write SVG", true);
    return;
  }
  const size_t wrote = std::fwrite(svg.data(), 1, svg.size(), f);
  const bool close_ok = std::fclose(f) == 0;
  if (wrote != svg.size() || !close_ok) {
    add_toast("SVG write incomplete (disk full?)", true);
    return;
  }
  add_toast(std::string("Exported ") + path, false);
}

}  // namespace netvis
