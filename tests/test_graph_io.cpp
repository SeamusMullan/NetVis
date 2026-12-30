// SPDX-License-Identifier: Apache-2.0
// tests/test_graph_io.cpp — graph inputs and outputs as boxes, and how long edges bend.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "engine/CollapseTree.h"
#include "engine/Layout.h"
#include "engine/LayoutEngine.h"
#include "engine/NodeContent.h"
#include "ir/IR.h"

using namespace netvis;

namespace {

const std::string kX = "\xC3\x97";

Vec2 box_size(const DisplayNode&) { return Vec2{120.0f, 40.0f}; }

// A chain of `n` Relu nodes: value 0 is the input, value i+1 the output of node i.
// Value n is the graph output. With `skip`, node 0's output also feeds the last node.
ir::Model chain(int n, bool skip = false) {
  ir::Model m;
  m.has_graph = true;
  m.format_name = m.intern("TEST");
  m.graphs.emplace_back();
  ir::Graph& g = m.graphs[0];
  for (int i = 0; i <= n; ++i) {
    ir::ValueInfo v;
    v.name = m.intern("v" + std::to_string(i));
    v.producer = i - 1;
    g.values.push_back(v);
  }
  for (int i = 0; i < n; ++i) {
    ir::Node node;
    node.op_type = m.intern("Relu");
    node.inputs.begin = static_cast<uint32_t>(g.edge_refs.size());
    g.edge_refs.push_back(static_cast<uint32_t>(i));
    if (skip && i == n - 1) g.edge_refs.push_back(1);
    node.inputs.count = static_cast<uint32_t>(g.edge_refs.size()) - node.inputs.begin;
    node.outputs.begin = static_cast<uint32_t>(g.edge_refs.size());
    node.outputs.count = 1;
    g.edge_refs.push_back(static_cast<uint32_t>(i + 1));
    g.nodes.push_back(node);
  }
  g.graph_inputs.push_back(0);
  g.graph_outputs.push_back(static_cast<uint32_t>(n));
  return m;
}

CollapseTree tree(const ir::Model& m) {
  CollapseTree c;
  c.set_show_io(true);
  c.build(m, 0);
  return c;
}

const NodeBox& box_of(const LayoutResult& r, uint32_t display_id) {
  const auto it = std::find_if(r.boxes.begin(), r.boxes.end(),
                               [&](const NodeBox& b) { return b.display_id == display_id; });
  REQUIRE(it != r.boxes.end());
  return *it;
}

}  // namespace

TEST_CASE("graph inputs and outputs are listed after the operators, only on request") {
  const ir::Model m = chain(3);
  CollapseTree plain;
  plain.build(m, 0);
  CHECK(plain.display_nodes().size() == 3);

  CollapseTree c = tree(m);
  REQUIRE(c.display_nodes().size() == 5);
  for (int i = 0; i < 3; ++i) CHECK(c.display_nodes()[i].is_leaf());
  const DisplayNode& in = c.display_nodes()[3];
  const DisplayNode& out = c.display_nodes()[4];
  CHECK(in.is_io());
  CHECK_FALSE(in.is_leaf());
  CHECK_FALSE(in.io_output);
  CHECK(in.io_value == 0);
  CHECK(out.io_output);
  CHECK(out.io_value == 3);
  // The cached layout of one must never be used for the other.
  CHECK(c.collapse_hash() != plain.collapse_hash());

  c.build(m, 0);  // the choice outlives a rebuild, as for a dive into a subgraph
  CHECK(c.display_nodes().size() == 5);
}

TEST_CASE("a weight that is also listed as a graph input gets no box") {
  ir::Model m = chain(2);
  ir::Graph& g = m.graphs[0];
  ir::ValueInfo w;
  w.name = m.intern("weight");
  g.values.push_back(w);
  ir::TensorRef t;
  t.name = w.name;
  g.initializers.push_back(t);
  g.graph_inputs.push_back(static_cast<uint32_t>(g.values.size() - 1));
  g.graph_inputs.push_back(999);  // out of range: ignored, not read

  CHECK(true_graph_inputs(g) == std::vector<uint32_t>{0});
  CHECK(tree(m).display_nodes().size() == 4);
}

TEST_CASE("input boxes sit above and output boxes below what they connect to") {
  const ir::Model m = chain(3);
  const CollapseTree c = tree(m);
  const LayoutResult r = compute_layout(m, 0, c, box_size, {}, nullptr);
  REQUIRE(r.boxes.size() == 5);
  CHECK(box_of(r, 3).layer < box_of(r, 0).layer);
  CHECK(box_of(r, 4).layer > box_of(r, 2).layer);

  auto has_edge = [&](uint32_t from, uint32_t to, uint32_t value) {
    return std::any_of(r.edges.begin(), r.edges.end(), [&](const EdgeCurve& e) {
      return e.from_display_id == from && e.to_display_id == to && e.value_index == value;
    });
  };
  CHECK(r.edges.size() == 4);
  CHECK(has_edge(3, 0, 0));
  CHECK(has_edge(2, 4, 3));

  // The opening view centres on the input's own box.
  const NodeBox& in = box_of(r, 3);
  const Vec2 a = opening_anchor(m.graphs[0], c, r);
  CHECK(a.x == doctest::Approx(in.pos.x + in.size.x * 0.5f));
  CHECK(a.y == doctest::Approx(in.pos.y + in.size.y * 0.5f));
}

TEST_CASE("an input that feeds many operators stays one box") {
  ir::Model m = chain(8);
  ir::Graph& g = m.graphs[0];
  // Every node also reads the graph input, as an attention mask does.
  for (size_t i = 1; i < g.nodes.size(); ++i) {
    ir::Node& n = g.nodes[i];
    const uint32_t first = g.edge_refs[n.inputs.begin];
    n.inputs.begin = static_cast<uint32_t>(g.edge_refs.size());
    n.inputs.count = 2;
    g.edge_refs.push_back(first);
    g.edge_refs.push_back(0);
  }
  const CollapseTree c = tree(m);
  const LayoutResult r = compute_layout(m, 0, c, box_size, {}, nullptr);
  CHECK(std::count_if(r.boxes.begin(), r.boxes.end(),
                      [](const NodeBox& b) { return b.display_id == 8; }) == 1);
}

TEST_CASE("a graph input passed straight to an output connects the two boxes") {
  ir::Model m = chain(1);
  m.graphs[0].graph_outputs.push_back(0);
  const CollapseTree c = tree(m);
  REQUIRE(c.display_nodes().size() == 4);
  const LayoutResult r = compute_layout(m, 0, c, box_size, {}, nullptr);
  CHECK(std::any_of(r.edges.begin(), r.edges.end(), [](const EdgeCurve& e) {
    return e.from_display_id == 1 && e.to_display_id == 3 && e.value_index == 0;
  }));
}

TEST_CASE("a long edge is smooth, clears the boxes beside it, and has one arrow and one label") {
  const ir::Model m = chain(12, /*skip=*/true);
  const CollapseTree c = tree(m);
  const LayoutResult r = compute_layout(m, 0, c, box_size, {}, nullptr);

  std::vector<EdgeCurve> skip;
  for (const EdgeCurve& e : r.edges)
    if (e.from_display_id == 0 && e.to_display_id == 11) skip.push_back(e);
  REQUIRE(skip.size() > 1);
  CHECK(skip.size() <= 5);  // simplified: not one piece per layer
  CHECK((skip.front().piece & kEdgeFirst) != 0);
  CHECK((skip.back().piece & kEdgeLast) != 0);

  int firsts = 0, lasts = 0, labels = 0;
  for (size_t i = 0; i < skip.size(); ++i) {
    const EdgeCurve& e = skip[i];
    firsts += (e.piece & kEdgeFirst) != 0;
    lasts += (e.piece & kEdgeLast) != 0;
    labels += (e.piece & kEdgeLabel) != 0;
    if (i > 0) {  // joined, with the same direction on both sides
      const EdgeCurve& q = skip[i - 1];
      CHECK(e.p0.x == q.p3.x);
      CHECK(e.p0.y == q.p3.y);
      const float before = (q.p3.x - q.p2.x) / (q.p3.y - q.p2.y);
      const float after = (e.p1.x - e.p0.x) / (e.p1.y - e.p0.y);
      CHECK(before == doctest::Approx(after).epsilon(0.01));
    }
    // Sample the curve against every box it does not belong to.
    for (int k = 1; k < 32; ++k) {
      const float t = static_cast<float>(k) / 32.0f, u = 1.0f - t;
      const float a = u * u * u, b = 3 * u * u * t, d = 3 * u * t * t, f = t * t * t;
      const float x = a * e.p0.x + b * e.p1.x + d * e.p2.x + f * e.p3.x;
      const float y = a * e.p0.y + b * e.p1.y + d * e.p2.y + f * e.p3.y;
      for (const NodeBox& n : r.boxes) {
        if (n.display_id == 0 || n.display_id == 11) continue;
        const bool inside = x > n.pos.x && x < n.pos.x + n.size.x && y > n.pos.y &&
                            y < n.pos.y + n.size.y;
        CHECK_FALSE(inside);
      }
    }
  }
  CHECK(firsts == 1);
  CHECK(lasts == 1);
  CHECK(labels == 1);
}

TEST_CASE("edge labels give the shape, or nothing when it is unknown or too long") {
  char buf[48];
  ir::ValueInfo v;
  CHECK(edge_label(v, buf).empty());
  for (int64_t d : {1, 64, 56, 56}) v.shape.push_back(d);
  CHECK(std::string(edge_label(v, buf)) == "1" + kX + "64" + kX + "56" + kX + "56");
  ir::ValueInfo dynamic;
  for (int64_t d : {-1, 3, -1, -1}) dynamic.shape.push_back(d);
  CHECK(std::string(edge_label(dynamic, buf)) == "?" + kX + "3" + kX + "?" + kX + "?");
  ir::ValueInfo big;
  for (int i = 0; i < 6; ++i) big.shape.push_back(INT64_MAX);
  CHECK(edge_label(big, buf).empty());
  ir::ValueInfo many;
  for (int i = 0; i < 40; ++i) many.shape.push_back(1);
  CHECK(edge_label(many, buf).empty());
}

TEST_CASE("an input or output box is titled with the value's name") {
  const ir::Model m = chain(2);
  const CollapseTree c = tree(m);
  const NodeContentBuilder b(m, 0, c, {});
  CHECK(b.build(c.display_nodes()[2]).title == "v0");
  CHECK(b.build(c.display_nodes()[3]).title == "v2");
  CHECK(b.build(c.display_nodes()[2]).lines() == 0);
}
