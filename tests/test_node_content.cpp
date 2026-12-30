// SPDX-License-Identifier: Apache-2.0
// tests/test_node_content.cpp — what a node box says, and that the layout and its
// cache follow it.
#include <doctest/doctest.h>

#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include "engine/CollapseTree.h"
#include "engine/LayoutCache.h"
#include "engine/LayoutEngine.h"
#include "engine/NodeContent.h"
#include "ir/IR.h"

using namespace netvis;

namespace {

const std::string kX = "\xC3\x97";
const std::string kDots = "\xE2\x80\xA6";

uint32_t add_value(ir::Model& m, const std::string& name) {
  ir::ValueInfo v;
  v.name = m.intern(name);
  m.graphs[0].values.push_back(v);
  return static_cast<uint32_t>(m.graphs[0].values.size() - 1);
}

uint32_t add_weight(ir::Model& m, const std::string& name, std::vector<int64_t> dims) {
  ir::TensorRef t;
  t.name = m.intern(name);
  for (int64_t d : dims) t.shape.push_back(d);
  m.graphs[0].initializers.push_back(t);
  return add_value(m, name);
}

void add_int_attr(ir::Model& m, ir::Node& n, const std::string& name, int64_t i) {
  ir::Graph& g = m.graphs[0];
  if (n.attributes.count == 0) n.attributes.begin = static_cast<uint32_t>(g.attributes.size());
  ir::Attribute a;
  a.name = m.intern(name);
  a.value.kind = ir::AttrValue::Kind::Int;
  a.value.i = i;
  g.attributes.push_back(a);
  ++n.attributes.count;
}

// One Conv: input 0 comes from the graph, 1 and 2 are weights; two attributes.
ir::Model conv_model(const char* format = "ONNX") {
  ir::Model m;
  m.has_graph = true;
  m.format_name = m.intern(format);
  m.graphs.emplace_back();
  const uint32_t x = add_value(m, "data");
  const uint32_t w = add_weight(m, "features.0.weight", {64, 3, 7, 7});
  const uint32_t b = add_weight(m, "features.0.bias", {64});
  const uint32_t y = add_value(m, "out");
  ir::Graph& g = m.graphs[0];
  ir::Node n;
  n.op_type = m.intern("Conv");
  n.name = m.intern("conv0");
  n.inputs.begin = 0;
  n.inputs.count = 3;
  n.outputs.begin = 3;
  n.outputs.count = 1;
  for (uint32_t v : {x, w, b, y}) g.edge_refs.push_back(v);
  add_int_attr(m, n, "strides", 2);
  add_int_attr(m, n, "group", 1);
  g.values[y].producer = 0;
  g.nodes.push_back(n);
  g.graph_inputs.push_back(x);
  g.graph_outputs.push_back(y);
  return m;
}

NodeContent content_of(const ir::Model& m, NodeContentOptions o) {
  CollapseTree c;
  c.build(m, 0);
  return NodeContentBuilder(m, 0, c, o).build(c.display_nodes().at(0));
}

}  // namespace

TEST_CASE("NodeContent: the defaults show weights only, by documented input name") {
  const NodeContent c = content_of(conv_model(), {});
  CHECK(c.title == "Conv");
  CHECK(c.subtitle.empty());
  REQUIRE(c.rows.size() == 2);
  CHECK(c.rows[0].name == "W");
  CHECK(c.rows[0].value == "64" + kX + "3" + kX + "7" + kX + "7");
  CHECK(c.rows[0].initializer == 0);
  CHECK(c.rows[1].name == "B");
  CHECK(c.rows[1].value == "64");
  CHECK(c.rows[1].initializer == 1);
}

TEST_CASE("NodeContent: a format without known input order uses the tensor's own name") {
  const NodeContent c = content_of(conv_model("PyTorch"), {});
  REQUIRE(c.rows.size() == 2);
  CHECK(c.rows[0].name == "weight");
  CHECK(c.rows[1].name == "bias");
}

TEST_CASE("NodeContent: attributes and names are optional, attributes sorted by name") {
  NodeContentOptions o;
  o.weights = false;
  CHECK(content_of(conv_model(), o).lines() == 0);
  CHECK(content_of(conv_model(), o).height() == kNodeHeaderH);

  o.attributes = true;
  o.names = true;
  const NodeContent c = content_of(conv_model(), o);
  CHECK(c.subtitle == "conv0");
  REQUIRE(c.rows.size() == 2);
  CHECK(c.rows[0].name == "group");
  CHECK(c.rows[0].value == "= 1");
  CHECK(c.rows[1].name == "strides");
  CHECK(c.rows[1].value == "= 2");
  CHECK(c.lines() == 3);
  CHECK(c.height() == kNodeHeaderH + 2 * kNodeBodyPadY + 3 * kNodeRowH);
}

TEST_CASE("NodeContent: rows are capped, and the rest are counted") {
  ir::Model m = conv_model();
  for (int i = 0; i < 20; ++i)
    add_int_attr(m, m.graphs[0].nodes[0], "z" + std::to_string(i), i);
  NodeContentOptions o;
  o.attributes = true;
  const NodeContent c = content_of(m, o);  // 2 weights + 22 attributes
  REQUIRE(c.rows.size() == kMaxNodeRows + 1);
  CHECK(c.rows.back().name.empty());
  CHECK(c.rows.back().value == "+16 more");
}

TEST_CASE("NodeContent: out-of-range references do not crash") {
  ir::Model m = conv_model();
  m.graphs[0].nodes[0].inputs.count = 1000;
  m.graphs[0].nodes[0].attributes.count = 1000;
  CollapseTree c;
  NodeContentOptions o;
  o.attributes = true;
  DisplayNode d;
  d.ir_node = 0;
  CHECK(NodeContentBuilder(m, 0, c, o).build(d).title == "Conv");
  d.ir_node = 99;
  CHECK(NodeContentBuilder(m, 0, c, o).build(d).title == "node");
  CHECK(NodeContentBuilder(m, 7, c, o).build(d).title == "node");
}

TEST_CASE("NodeContent: text helpers") {
  SmallVec<int64_t, 6> s;
  CHECK(dims_string(s) == "scalar");
  s.push_back(-1);
  s.push_back(3);
  CHECK(dims_string(s) == "?" + kX + "3");

  CHECK(elide_middle("short", 10) == "short");
  CHECK(elide_middle("abcdefghijk", 7) == "abc" + kDots + "ijk");
  // Three 2-byte characters must never be cut in half.
  CHECK(elide_middle("\xC3\xA9\xC3\xA9\xC3\xA9\xC3\xA9", 3) == "\xC3\xA9" + kDots + "\xC3\xA9");

  CHECK(op_input_name("Conv", 1) == "W");
  CHECK(op_input_name("Conv", 9).empty());
  CHECK(op_input_name("NoSuchOp", 0).empty());

  ir::Model m;
  ir::AttrValue v;
  v.kind = ir::AttrValue::Kind::Ints;
  for (int i = 0; i < 100000; ++i) v.ints.push_back(i);
  CHECK(attr_value_string(m, v, 7) == "0, 1, 2" + kDots);
  v = {};
  v.kind = ir::AttrValue::Kind::String;
  v.s = m.intern("a\nb");
  CHECK(attr_value_string(m, v, 7) == "a b");
}

TEST_CASE("NodeContentOptions: bits round-trip every combination") {
  for (uint32_t b = 0; b < 8; ++b) CHECK(NodeContentOptions::from_bits(b).bits() == b);
  CHECK(NodeContentOptions{}.bits() == 1);  // weights on, attributes and names off
}

TEST_CASE("Layout cache: layouts for different node content do not mix") {
  const ir::Model m = conv_model();
  CollapseTree c;
  c.build(m, 0);
  // Unlikely values, so the test cannot collide with a real cached model.
  LayoutParams p;
  p.style = 5;
  LayoutResult l = compute_layout(m, 0, c, {}, p, nullptr);
  CHECK(l.style == 5);
  l.structure_hash = 0xFEEDFACE01020304ull;
  l.collapse_hash = 0x0BADF00D05060708ull;
  // The cache directory is the real one, so take the entry out again: a stray .nvl
  // also makes a fresh install look like an existing user.
  struct Remove {
    std::filesystem::path path;
    ~Remove() {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  } cleanup{std::filesystem::path(layout_cache_dir()) /
            (std::to_string(l.structure_hash) + "_" + std::to_string(l.collapse_hash) + "_5.nvl")};
  REQUIRE(store_cached_layout(l));
  CHECK(std::filesystem::exists(cleanup.path));
  const auto hit = load_cached_layout(l.structure_hash, l.collapse_hash, 5);
  REQUIRE(hit);
  CHECK((*hit).style == 5);
  CHECK((*hit).boxes.size() == l.boxes.size());
  CHECK_FALSE(load_cached_layout(l.structure_hash, l.collapse_hash, 1));
}
