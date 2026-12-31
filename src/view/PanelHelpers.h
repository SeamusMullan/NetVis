// SPDX-License-Identifier: Apache-2.0
// view/PanelHelpers.h — module-PRIVATE helpers shared by the ImGui panels.
//
// Nothing OUTSIDE view/ includes this. It exists so PropertiesPanel /
// WeightInspector / TensorTable / SearchBar / StatusBar can share small
// formatting utilities (shape/dtype/byte strings, graph-edge resolution)
// without each re-deriving them. All functions are main-thread-only (ImGui is
// single threaded) and touch only already-published, immutable ir::Model data.
//
// COPYABLE PANEL TEXT (#152). Every string a panel shows used to be an
// ImGui::Text, which produces no selection and no clipboard: a user wanting a
// 90-character transformer weight name had to retype it by eye. The one idiom
// now used at every call site is "ordinary text until double-clicked", where the
// single label becomes a read-only, auto-selecting InputText. An always-live
// InputText was rejected because it raises io.WantCaptureKeyboard and would kill
// every app hotkey the moment a label took focus. Selectable + clipboard was
// rejected because it copies only the whole string, shows no selection, and eats
// the single click the panels bind to jump-to-node. The box is drawn with zero
// frame padding so activating a label does not resize its row.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "imgui.h"

#include "core/SmallVec.h"
#include "engine/CollapseTree.h"
#include "engine/Layout.h"
#include "ir/IR.h"

namespace netvis {
/// Module-private helpers used by the view panels.
namespace panel_detail {

/// ImGui::Begin for a main view (graph, tensors, welcome): square corners, and no tab while
/// it has its dock place to itself, since the model tabs already name it.
bool begin_main_view(const char* name, ImGuiWindowFlags flags = 0);

/// A section heading: semibold, then a hairline to the panel's edge.
void heading(const char* text);
/// The font heading() uses; set once when the fonts are loaded.
void set_heading_font(ImFont* font);

/// Shapes in the IR are SmallVec<int64_t, 6> (spec §3.2).
using Shape = SmallVec<int64_t, 6>;

/// Format a shape as "[a, b, c]" (dynamic dim -1 shown as "?"), "[]" if empty.
std::string shape_string(const Shape& shape);

/// Human byte size, e.g. "3.5 MB". Always 64-bit input.
std::string human_bytes(uint64_t bytes);

/// Case-insensitive ASCII substring test (locale-free; model/attr names are ASCII
/// identifiers). Empty needle matches everything. Shared by the tensor-table
/// filter (§8.6) and the attribute-inspector filter (#60).
bool icontains(std::string_view hay, std::string_view needle);

/// Grouping-separator decimal for large counts, e.g. "12,345,678".
std::string grouped_count(int64_t n);

/// Resolve a Node input/output slot Range at index `slot` to the value index it
/// points at (edge_refs indirection, spec §3.2). Returns UINT32_MAX if OOB.
uint32_t resolve_edge_value(const ir::Graph& g, const ir::Range& r, uint32_t slot);

/// Find the display-node index (into collapse.display_nodes()) whose leaf ir_node
/// == `ir_node`, or, if that node is hidden inside a collapsed group, the display
/// node for that group. Returns -1 if not currently displayed.
int32_t display_index_for_node(const CollapseTree& collapse, uint32_t ir_node);

/// The display index of the graph input or output box for a value, or -1 if it has none.
int32_t display_index_for_io(const CollapseTree& collapse, uint32_t value_index);

/// The key an attribute filter is tied to: "typed against THIS node of THIS graph".
/// PropertiesPanel clears ViewState::attr_filter whenever the node it draws no longer
/// has this key; whoever restores a filter together with a selection (a loaded view
/// file) sets ViewState::attr_filter_key to the key of the node it selected.
inline uint64_t attr_filter_key(uint32_t graph, uint32_t ir_node) {
  return (static_cast<uint64_t>(graph) << 32) | static_cast<uint64_t>(ir_node);
}

/// World-space center of the layout box for `display_id`, or {0,0} if the id is
/// out of range / no layout. Hoisted here (was private to SearchBar.cpp) so
/// search, navigation jump-to, and the diff panel can share one fly-to helper.
/// `layout` may be null (returns {0,0}). Defined in PanelHelpers.cpp.
struct BoxCenter { float x = 0.0f; float y = 0.0f; };
/// World-space center of a display node's layout box.
BoxCenter box_center_for_display(const LayoutResult* layout, int32_t display_id);

/// #57 (v0.8.2): serialize one leaf node to a JSON string — op_type, name,
/// attributes (typed), and input/output value shapes+dtypes. Structural only (no
/// payload bytes; a Tensor attribute is emitted as its dtype+shape, not values).
/// Hand-built (no nlohmann in the view hot-path headers); values are JSON-escaped.
/// `gi` is the graph index the node lives in; returns "{}" if indices are OOB.
std::string node_to_json(const ir::Model& model, const ir::Graph& g,
                         const ir::Node& node);

/// --- Copyable panel text (#152) ---------------------------------------------
///
/// Ordinary text until double-clicked, then a read-only auto-selecting input
/// that keeps the row's size. Main-thread only; `id` must be unique within the
/// current ImGui ID stack. The file header explains the two rejected recipes.
void copyable_text(const char* id, std::string_view text);
/// Copyable text drawn in the disabled text color.
void copyable_text_disabled(const char* id, std::string_view text);
/// Copyable text drawn in `color`.
void copyable_text_colored(const char* id, const ImVec4& color, std::string_view text);
/// printf-style copyable text; the format's arguments follow.
void copyable_text_fmt(const char* id, const char* fmt, ...) IM_FMTARGS(2);
/// printf-style copyable text drawn in the disabled text color.
void copyable_text_disabled_fmt(const char* id, const char* fmt, ...) IM_FMTARGS(2);

}  // namespace panel_detail
}  // namespace netvis
