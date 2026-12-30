// SPDX-License-Identifier: Apache-2.0
// engine/ViewFile.h — the `.netvis-view` file: a shareable, reproducible view state.
//
// #56 introduced the file (camera, two toggles, category mask, path endpoints,
// selection). #170 (`netvis --screenshot --view`) needs it to carry the WHOLE view
// state, so it grows to exactly the ViewSnapshot field set (#106) plus the heatmap
// metric and scale. The envelope does not change: `"kind": "netvis-view"`,
// `"version": 1`. Every addition is an OPTIONAL key, so:
//   * old readers ignore keys they do not know (forward compatibility);
//   * this reader treats an absent key as "keep the live value" (the #56 contract),
//     so a file written by an older NetVis loads exactly as before.
//
// This is a pure core module (no ImGui, no GL): parsing, serialising, and the
// "which parts of this file apply to this model?" overlay are all unit-tested.
// The GUI-side applier (view/ViewFileApply.h) only moves the result into ViewState.
//
// HOSTILE INPUT. A view file is user-supplied JSON, so the reader follows the same
// rules as every parser here: bounded size (checked before reading), bounded
// nesting (pre-scanned before nlohmann::parse, which is recursive), bounded string
// and array lengths, exact integer ranges (no truncating get<int32_t>), finite
// floats, and no exception crossing the module boundary. Structural problems are
// ERRORS (nothing applies); a single bad VALUE is a WARNING (that key keeps its
// live value, the rest apply), so one stale key never costs a user their file.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/HeatmapGradient.h"
#include "engine/ViewSnapshot.h"

namespace netvis {

// --- Limits (D4) ---------------------------------------------------------------
inline constexpr uint64_t kMaxViewFileBytes = 4ull * 1024 * 1024;  // checked before reading
inline constexpr int kMaxViewFileDepth = 8;                        // brace/bracket nesting
inline constexpr size_t kMaxViewFileString = 4096;                 // model, search_query, ...
inline constexpr size_t kMaxViewFileGroups = 1048576;              // `expanded` entries
inline constexpr size_t kMaxViewFilePinned = 4096;                 // `pinned` entries
// The char buffers the filter boxes edit through (including the NUL), in
// view/PropertiesPanel.cpp, view/SearchBar.cpp and view/TensorTable.cpp. A filter
// the file restores must fit its box, or the box would show (and, on the first
// keystroke, silently cut) a different string from the one that is filtering. The
// reader trims longer ones to fit and says so.
inline constexpr size_t kAttrFilterUiBytes = 64;
inline constexpr size_t kSearchQueryUiBytes = 256;
inline constexpr size_t kTableFilterUiBytes = 256;
// Same bounds as view/Camera.cpp's kMinZoom/kMaxZoom (the camera clamps to these
// on every interaction, so a file may not ask for more).
inline constexpr float kViewFileMinZoom = 0.02f;
inline constexpr float kViewFileMaxZoom = 4.0f;

/// Collapse every group / expand every group. Model-independent, unlike `expanded`,
/// which is a bitset over THIS model's groups.
enum class CollapseShorthand : uint8_t { All, None };

/// Every field is optional: absent means "keep the live value". `model` is the
/// exception only because "" already means "no model recorded".
struct ViewFile {
  std::string model;                                   // "" when absent
  // The directory the file was read from (read_view_file), "" when it came from
  // bytes. Not part of the format: a RELATIVE `model` is also tried against it, so a
  // view file committed beside its model, or saved on another machine, still finds it.
  std::string source_dir;
  std::optional<uint32_t> graph;                       // model-specific (subgraph dive)

  // cam.* — each key independent, as in v1.
  std::optional<float> pan_x, pan_y, zoom;

  // Model-agnostic toggles.
  std::optional<bool> hide_const_edges, show_layer_bands, show_critical_path, cost_heatmap,
      show_search_results, diff_panel_open, heatmap_log_scale, follow_preds, follow_succs,
      filter_active;
  std::optional<int> edge_routing;                     // 0 Bezier, 1 Orthogonal, 2 Straight
  std::optional<HeatmapMetric> heatmap_metric;
  std::optional<uint32_t> category_mask, nav_hops;     // nav_hops UINT32_MAX = unlimited
  std::optional<uint8_t> nav_mode;                     // 0 None, 1 Highlight, 2 Focus
  std::optional<std::string> search_query, attr_filter, table_filter;

  // Collapse: a model-agnostic shorthand and/or a model-specific bitset.
  std::optional<CollapseShorthand> collapse;
  std::optional<std::vector<bool>> expanded;           // one per CollapseTree group; true = expanded

  // Model-specific (IR indices): only meaningful for the model the file was saved for.
  std::optional<int32_t> selected_ir_node, selected_value, path_a, path_b;
  std::optional<std::vector<uint32_t>> pinned;

  bool has_camera() const { return pan_x || pan_y || zoom; }

  // True if any key whose meaning depends on THE model is present.
  bool has_model_specific() const {
    return graph || expanded || selected_ir_node || selected_value || path_a || path_b ||
           pinned;
  }
};

/// Why a view file could not be loaded, or None.
enum class ViewFileErrorKind : uint8_t {
  None = 0,
  Io,            // missing / unreadable / short read
  TooLarge,      // > kMaxViewFileBytes (never read)
  TooDeep,       // nesting > kMaxViewFileDepth
  NotJson,       // syntax error; the message carries the byte offset
  NotAViewFile,  // valid JSON, but not an object with "kind": "netvis-view"
  NewerVersion,  // "version" > 1
  Invalid,       // bad "version", or a string/array over its limit
};

/// The result of a load: the accepted fields, warnings, and any error.
struct ViewFileLoad {
  ViewFile file;
  std::vector<std::string> warnings;     // ignored keys; human readable
  ViewFileErrorKind error_kind = ViewFileErrorKind::None;
  std::string error;                     // set iff error_kind != None
  bool ok() const { return error_kind == ViewFileErrorKind::None; }
};

/// Parse a view file's bytes. Never throws. All-or-nothing on structure, key-by-key
/// on values: a bad structure applies nothing, a bad value keeps its live value.
ViewFileLoad parse_view_file(std::string_view bytes);

/// Read `path` and parse it. The size is checked with file_size() BEFORE any byte is
/// read, so a hostile 40 GB "view file" costs nothing.
ViewFileLoad read_view_file(const std::string& path);

/// Deterministic JSON for every PRESENT field, keys sorted. Uses the `replace` UTF-8
/// handler so a model path that is not valid UTF-8 cannot make a save throw. Falls back
/// to compact form; the caller must still check size() <= kMaxViewFileBytes.
std::string serialize_view_file(const ViewFile& f);

/// The view file that reproduces `s`; sets every field except `collapse`. Anything the
/// reader would reject as over-limit is left out and, when `dropped` is given, named
/// there.
ViewFile view_file_from_snapshot(const ViewSnapshot& s, const std::string& model_path,
                                 uint32_t graph, HeatmapMetric heatmap_metric,
                                 bool heatmap_log_scale,
                                 std::vector<std::string>* dropped = nullptr);

/// The "model" string to record: relative to the view file's directory when the model
/// sits inside it (so the pair can be committed together), otherwise unchanged. Lexical
/// only: nothing is resolved through links.
std::string model_path_for_view_file(const std::string& model_path,
                                     const std::string& view_file_path);

/// Whether `saved` names the same model as `live`: false if either is empty, else a
/// weak-canonical comparison (falling back to string equality). A relative `saved` is
/// tried against the working directory and against `view_dir`.
bool same_model_path(const std::string& saved, const std::string& live,
                     const std::string& view_dir = std::string());

// --- Overlay: which parts of the file apply to THIS model? ----------------------

/// The collapse configuration the overlay decided on, plus why.
struct CollapsePlan {
  std::vector<bool> expanded;           // one per live group; true = expanded
  std::vector<std::string> notes;
};

/// The collapse configuration the file asks for. A same-model `expanded` bitset wins
/// when its size matches the live group count; otherwise `collapse` (All/None) applies;
/// otherwise the live state. Every fall-through adds a note.
CollapsePlan plan_collapse(const ViewFile& f, const std::vector<bool>& live_expanded,
                           bool same_model);

/// The snapshot after the file was overlaid, plus what was skipped.
struct ViewOverlayResult {
  ViewSnapshot snapshot;
  std::vector<std::string> notes;
};

/// Overlay `f` onto `base` (the capture_view() of the live state); pure. Model-agnostic
/// fields overwrite, zoom clamped. Model-specific indices apply only when `same_model`
/// and in range — never clamped to a nearby node — and an out-of-range one adds a note.
ViewOverlayResult overlay_view_file(const ViewFile& f, const ViewSnapshot& base,
                                    bool same_model, uint32_t node_count,
                                    uint32_t value_count);

// --- What the user is told after File > Load View State -------------------------

/// How much of the file applied (drives the toast text).
enum class ViewApplyOutcome : uint8_t {
  Full,        // same model: everything that was in range applied
  OtherModel,  // another model: the model-independent settings applied
  NoModel,     // nothing loaded yet: the model-independent settings applied
  Failed,      // the model-specific half was refused (the model or graph moved under it)
};

/// One toast to show after a load.
struct ViewLoadToast {
  std::string text;
  bool is_error = false;
};

/// At most this many ignored-setting notes get their own toast; the rest are summarised.
inline constexpr size_t kViewLoadMaxNoteToasts = 3;

/// The toast text for an outcome; a static, never-null string.
const char* view_file_outcome_text(ViewApplyOutcome o);

/// The toasts for a finished load, in display order. A load that dropped settings must
/// not read as a clean success: the first toast says how many, then the notes (capped).
std::vector<ViewLoadToast> view_load_toasts(ViewApplyOutcome o,
                                            const std::vector<std::string>& notes);

}  // namespace netvis
