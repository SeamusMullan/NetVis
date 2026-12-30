// SPDX-License-Identifier: Apache-2.0
// view/App.h — application shell + shared view state (FROZEN view contract).
//
// DECISION (spec §8): the view is the only layer that touches ImGui. It talks to
// the engine solely through ModelSession. All panels share one mutable
// ViewState (camera, selection, search, inspector) owned by App; each panel is a
// free function draw_*(App&) in its own translation unit so panels are authored
// independently. App owns the GLFW window, the JobSystem, and the ModelSession,
// and drives the once-per-frame session.update() (spec §4).
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "imgui.h"

#include "core/JobSystem.h"
#include "engine/DiffLoader.h"
#include "engine/HeatmapGradient.h"
#include "engine/ModelSession.h"
#include "engine/plugin/PluginPrefs.h"   // #11: PluginEnableSet, PluginKind
#include "engine/OpCategory.h"
// Included, not forward-declared: ViewState holds a unique_ptr<ViewHistory>,
// so EVERY translation unit that destroys a ViewState needs the complete type.
// Forward-declaring it makes each such TU fail with an incomplete-type error at
// ~unique_ptr, which is a confusing way to learn about a dependency. This
// header is ImGui-free and cheap (it lives in netvis_core precisely so the
// tests can link it), so including it costs nothing.
#include "engine/ViewSnapshot.h"
#include "view/CanvasInput.h"    // #158: WheelMode + the single kMinZoom/kMaxZoom (ImGui-free)
#include "view/CategoryStyle.h"   // #104: accessible palette + non-colour cue
#include "view/FileDialog.h"   // non-blocking native chooser
#include "engine/TensorStats.h"
#include "ir/IR.h"

/// Opaque GLFW window type; defined by GLFW, never by NetVis.
struct GLFWwindow;

namespace netvis {

/// Forward-declared: defined in view/GraphNav.h, created lazily by ensure_nav().
struct GraphNavState;

/// Forward-declared so App.h stays light; defined in engine/ScreenshotCli.h,
/// engine/ViewFile.h and view/ViewFileApply.h. App.cpp includes the last so ~Tab
/// sees a complete type.
struct ScreenshotOptions;
struct ViewFile;
struct ViewFileApplier;

/// Static cost/analyzer report (engine/CostModel.h); rebuilt lazily by ensure_cost().
struct CostReport;

/// World<->screen transform for the graph canvas: screen = world*zoom + pan.
struct Camera {
  ImVec2 pan{0, 0};   // screen-space offset, in pixels
  float zoom = 1.0f;  // 1.0 is 100%
};

/// Async tensor decode backing the weight inspector. Owned by App; filled by a
/// TensorDecodeJob completion on the main thread.
struct PendingDecode {
  ir::TensorRef tensor;
  bool active = false;   // inspector open for this tensor
  bool in_flight = false;
  bool done = false;
  bool ok = false;
  TensorStats stats;
  std::string error;
  uint64_t token = 0;    // guards against stale completions

  // --- v0.9.1b additions (APPEND-ONLY) ---------------------------------------
  // #50: the SAME-NAMED tensor decoded out of the active comparison model, for
  // the side-by-side view. Independent of the A-side above: the compare is
  // opt-in, so these stay inert until the user asks, and a missing/failed B side
  // never disturbs the A-side stats that are already on screen.
  //
  // Guarded by its own token because the two decodes are separate jobs that can
  // complete out of order, and because the comparison model can be swapped or
  // removed (#36) while a B-side decode is in flight — a stale completion must
  // not paint numbers from a model that is no longer loaded.
  bool cmp_requested = false;   // user asked for the cross-model compare
  bool cmp_in_flight = false;
  bool cmp_done = false;
  bool cmp_ok = false;
  TensorStats cmp_stats;
  std::string cmp_error;        // non-empty explains why the B side is absent
  std::string cmp_label;        // which comparison it came from (its basename)
  uint64_t cmp_token = 0;
  // Which DiffLoader slot the B side was decoded from, so the panel can detect
  // that the active comparison changed underneath it.
  size_t cmp_slot = 0;

  // #49: the single-block dequant preview for `tensor`. view-only; never
  // exported, never cached to disk, never handed to a plugin.
  bool quant_requested = false;
  bool quant_in_flight = false;
  bool quant_done = false;
  QuantBlockPreview quant;
  std::string quant_error;      // transport/mapping failure (vs quant.unavailable_reason)
  uint32_t quant_block = 0;     // which block index the user is looking at
  uint64_t quant_token = 0;
};

/// A transient toast (errors / notices).
struct Toast {
  std::string text;
  float ttl = 5.0f;  // seconds remaining
  bool is_error = false;
};

/// All shared, main-thread-only mutable UI state.
struct ViewState {
  Camera cam;

  // Selection is by display-node index into session.collapse().display_nodes().
  int32_t selected_display = -1;
  int32_t hovered_display = -1;
  int32_t selected_value = -1;   // an edge/value selected via properties jump

  // Search overlay (Ctrl+F).
  bool search_open = false;
  std::string search_query;
  int search_active_result = 0;

  // Camera animation (smooth fly-to on search/jump, spec §8.4).
  bool animating = false;
  ImVec2 anim_from_pan, anim_to_pan;
  float anim_from_zoom = 1, anim_to_zoom = 1;
  float anim_t = 0;

  // Tensor-table mode (spec §8.6).
  std::string table_filter;
  int table_sort_col = 0;        // 0=name,1=dtype,2=shape,3=params,4=bytes,5=offset
  bool table_sort_asc = true;
  int64_t table_selected_row = -1;
  int32_t table_selected_graph = -1;  // which graph/flat the row is in

  bool dark_theme = true;
  bool show_minimap = true;
  bool request_fit = false;      // set to trigger a fit-to-graph next frame
  bool show_plugins = false;     // v0.6.0 #11: the Plugins management window

  // --- v0.2.0 additions (append-only; see CONTRACTS.md: view/ is not frozen) --
  // Layout readability: hide constant/initializer input edges in the canvas and
  // show a "+N" badge on consumers instead. Pure view toggle, no re-layout.
  bool hide_const_edges = false;

  // Graph navigation: highlight/focus/filter state + derived display-space masks.
  // Held by pointer (forward-declared) so App.h needn't include GraphNav.h; the
  // instance is created lazily by ensure_nav(). App.cpp MUST include GraphNav.h
  // so the unique_ptr's deleter sees the complete type at ~App().
  std::unique_ptr<GraphNavState> nav;

  // Model diff: panel-open flag. The comparison model + diff live in DiffLoader
  // (App-owned engine object); this is just the panel's visibility toggle.
  bool diff_panel_open = false;

  // --- v0.3.0 additions (append-only) ----------------------------------------
  // Static cost/analyzer report for the current graph. Held by pointer
  // (forward-declared CostReport) and rebuilt lazily by ensure_cost(); null until
  // a model is loaded. cost_key_* record what `cost` was built for, so
  // ensure_cost() knows when to recompute (generation/graph/collapse changed).
  std::unique_ptr<CostReport> cost;
  uint64_t cost_key_generation = UINT64_MAX;
  uint32_t cost_key_graph = UINT32_MAX;
  uint64_t cost_key_collapse = 0;
  // Shape-enrichment epoch the cached report was built for. ONNX shape inference
  // mutates ValueInfo shapes in place AFTER the model is published (same
  // model/generation), so without this the report is built pre-inference (all
  // FLOPs unknown, peak=0) and served forever. See ModelSession::enrich_generation().
  uint64_t cost_key_enrich = UINT64_MAX;

  // Cost-heatmap overlay toggle: when true, GraphCanvas tints nodes by log(FLOPs)
  // via cost_tint_for_display (mutually exclusive with diff tint at the call site
  // — diff wins if both active).
  bool cost_heatmap = false;

  // --- v0.3.2 additions (append-only) ----------------------------------------
  // Heatmap gradient (preset or custom stops + reverse) and scale. Persisted to
  // view_prefs.json across sessions. Defaults to Viridis / log scale.
  HeatmapGradient heatmap_gradient;
  bool heatmap_log_scale = true;  // false => linear FLOPs normalization

  // Cached heatmap value range for the SELECTED metric, recomputed once per frame
  // in ensure_cost() (not per visible node — cost_tint_for_display and the legend
  // both read this). The valid flag is cleared when there is no cost report or no
  // display node yields a known non-zero metric value.
  // Type is engine/CostPanel's HeatmapRange; forward use only via the fields below
  // to keep App.h free of that include — stored as plain scalars. Held as double
  // (v0.4.0) so arithmetic-intensity (a fractional FLOP/byte) is representable.
  bool heatmap_range_valid = false;
  double heatmap_range_min = 0.0;
  double heatmap_range_max = 0.0;

  // --- v0.4.0 additions (append-only) ----------------------------------------
  // Which scalar the cost heatmap tints by (FLOPs / Params / Act bytes / Arith
  // intensity). Persisted to view_prefs.json under key "heatmap_metric"; a missing
  // key loads as Flops (backward compatible with pre-0.4.0 pref files). Enum lives
  // in engine/HeatmapGradient.h, already included by this header.
  HeatmapMetric heatmap_metric = HeatmapMetric::Flops;

  // --- v0.8.0 additions (append-only) ----------------------------------------
  // #60: Properties-panel attribute-name filter. Per-tab (lives here rather than
  // as a panel-local static) so switching tabs never carries a stale filter onto
  // another model's node. Cleared by draw_attributes when the selected node
  // changes; attr_filter_key records what node the text was typed against.
  std::string attr_filter;
  uint64_t attr_filter_key = UINT64_MAX;

  // --- v0.8.1 additions (append-only) ----------------------------------------
  // #20: draw faint per-Sugiyama-layer bands in the canvas (depth ruler). Pure
  // view toggle over NodeBox::layer; persisted in view_prefs.json.
  bool show_layer_bands = false;
  // #18: show a shape/dtype tooltip when hovering an edge (no click). Persisted.
  bool edge_tooltips = true;

  // What node boxes show below the op type (see engine/NodeContent.h). Persisted;
  // the defaults are Netron's.
  bool node_weights = true;
  bool node_attributes = false;
  bool node_names = false;

  // --- v0.8.2 additions (append-only) ----------------------------------------
  // #53: persistent search-results panel visibility (dockable; distinct from the
  // transient Ctrl+F overlay). Its query is shared with the overlay via
  // search_query, so typing in either updates both. Toggled from the View menu.
  bool show_search_results = false;

  // --- v0.9.0 additions (append-only) ----------------------------------------
  // #22: edge routing style. Bezier (default) uses the layout's control points;
  // Orthogonal draws right-angle (Manhattan) segments; Straight is a direct line.
  // Pure view choice over the same EdgeCurve endpoints — no re-layout. Persisted.
  // 0=Bezier, 1=Orthogonal, 2=Straight (plain int for the frozen-header/prefs).
  int edge_routing = 0;

  // #14: highlight the critical path (heaviest cumulative-FLOP chain source→sink).
  // View toggle; the path is computed from the cost report + graph adjacency and
  // cached (see GraphCanvas). Not persisted (a transient analysis overlay).
  bool show_critical_path = false;

  // --- v0.8.3 additions (append-only) ----------------------------------------
  // #4/#30: roofline machine-balance. When custom_ridge > 0 the analyzer uses it
  // as the ridge FLOP/byte instead of the selected built-in preset; 0 => use the
  // preset. machine_profiles are user-named (name, ridge) HW profiles, persisted
  // to view_prefs.json, that populate the machine-balance selector. Global (not
  // per-tab) conceptually, but ViewState is per-tab so the active tab's copy is
  // what save_prefs persists — acceptable (a single-user preference).
  double custom_ridge = 0.0;
  std::vector<std::pair<std::string, double>> machine_profiles;

  // --- v0.9.1b additions (APPEND-ONLY) ---------------------------------------
  // #34: the per-tensor weight-stat diff table in DiffPanel. The MATCH LIST
  // itself is free to rebuild (names/shapes only, no payload), but the per-row
  // STATS are not — each row costs two full tensor decodes — so rows are decoded
  // strictly on demand and the results are kept here, keyed by row.
  //
  // The cache key is (primary model ptr, comparison model ptr, DiffLoader slot).
  // Pointer identity is the right key for the same reason the #62 tint guard uses
  // it: per-tab sessions make generation counters collide, and a reopened model
  // can land on the same generation with entirely different content.
  std::string tensor_diff_filter;
  int32_t tensor_diff_selected = -1;   // row index into the cached match list
  bool tensor_diff_open = false;       // section expanded (drives lazy rebuild)

  // #50: the inspector's cross-model compare toggle. Sticky across tensor
  // selections so a user walking a quant ladder does not re-enable it per tensor.
  bool inspector_compare = false;

  // #49: the inspector's dequant-preview toggle. Off by default — the preview is
  // opt-in by contract, not merely by convention.
  bool inspector_quant_preview = false;

  // --- v0.9.4 additions (APPEND-ONLY) ---------------------------------------
  // #102: the unified Preferences window. Not persisted — a settings window that
  // reopens itself on every launch is a nuisance, not a restored preference.
  bool show_preferences = false;

  // #105: the shortcut reference. Also not persisted, same reasoning.
  bool show_shortcuts = false;

  // The About window (credit, version, build provenance, contact). Reached from
  // the credit in the status bar and from Help > About. Not persisted, same
  // reasoning as the two above.
  bool show_about = false;

  // #104 accessibility. Both PERSISTED (they are exactly the kind of setting a
  // user sets once and expects to survive a restart — unlike the two above).
  //
  // accessible_palette swaps BOTH the category colours and the non-colour border
  // cue together; they are one encoding, not two toggles (see CategoryStyle.h —
  // fifteen categories cannot be separated by hue alone).
  bool accessible_palette = false;
  // UI scale for fonts and spacing. Clamped on load and on edit: a persisted 0 or
  // a negative would render an unusable window with no way to reach the setting
  // that caused it.
  float ui_scale = 1.0f;

  // #103: reopen last session's tabs + camera on launch. Opt-in and OFF by
  // default — silently reopening several multi-GB models would turn a deliberate
  // action into an unasked-for startup cost.
  bool restore_session = false;

  // #106: bounded undo/redo over view state. Held by pointer for the same reason
  // `nav` and `cost` are — ViewState is copied around and a history is large.
  // Per-tab, because a tab is the unit a user thinks of as "this view".
  std::unique_ptr<ViewHistory> history;
  // What the ring's entries were captured against. IR node indices and
  // CollapseTree group indices are both assigned per build, so an entry is only
  // applicable within one (generation, graph) — when either moves, the ring is
  // dropped rather than left offering steps that would be refused.
  uint64_t history_owner_generation = UINT64_MAX;
  uint32_t history_owner_graph = UINT32_MAX;
  // Set when a change is applied BY an undo/redo, so the frame that applies it
  // does not immediately record the result as a new history entry (which would
  // make redo unreachable after a single undo).
  bool suppress_history = false;

  // --- #158 additions (APPEND-ONLY) ------------------------------------------
  // What a plain scroll does on the canvas: pan (Netron's default) or zoom (every
  // release before #158). PERSISTED as a user preference ("wheel_mode" in
  // view_prefs.json) and mirrored into every tab by save_prefs (#151), like the
  // other persisted settings above.
  WheelMode wheel_mode = WheelMode::Pan;

  // Transient canvas requests, set by the keyboard, the View menu or the command
  // palette and consumed (and cleared) by draw_graph_canvas on the next frame —
  // the same pattern as request_fit, and for the same reason: only the canvas
  // knows its own size, and so where the centre of the view is. NOT persisted and
  // not part of a ViewSnapshot.
  int request_zoom_steps = 0;         // +n = n Shift+Up steps, -n = n Shift+Down
  bool request_actual_size = false;   // zoom to 100% about the canvas centre
  float request_pan_x = 0.0f;         // screen px, added to cam.pan
  float request_pan_y = 0.0f;
  bool request_home = false;          // go to the opening view (Home key)

  // --- Opening view ----------------------------------------------------------
  // Which (generation, graph) the camera was last placed for. The canvas places it
  // when the live layout is for another one; each subgraph keeps its own camera so
  // going back lands where the user left.
  uint64_t opened_generation = UINT64_MAX;
  uint32_t opened_graph = UINT32_MAX;
  std::unordered_map<uint32_t, Camera> graph_cams;
  // A camera restored from the last session, which the first placement must keep.
  bool camera_restored = false;
  // The pose the last placement chose and the canvas size it was for. While the
  // camera still equals it, a resize places the camera again.
  bool home_valid = false;
  // Keeping the view steady across a re-layout: the node to hold, where it was on the
  // canvas, and the layout it was measured in (compared, never dereferenced).
  int32_t held_display = -1;
  const void* held_from = nullptr;
  ImVec2 held_screen;
  ImVec2 canvas_size;  // last frame's, for code that runs outside the canvas
  Camera home_cam;
  ImVec2 home_canvas;
};

/// Text sizes inside a node box at 100% zoom; the layout measures with the same ones.
inline constexpr float kNodeTitlePx = 15.0f;
inline constexpr float kNodeRowPx = 12.0f;

/// Pre-baked font sizes for LOD text: below a threshold the canvas switches to
/// no-text rather than drawing illegible glyphs.
struct Fonts {
  ImFont* body = nullptr;    // default UI
  ImFont* small = nullptr;   // node subtitle
  ImFont* bold = nullptr;    // node op_type / headers
};

/// One open model = one Tab (#62). Each tab owns its own JobSystem: the generation
/// counter is per-pool, so a slow parse in one tab cannot cross-cancel another's
/// jobs. jobs is declared before session so the pool outlives it.
struct Tab {
  std::unique_ptr<JobSystem> jobs;
  std::unique_ptr<ModelSession> session;
  ViewState view;
  PendingDecode decode;
  std::string title;   // basename shown on the tab; "(empty)" until a file opens
  // #170: a view-state file being applied in phases (File > Load View State).
  // Non-null only while it waits for the tab's pool to go idle; stepped once per
  // frame by App::step_pending_views(). ~Tab is out-of-line (App.cpp) so the
  // unique_ptr's deleter sees the complete type.
  std::unique_ptr<ViewFileApplier> pending_view;

  Tab();
  ~Tab();  // shuts the pool down before the session dies
  Tab(const Tab&) = delete;
  Tab& operator=(const Tab&) = delete;
};

/// Owns the window, the job systems and the open tabs. The only layer that touches
/// ImGui; drives one session.update() per frame and routes panels to the active tab.
class App {
 public:
  App();  // the window is created by init()
  ~App();

  App(const App&) = delete;
  App& operator=(const App&) = delete;

  /// Initialize window + GL + ImGui. `initial_path` may be empty (opened later via
  /// dialog or drop). False on failure.
  bool init(const std::string& initial_path);

  /// Run the main loop until the window closes; returns the process exit code.
  int run();

  /// `netvis --screenshot`: load opt.model_path in a hidden window, render one frame
  /// offscreen and write a PNG. Owns the window lifecycle; do not call init() first.
  /// Returns a ScreenshotExit code; `view` is an optional parsed view file.
  int run_screenshot(const ScreenshotOptions& opt, const ViewFile* view);

  /// True while a --canvas-only capture draws only the graph canvas.
  bool canvas_only() const { return capture_.active && capture_.canvas_only; }

  /// True for the whole of a `--screenshot` run (full-window or canvas-only).
  bool capturing() const { return capture_.active; }

  /// Open a model file (dialog / drop / CLI); delegates to ModelSession.
  void open_file(const std::string& path);

  /// Kick an async decode for the weight inspector.
  void inspect_tensor(const ir::TensorRef& t);

  /// Decode the same-named tensor from the active comparison model into the cmp_*
  /// side of the tab's PendingDecode. No-op unless the inspector holds a tensor and
  /// that slot is Ready; a missing name completes at once with cmp_ok=false and an
  /// honest cmp_error rather than leaving the panel spinning.
  void inspect_tensor_comparison();

  /// Decode one quant block of the inspector's tensor. Opt-in: only from an explicit
  /// user action, never from inspect_tensor(); `block_index` selects the block.
  void preview_tensor_quant_block(uint32_t block_index);

  /// Show a transient toast; `is_error` styles it as an error.
  void add_toast(const std::string& text, bool is_error);

  // --- v0.9.4 -------------------------------------------------------------
  /// Record the active tab's view state as an undo target, unless a restore is in
  /// flight. Called once per frame after input; an unchanged snapshot is dropped.
  void record_view_history();
  /// Apply one undo step; a no-op when there is none or it does not match the live
  /// model/graph.
  void undo_view();
  /// Apply one redo step; a no-op when there is none.
  void redo_view();

  /// Capture the whole window's tabs. A no-op when ViewState::restore_session is
  /// off, so disabling the pref also stops it being written.
  void save_session_now();
  /// Reopen what was remembered; returns how many entries no longer resolve.
  size_t restore_last_session();

  /// The live category style under ViewState::accessible_palette. Panels must use
  /// this rather than category_color() so legend, canvas and minimap agree.
  CategoryStyle category_style_for(OpCategory c) const;

  /// Re-apply the ImGui style after a UI-scale edit; a no-op when the scale is
  /// unchanged.
  void apply_ui_scale();

  /// Accessors used by panel free functions — all redirect to the ACTIVE tab (#62).
  ModelSession& session() { return *tabs_[active_tab_]->session; }
  JobSystem& jobs() { return *tabs_[active_tab_]->jobs; }
  /// Comparison-model loader for diff mode. Backed by its own JobSystem (diff_jobs_)
  /// so its generation counter never cross-cancels the session's parse/layout jobs;
  /// shared across tabs (one diff at a time, against the active tab's model).
  DiffLoader& diff_loader() { return *diff_loader_; }
  ViewState& view() { return tabs_[active_tab_]->view; }
  PendingDecode& decode() { return tabs_[active_tab_]->decode; }

  // --- v0.8.0 (#62) multi-model tabs -----------------------------------------
  /// Number of open tabs; always at least one (an empty tab exists at startup).
  size_t tab_count() const { return tabs_.size(); }
  size_t active_tab() const { return active_tab_; }
  const std::string& tab_title(size_t i) const { return tabs_[i]->title; }
  /// Switch the active tab without reloading; each tab keeps its loaded state.
  void switch_tab(size_t i);
  /// Open a new empty tab and make it active.
  void new_tab();
  /// Close tab `i`; closing the last tab opens a fresh empty one.
  void close_tab(size_t i);

  // --- v0.8.0 (#59) command palette ------------------------------------------
  /// App-global (not per-tab) open flag for the Ctrl+P command palette.
  bool& command_palette_open() { return command_palette_open_; }
  /// Flip one of ViewState's node_* fields, keep the view steady, and persist it.
  void toggle_node_content(bool ViewState::*field);
  /// Call before a change that moves every node; see ViewState::held_display.
  void hold_view_for_relayout();
  /// Open subgraph `graph_index` of the active model, or go back to its parent. Both
  /// clear the selection, whose display index belongs to the graph being left.
  void enter_subgraph(uint32_t graph_index);
  void leave_subgraph();
  /// Set the theme and persist it.
  void set_theme(bool dark) { view().dark_theme = dark; apply_theme(dark); save_prefs(); }
  void open_file_dialog();

  const Fonts& fonts() const { return fonts_; }
  std::vector<Toast>& toasts() { return toasts_; }
  /// The GLFW window, or null before init().
  GLFWwindow* window() const { return window_; }

  /// This frame's accumulated pinch gesture, as a log-scale zoom (0 without the macOS
  /// bridge). Sampled once per frame right after glfwPollEvents, so a pinch over
  /// another panel can never be applied to a graph later.
  float frame_pinch_log() const { return frame_pinch_log_; }

  /// Fixed op-category palette (dark-first). Returns the header colour.
  static ImU32 category_color(OpCategory c, bool dark);

  /// Export the current canvas view to PNG at 2x; *_dialog prompts for a path.
  void export_view_png(const std::string& path);
  void export_view_dialog();

  /// Export the whole graph as vector SVG (world space, not just the viewport);
  /// best-effort, a no-op with no layout. *_dialog prompts for a path.
  void export_view_svg(const std::string& path);
  void export_view_svg_dialog();

  /// A shareable .netvis-view file: camera, nav, overlays and selection. save_ writes
  /// the active tab; load_ applies best-effort, keeping current values for unknown or
  /// missing fields. The *_dialog variants prompt for a path.
  void save_view_state(const std::string& path);
  void load_view_state(const std::string& path);
  void save_view_state_dialog();
  void load_view_state_dialog();

  /// Recent file paths, newest first (persisted).
  const std::vector<std::string>& recent_files() const { return recent_; }

  /// Persist view preferences to view_prefs.json in the cache dir. Best-effort:
  /// failure is silent and a missing file just means defaults.
  void save_prefs();

  /// Per-plugin enable state, persisted in view_prefs under "plugins".
  plugin::PluginEnableSet& plugin_enabled() { return plugin_enabled_; }
  /// The trust gate consulted per discovered plugin.
  bool plugin_gate(std::string_view id, plugin::PluginKind kind) const {
    return plugin_enabled_.effective(id, kind);
  }
  /// Reset the Registry to built-ins, re-discover under the current gate, and bump
  /// the session generation so an in-flight cost/shape job is superseded.
  void reload_plugins();

 private:
  GLFWwindow* window_ = nullptr;
  /// #62: open models. Always non-empty (an empty tab is created at startup and
  /// whenever the last tab closes). active_tab_ indexes the currently shown one.
  std::vector<std::unique_ptr<Tab>> tabs_;
  size_t active_tab_ = 0;
  /// Set when active_tab_ is moved programmatically (new_tab/close_tab/switch_tab/
  /// open_file); tells draw_tab_bar to force ImGui's selection to match for ONE
  /// frame, then it is cleared so user clicks own selection thereafter.
  bool want_tab_sync_ = false;
  bool command_palette_open_ = false;  // #59: Ctrl+P palette visibility
  /// Second JobSystem dedicated to the comparison-model load/diff pipeline, kept
  /// separate from the tabs' pools so the generation counters never interfere.
  std::unique_ptr<JobSystem> diff_jobs_;
  std::unique_ptr<DiffLoader> diff_loader_;
  Fonts fonts_;
  std::vector<Toast> toasts_;
  std::vector<std::string> recent_;
  plugin::PluginEnableSet plugin_enabled_;   // #11: persisted per-plugin enable state
  float frame_pinch_log_ = 0.0f;             // #158: this frame's pinch (see frame_pinch_log())

  // The native chooser runs out-of-process and is polled per frame (FileDialog.h):
  // a blocking chooser stopped glfwPollEvents and the window greyed out as "not
  // responding". One chooser at a time; dialog_kind_ remembers which action asked.
  enum class DialogKind {
    None,
    OpenModel,
    ExportPng,
    ExportSvg,
    SaveViewState,
    LoadViewState,
  };
  DialogKind dialog_kind_ = DialogKind::None;
  FileDialog dialog_;
  void start_file_dialog(DialogKind kind, FileDialog::Mode mode,
                         const std::string& title,
                         const std::string& default_path,
                         const std::vector<std::string>& patterns,
                         const std::string& description);
  void poll_file_dialog();

  void install_size_fn(Tab& tab);
  /// Hand the active tab's node_* settings to its session.
  void sync_content_options();

  // --- #170 headless capture (implemented in App.cpp / AppScreenshot.cpp) ----
  // init() is init_with(path, {}). A capture uses hidden=true (invisible window, no
  // swap, no focus) and hermetic=true (ignore prefs, recent files, session,
  // imgui.ini and plugin discovery, so the same command gives the same picture).
  struct InitConfig {
    bool hidden = false;
    bool hermetic = false;
  };
  bool init_with(const std::string& initial_path, const InitConfig& cfg);
  void shutdown_window();

  struct CaptureConfig {
    bool active = false;
    bool canvas_only = false;
    uint32_t width = 0, height = 0;
  };
  CaptureConfig capture_;
  // Pin DisplaySize / DisplayFramebufferScale / DeltaTime and park the mouse
  // off-screen, after the GLFW backend's NewFrame has written its own values.
  void apply_capture_io_overrides();
  void frame_canvas_only();
  void step_pending_views();
  int capture_body(const ScreenshotOptions& opt, const ViewFile* view);

  void frame();                 // one UI frame
  void draw_tab_bar();          // #62: the row of model tabs
  void apply_theme(bool dark);
  void handle_shortcuts();
  void load_recent();
  void save_recent();
  void load_prefs();  // read view_prefs.json into the active tab's view (best-effort)
  void add_recent(const std::string& path);
};

// --- Panel entry points (each implemented in its own .cpp under view/) --------
// All are called once per frame from App::frame(), main thread only.
void draw_graph_canvas(App& app);       // GraphCanvas.cpp (ImDrawList + culling)
void draw_properties_panel(App& app);   // PropertiesPanel.cpp
void draw_weight_inspector(App& app);   // WeightInspector.cpp
void draw_search_bar(App& app);         // SearchBar.cpp (Ctrl+F overlay)
void draw_search_results_panel(App& app); // SearchBar.cpp (#53 persistent panel)
void draw_minimap(App& app);            // Minimap.cpp (drawn inside canvas)
/// The minimap's screen rect, shared with draw_minimap so a press inside it is not
/// treated as a canvas pan. Must be called inside the canvas child window. False
/// when the minimap is hidden or there is no layout.
bool minimap_rect(App& app, ImVec2& out_min, ImVec2& out_max);  // Minimap.cpp
void draw_tensor_table(App& app);       // TensorTable.cpp (has_graph == false)
void draw_status_bar(App& app);         // StatusBar.cpp
void draw_toasts(App& app);             // StatusBar.cpp
/// Height the status bar reserves at the bottom, in pixels.
float status_bar_height();              // StatusBar.cpp (App::frame reserves it)
void draw_command_palette(App& app);    // CommandPalette.cpp (#59)

// Camera helpers shared by canvas / search / minimap (Camera.cpp).
ImVec2 world_to_screen(const Camera& c, ImVec2 origin, ImVec2 world);
ImVec2 screen_to_world(const Camera& c, ImVec2 origin, ImVec2 screen);
/// Ease the camera so `world_pt` centres in a viewport of `view_size`, settling at
/// `target_zoom`.
void animate_camera_to(ViewState& vs, ImVec2 world_pt, ImVec2 view_size, float target_zoom);
/// Fit the whole layout bounds into `view_size` ('F' key).
void fit_camera(ViewState& vs, ImVec2 bounds_min, ImVec2 bounds_max, ImVec2 view_size);

}  // namespace netvis
