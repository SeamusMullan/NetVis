// SPDX-License-Identifier: Apache-2.0
// view/ViewPrefs.h — the user-PREFERENCE half of ViewState, and its file (#151).
//
// WHY THIS EXISTS (#151): ViewState is per-tab, and App::new_tab() default-
// constructs one. So every "Open" past the first — which opens a new tab (#62) —
// dropped the user back to the shipped defaults: light theme went dark again, the
// minimap came back, edge routing reverted to Bezier. load_prefs() ran once at
// startup and wrote into the tab that existed THEN, so nothing carried the choices
// forward. The fix needs a name for "the subset of ViewState that belongs to the
// USER, not to the model in front of them", and this struct is that name.
//
// WHAT IS IN HERE is exactly what view_prefs.json already persisted before #151 —
// no more. That file is the pre-existing definition of "preference", and widening
// it silently would change what survives a restart, which is a different decision
// from the one this issue asks for. The one deliberate addition since is
// `wheel_mode` (#158): whether the scroll wheel pans or zooms the canvas. It is
// the first key added since #151, and it is a preference rather than per-model
// state because it describes the user's hardware and habits, not the model in
// front of them. Deliberately ABSENT, each for its own reason:
//   - camera, selection, search/table/attr filters, nav state, collapse: per-MODEL
//     view state. Indices and queries mean nothing against a different graph.
//   - show_critical_path: App.h calls it a transient analysis overlay, and it is.
//   - show_preferences / show_shortcuts / show_about: App.h's reasoning stands —
//     a settings window that reopens itself every launch is a nuisance.
//   - hide_const_edges, show_search_results, diff_panel_open, show_plugins,
//     nav->show_legend / show_bookmarks: View-menu toggles that were never
//     persisted. Whether they are preferences is a UX call nobody has made, and
//     guessing would change behaviour under cover of a bug fix.
//
// Lives in netvis_core (see CMakeLists.txt's explicit source list) for the same
// reason SessionStore.cpp and PluginPrefs do: netvis_tests links netvis_core ONLY,
// so persistence that lives in a GUI translation unit is persistence that cannot
// be tested. Nothing here includes ImGui or a view header, and it must stay that
// way. The ViewState <-> ViewPrefs mapping is what needs ImGui, so THAT stays in
// App.cpp (the same split ViewHistory.h uses for capture_view/apply_view).
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "engine/HeatmapGradient.h"
#include "engine/plugin/PluginPrefs.h"
#include "view/CanvasInput.h"  // WheelMode (#158); ImGui-free

namespace netvis {

/// One field per view_prefs.json key. These initializers duplicate ViewState's
/// defaults, which is a drift hazard: load_view_prefs() takes the live values as
/// its fallback base and App::load_prefs() passes the real ViewState in, so App.h
/// is the source of default truth at runtime and this is only sane for callers
/// with no ViewState (the tests).
struct ViewPrefs {
  bool dark_theme = true;
  bool show_minimap = true;
  bool show_layer_bands = false;
  bool edge_tooltips = true;
  bool node_weights = true;
  bool node_attributes = false;
  bool node_names = false;
  bool cost_heatmap = false;
  bool heatmap_log_scale = true;
  HeatmapMetric heatmap_metric = HeatmapMetric::Flops;
  HeatmapGradient heatmap_gradient;
  /// 0 Bezier, 1 Orthogonal, 2 Straight.
  int edge_routing = 0;
  /// What a plain scroll does; Pan is the Netron default.
  WheelMode wheel_mode = WheelMode::Pan;
  bool accessible_palette = false;
  /// Clamped to [0.75, 2.0] on load.
  float ui_scale = 1.0f;
  bool restore_session = false;
  /// Roofline ridge in FLOP/byte; 0 means use the preset.
  double custom_ridge = 0.0;
  /// Named (name, ridge) machine profiles for the roofline selector.
  std::vector<std::pair<std::string, double>> machine_profiles;

  /// Per-plugin enable overrides. App-owned rather than a ViewState field, but it
  /// shares view_prefs.json: a writer that did not round-trip it would erase the
  /// user's plugin choices the first time any other preference changed.
  plugin::PluginEnableSet plugins;
};

/// Absolute path of view_prefs.json, next to session.json in layout_cache_dir().
std::string view_prefs_file_path();

/// Write, best-effort and silent: failing to persist a preference must never
/// interrupt the user.
void save_view_prefs(const ViewPrefs& p);

/// What load_view_prefs() learned about the file itself, beyond the values. Feeds
/// the one-time wheel-default notice: a file that parses but has no `wheel_mode`
/// was written by a release where the wheel always zoomed.
struct ViewPrefsLoadInfo {
  /// The file exists, readable or not. Distinguishes "no file" from "a file we
  /// could not use", which must not be overwritten at startup.
  bool file_present = false;
  bool file_read = false;  ///< opened AND parsed as a JSON object
  /// `wheel_mode` was a string wheel_mode_from_name() accepts; a wrong-typed,
  /// unknown or wrong-case value counts as absent, so it gets rewritten too.
  bool wheel_mode_present = false;
  /// The file was written by a release with the Netron-like node boxes.
  bool node_view_present = false;
};

/// Record ONLY `wheel_mode`, leaving every other key — including ones this build
/// does not know — as it is. False, and the file untouched, when it exists but is
/// malformed, not an object, or unreadable.
///
/// Not save_view_prefs(): that writes a value for every preference, pinning
/// today's defaults for a user who never changed them, so a later release that
/// improved a default would never reach them.
bool stamp_wheel_mode(WheelMode mode);

/// Record, in the same careful way, that this user has met the Netron-like node boxes.
bool stamp_node_view();

/// Whether the cache directory shows NetVis has been used here before: a
/// recent.json, a session.json, or a cached layout (`*.nvl`), by existence only.
/// Needed because view_prefs.json was once written only when a preference changed,
/// so a long-time user who never touched a setting has no prefs file and looks
/// exactly like a fresh install. `cache_dir` is a parameter so tests can use a temp
/// directory; production passes layout_cache_dir().
bool has_prior_user_data(const std::string& cache_dir);

/// What App::load_prefs should do about the changed wheel default.
enum class WheelDefaultAction : uint8_t {
  None,  ///< nothing to say and nothing to write
  /// An existing user whose wheel used to zoom and now pans: show the one-time
  /// notice and stamp_wheel_mode(), so it appears only once.
  Notify,
  /// A fresh install: no notice, but stamp_wheel_mode() so the NEXT launch does
  /// not mistake this user — who may since have a recent.json — for an upgrade.
  Stamp,
};

/// `prior_user_data` only matters when there is no prefs file, so a caller may pass
/// false without probing when `info.file_present`.
WheelDefaultAction wheel_default_action(const ViewPrefsLoadInfo& info,
                                        bool prior_user_data);

/// The same decision for the Netron-like node boxes: Notify an existing user, once.
WheelDefaultAction node_view_action(const ViewPrefsLoadInfo& info, bool prior_user_data);

/// Read view_prefs.json OVER `base`. Every key that is absent, wrongly typed or out
/// of range leaves `base`'s field untouched, so an older file loads as "keep the
/// current default" and a corrupt one degrades to `base` instead of throwing.
ViewPrefs load_view_prefs(const ViewPrefs& base);
/// Same, and reports what it found in `info` (may be null). No default argument, so
/// the overload below stays unambiguous.
ViewPrefs load_view_prefs(const ViewPrefs& base, ViewPrefsLoadInfo* info);
/// Load view_prefs.json over a default-constructed ViewPrefs.
inline ViewPrefs load_view_prefs() { return load_view_prefs(ViewPrefs{}); }

}  // namespace netvis
