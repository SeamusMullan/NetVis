// SPDX-License-Identifier: Apache-2.0
// view/CanvasInput.h — the pure maths of canvas navigation (#158): how a wheel
// tick, a pinch, an arrow key or a mouse drag turns into a camera change.
//
// WHY THIS IS ITS OWN FILE: GraphCanvas.cpp owns the ImGui glue (it reads the
// wheel, the modifiers and the mouse), but every DECISION in that glue — "does
// this wheel tick pan or zoom", "which point stays fixed while zooming", "what
// does a Shift+wheel do on a Mac where the OS already swapped the axis" — is
// arithmetic on plain floats and booleans. Keeping that arithmetic here means it
// has no ImGui, GLFW or view dependency, lives in netvis_core, and is covered by
// netvis_tests (tests/test_canvas_input.cpp). The CMake list that puts this file
// in netvis_core is the same one SessionStore.cpp and ViewPrefs.cpp use; the bar
// for that list is strict, so this header includes only <cstdint> and
// <string_view>.
//
// Everything here is a pure function of its arguments. There is no time-based
// smoothing and no hidden state (DragPanState is passed in by the caller), so the
// same input sequence always produces the same camera.
//
// Input deltas come from OS drivers and are treated like any untrusted number: a
// NaN, an Inf or a million-notch burst must never poison the camera, so every
// function sanitizes before it multiplies. See docs/canvas-controls.md for the
// user-facing description of the gestures these functions implement.
#pragma once

#include <cstdint>
#include <string_view>

namespace netvis {

// --- Constants ---------------------------------------------------------------

/// Zoom is clamped to this range wherever a zoom is produced (wheel, pinch, keys,
/// fit, fly-to, session restore), so the transform can never invert or explode.
/// The single definition: three TUs used to carry private copies (#158).
inline constexpr float kMinZoom = 0.02f;
inline constexpr float kMaxZoom = 4.0f;  ///< Upper end of the zoom clamp.

/// Zoom per wheel unit: 1.1^wheel, so fractional trackpad deltas zoom smoothly and
/// a notch is a 10% step.
inline constexpr float kWheelZoomBase = 1.1f;
/// Shift+Up multiplies the zoom by this, Shift+Down divides by it — symmetric, so
/// in-then-out returns to the start (unlike Netron's 1.1 / 0.9 pair).
inline constexpr float kKeyZoomStep = 1.1f;

/// Screen pixels per 1.0 wheel unit for line-based devices (a mouse notch); between
/// Firefox (~57 px) and Chromium (~100 px) per notch.
inline constexpr float kPanPxPerNotch = 80.0f;
/// Screen pixels per 1.0 wheel unit when the OS marks the delta precise (macOS
/// trackpads, Magic Mouse). GLFW scales those deltas by 0.1, so 10 is its exact
/// inverse and a two-finger swipe tracks the fingers 1:1.
inline constexpr float kPanPxPerPreciseUnit = 10.0f;
/// Screen pixels per arrow-key press or key repeat.
inline constexpr float kArrowPanPx = 40.0f;

/// Per-axis clamp on one frame's wheel delta (200 notches): bounds the pan at
/// 16000 px and keeps the zoom exponent finite.
inline constexpr float kMaxWheelUnitsPerFrame = 200.0f;
/// |ln factor| cap for one frame's accumulated pinch, so at most e-fold per frame.
inline constexpr float kMaxPinchLogPerFrame = 1.0f;
/// Cap on keyboard zoom steps accumulated in one frame (auto-repeat floods).
inline constexpr int kMaxKeyZoomSteps = 50;

// --- Wheel mode --------------------------------------------------------------

/// What a plain scroll does. Pan is the Netron default; Zoom is pre-#158 behaviour,
/// kept as a preference.
enum class WheelMode : uint8_t { Pan = 0, Zoom = 1 };

/// "pan" | "zoom" — the strings persisted in view_prefs.json.
const char* wheel_mode_name(WheelMode m);
/// Exact, case-sensitive inverse of wheel_mode_name; returns false and leaves `out`
/// untouched for anything else, so a hand-edited file degrades to the default.
bool wheel_mode_from_name(std::string_view s, WheelMode& out);

// --- Camera pose -------------------------------------------------------------

/// The camera as plain floats: screen = origin + world * zoom + pan (mirrors
/// Camera.cpp). ImVec2 is deliberately not used, as in ViewSnapshot.
struct CamPose {
  float pan_x = 0.0f, pan_y = 0.0f, zoom = 1.0f;  ///< Screen pan and zoom.
};

/// Empty space kept around the graph by opening_pose, in screen pixels (Netron's).
inline constexpr float kOpeningMarginPx = 100.0f;
/// The camera a graph opens with: 100% zoom, `anchor` (world) centred, then pulled
/// back so no more than kOpeningMarginPx of emptiness shows past the graph's edge.
/// An axis that fits the canvas whole is centred. Non-finite input gives the identity.
CamPose opening_pose(float anchor_x, float anchor_y, float min_x, float min_y,
                     float max_x, float max_y, float canvas_w, float canvas_h);

// --- Wheel -------------------------------------------------------------------

/// One frame of raw wheel input, as the caller read it from ImGui.
struct WheelInput {
  float wheel_x = 0.0f;  // ImGui io.MouseWheelH (+ = scroll left)
  float wheel_y = 0.0f;  // ImGui io.MouseWheel  (+ = scroll up)
  bool shift = false;  ///< Held Shift turns the wheel into a horizontal pan.
  bool zoom_mod = false;  // see wheel_zoom_modifier
  bool precise = false;   // the OS says this delta is in (scaled) pixels
};
/// What map_wheel() decided one frame's wheel delta does.
enum class WheelAction : uint8_t { None, Pan, Zoom };
/// The camera change for one frame of wheel input.
struct WheelResult {
  WheelAction action = WheelAction::None;  ///< What the delta became.
  float pan_dx = 0.0f, pan_dy = 0.0f;  // screen px to add to the camera pan
  float zoom_factor = 1.0f;            // multiplier for the camera zoom
};
/// A screen-space pan delta in pixels.
struct PanDelta {
  float dx = 0.0f, dy = 0.0f;  ///< Pixels to add to the camera pan.
};

/// Drag-to-pan bookkeeping owned by the caller (a file static in GraphCanvas.cpp).
struct DragPanState {
  bool active = false;  ///< A drag has passed the threshold and is panning.
};

/// True when the held modifier means "zoom, not scroll". ImGui already swaps
/// Ctrl/Super on macOS (Command arrives as KeyCtrl), so there both Cmd and Control
/// zoom; elsewhere only Ctrl does and Super does not.
bool wheel_zoom_modifier(bool key_ctrl, bool key_super, bool is_macos);

/// Decide what one frame's wheel delta does. Pure; the rules live in the .cpp.
WheelResult map_wheel(const WheelInput& in, WheelMode mode);

// --- Zoom --------------------------------------------------------------------

/// Set the zoom to `target_zoom` (clamped to [kMinZoom, kMaxZoom]) keeping the world
/// point under the screen anchor fixed. A non-finite anchor or target returns `cam`
/// unchanged.
CamPose zoom_to(const CamPose& cam, float anchor_x, float anchor_y, float target_zoom);
/// Multiply the zoom by `factor` about the anchor; a non-finite or non-positive
/// factor returns `cam` unchanged.
CamPose zoom_about(const CamPose& cam, float anchor_x, float anchor_y, float factor);
/// Zoom factor for accumulated Shift+Up(+)/Shift+Down(-) steps, clamped to
/// +-kMaxKeyZoomSteps.
float key_zoom_factor(int steps);

// --- Keyboard pan ------------------------------------------------------------

/// Pan for one frame's arrow keys, same convention as the wheel: Up moves the
/// content down (+y), Left moves it right (+x). Opposite keys cancel.
PanDelta arrow_pan(bool up, bool down, bool left, bool right);

// --- Pinch -------------------------------------------------------------------

/// Fold one trackpad magnification event (NSEvent.magnification, a fractional
/// change in scale) into a running log-scale accumulator. Events that are
/// non-finite or <= -1 (a scale that is zero or negative) are ignored.
float accumulate_pinch_log(float acc, double magnification);
/// Zoom factor for an accumulated log: exp(acc) with |acc| capped at
/// kMaxPinchLogPerFrame, 1.0 for a non-finite accumulator. The product of (1 + m_i)
/// equals exp(sum of log1p(m_i)), so the zoom follows finger spread 1:1.
float pinch_factor(float acc_log);

// --- Click and overlay press ownership ----------------------------------------

/// A screen-space rectangle in plain floats (ImVec2 is deliberately not used here).
struct ScreenRect {
  float min_x = 0.0f, min_y = 0.0f, max_x = 0.0f, max_y = 0.0f;
};
/// Inclusive on all four edges (the test the minimap and pinned strip always used);
/// a NaN coordinate is outside every rectangle.
bool rect_contains(const ScreenRect& r, float x, float y);

// Sizes of the pinned-node strip drawn along the canvas top edge (GraphNav.cpp).
inline constexpr float kPinnedStripPad = 6.0f;  // canvas edge and chip inner padding
inline constexpr float kPinnedStripGap = 6.0f;  // between chips

/// One chip of the strip. `remove_x` splits its hit area: a press in
/// [box.min_x, remove_x) flies to the node, one in [remove_x, box.max_x] unpins it.
struct PinnedChip {
  ScreenRect box;  ///< The chip's screen rectangle.
  float remove_x = 0.0f;  ///< Where the remove-pin target starts.
};

/// Lays the pinned-node chips out left to right. The strip DRAWS from this and the
/// canvas HIT-TESTS with it, so a press one acts on and one it ignores cannot drift
/// apart (#173). Pure: the caller measures each label and passes the width.
struct PinnedStripLayout {
  PinnedStripLayout(float origin_x, float origin_y, float canvas_w, float line_h)
      : origin_x_(origin_x), origin_y_(origin_y), canvas_w_(canvas_w),
        line_h_(line_h), next_x_(origin_x + kPinnedStripPad) {}
  /// Place the next chip; false, placing nothing, when it would overflow the canvas
  /// width. The FIRST chip is always placed, however wide.
  bool next(float text_w, PinnedChip& out);

 private:
  float origin_x_, origin_y_, canvas_w_, line_h_, next_x_;
};

/// Whether a left-button release selects the node under the pointer (or clears the
/// selection on empty space). A press that became a drag, one the minimap or a chip
/// already acted on, or Space+click (a pan gesture) never selects.
bool canvas_click_selects(bool released, bool past_drag_threshold,
                          bool press_owned_by_overlay, bool space_held);

// --- Drag --------------------------------------------------------------------

/// Advance drag-to-pan one frame. The press itself does not pan; once the drag passes
/// ImGui's threshold the whole distance so far is applied at once (content glued to
/// the cursor), then each frame's delta. The deltas over one drag sum to its total.
PanDelta drag_pan_step(DragPanState& st, bool button_down, bool past_threshold,
                       float total_dx, float total_dy, float frame_dx, float frame_dy);

}  // namespace netvis
