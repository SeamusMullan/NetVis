// SPDX-License-Identifier: Apache-2.0
// engine/HeatmapGradient.h — the cost-heatmap color gradient (v0.3.2 QoL).
//
// DECISION (v0.3.2): the analyzer heatmap colors nodes by a normalized magnitude
// t in [0,1] (log or linear FLOPs). The color mapping is pure logic — a set of
// stops sampled at t — so it lives in the engine, free of ImGui, and is unit-
// tested headless (mirrors OpCategory / CostModel). The view converts the
// returned bytes to an ImU32 and owns the picker/preset UI.
//
// The gradient is a 3-stop ramp (low -> mid -> high) plus a reverse flag. Presets
// are perceptually-monotonic, colorblind-reasonable sequential ramps (a heatmap is
// a SEQUENTIAL encoding: one increasing magnitude, so lightness must increase
// monotonically along the ramp — never a rainbow). "Custom" keeps whatever stops
// the user set. Determinism: gradient_sample is a pure function of (gradient, t).
#pragma once

#include <cstdint>

namespace netvis {

/// An 8-bit RGBA color, engine-side so there is no ImGui dependency; the view maps
/// it to an ImU32 via IM_COL32(r, g, b, a).
struct Rgba8 {
  uint8_t r = 0, g = 0, b = 0, a = 255;
};

inline bool operator==(const Rgba8& x, const Rgba8& y) {
  return x.r == y.r && x.g == y.g && x.b == y.b && x.a == y.a;
}

/// Built-in gradient presets. Custom means "use the stops stored in the struct".
enum class GradientPreset : uint8_t {
  Viridis = 0,   // dark violet -> teal -> yellow  (perceptually uniform)
  Magma,         // near-black -> magenta -> pale   (perceptually uniform)
  CoolHot,       // blue -> amber -> red            (the v0.3.0/0.3.1 default)
  Grayscale,     // dark -> mid -> light            (prints/forced-colors safe)
  Custom,        // use HeatmapGradient::low/mid/high verbatim
};

/// Number of presets; Custom is the last enumerator.
constexpr int kGradientPresetCount = 5;

/// Static display name; "Custom" for an unknown value.
const char* gradient_preset_name(GradientPreset p);

/// A 3-stop heatmap gradient. While preset != Custom the stops are kept in sync with
/// it, so the UI can show and edit them and a persisted selection is self-describing.
struct HeatmapGradient {
  GradientPreset preset = GradientPreset::Viridis;
  Rgba8 low;    // color at t = 0 (cheapest)
  Rgba8 mid;    // color at t = 0.5
  Rgba8 high;   // color at t = 1 (most expensive)
  bool reverse = false;  // flip the ramp (t -> 1 - t)

  /// Defaults to the Viridis stops, not three black ones.
  HeatmapGradient();
};

/// Overwrite the stops with a preset's and record it; Custom is a no-op on the
/// stops and only sets the tag.
void gradient_set_preset(HeatmapGradient& gradient, GradientPreset preset);

/// A preset's stops, without touching a gradient; Custom yields the CoolHot stops as
/// a neutral starting point for editing.
void gradient_preset_stops(GradientPreset preset, Rgba8& low, Rgba8& mid,
                           Rgba8& high);

/// Sample at `t`, clamped to [0,1] and flipped by `reverse`. Piecewise-linear
/// through low/mid/high at 0/0.5/1, alpha included; pure, so it is deterministic.
Rgba8 gradient_sample(const HeatmapGradient& gradient, float t);

// --- v0.4.0: selectable heatmap metric ------------------------------------
/// The scalar the heatmap ramps across: GradientPreset is how it colors, this is
/// what it colors by. Kept engine-side so the metric extractor stays headless-
/// testable. Flops == 0 preserves the log-FLOPs default.
enum class HeatmapMetric : uint8_t {
  Flops = 0,      // node FLOPs (honest-unknown -> neutral gray, unchanged)
  Params,         // weight/initializer element count feeding the node
  ActBytes,       // output activation bytes
  ArithIntensity, // FLOP per byte moved (roofline arithmetic intensity)
};
/// Number of selectable metrics.
constexpr int kHeatmapMetricCount = 4;

/// Static label for the combo and legend; "FLOPs" for an unknown value.
const char* heatmap_metric_name(HeatmapMetric m);
/// Parse a persisted name back to the enum; null or unknown falls back to Flops, so
/// a hostile view_prefs.json key cannot crash.
HeatmapMetric heatmap_metric_from_name(const char* s);

}  // namespace netvis
