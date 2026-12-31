// SPDX-License-Identifier: Apache-2.0
// engine/TextMetrics.h — how wide a line of node text is.
//
// DECISION: the layout measures text on a worker thread, and ImGui's font atlas loads
// characters as they are first used, so measuring through ImGui there changes data the
// main thread is drawing from. The UI font is compiled in, so its widths are a constant
// table: safe on any thread, equal on every OS, and testable without a window.
#pragma once

#include <string_view>

namespace netvis {

enum class FontWeight { Regular, SemiBold };

/// Width in pixels of UTF-8 `text` at font size `px`, as ImGui draws it. A character the
/// UI font does not have counts as wide as it can be drawn, so text never leaves its box.
float text_width(FontWeight weight, float px, std::string_view text);

/// CSS and SVG size a font by its em square, ImGui by its line height. Multiply an ImGui
/// size by this to get the same text elsewhere.
inline constexpr float kEmPerLine = 2048.0f / 2478.0f;

}  // namespace netvis
