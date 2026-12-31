// SPDX-License-Identifier: Apache-2.0
// tests/test_text_metrics.cpp — the width table the layout measures node text with.
#include <doctest/doctest.h>

#include <string>

#include "engine/TextMetrics.h"

using namespace netvis;

namespace {
constexpr FontWeight kRegular = FontWeight::Regular;
constexpr float kLinePx = 2478.0f;  // at this size one font unit is one pixel
float units(std::string_view s) { return text_width(kRegular, kLinePx, s); }
}  // namespace

TEST_CASE("text width adds up the characters and scales with the size") {
  CHECK(units("") == 0.0f);
  CHECK(units("Conv") == doctest::Approx(units("C") + units("o") + units("n") + units("v")));
  CHECK(text_width(kRegular, 24.0f, "Conv") ==
        doctest::Approx(2.0f * text_width(kRegular, 12.0f, "Conv")));
  CHECK(units("i") < units("W"));
}

TEST_CASE("titles are measured in their own weight") {
  CHECK(text_width(FontWeight::SemiBold, 15.0f, "BatchNormalization") >
        text_width(kRegular, 15.0f, "BatchNormalization"));
}

TEST_CASE("UTF-8 counts characters, not bytes") {
  // The multiplication sign in a shape, an ellipsis, and Cyrillic: all in the font.
  CHECK(units("\xC3\x97") < 0.7f * kLinePx);
  CHECK(units("\xE2\x80\xA6") < kLinePx);
  CHECK(units("\xD0\x96") < kLinePx);
  // Not in the font: counted as wide as it can be drawn.
  CHECK(units("\xE4\xB8\xAD") == doctest::Approx(kLinePx));      // a Chinese character
  CHECK(units("\xF0\x9F\x98\x80") == doctest::Approx(kLinePx));  // an emoji
}

TEST_CASE("malformed UTF-8 is measured and never read past its end") {
  for (const char* s : {"\xC3", "\xE2\x80", "\xF0\x9F\x98", "\x80\x80", "\xFF", "a\xE2z"}) {
    const std::string_view v(s);
    CHECK(units(v) > 0.0f);
    CHECK(units(v) <= kLinePx * static_cast<float>(v.size()));
  }
}
