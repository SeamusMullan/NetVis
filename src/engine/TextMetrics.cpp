// SPDX-License-Identifier: Apache-2.0
#include "engine/TextMetrics.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>

namespace netvis {
namespace {

// Consecutive characters: `count` of them from `first`, widths starting at `offset`.
struct AdvanceRun {
  uint16_t first, count, offset;
};

#include "engine/FontAdvances.inc"

struct Face {
  const AdvanceRun* begin;
  const AdvanceRun* end;
  const uint16_t* advances;
  float line;
};

constexpr Face kFaces[] = {
    {std::begin(kRegularRuns), std::end(kRegularRuns), kRegularAdvances, kRegularLine},
    {std::begin(kSemiBoldRuns), std::end(kSemiBoldRuns), kSemiBoldAdvances, kSemiBoldLine},
};

float advance(const Face& f, uint32_t c) {
  const AdvanceRun* r = std::upper_bound(
      f.begin, f.end, c, [](uint32_t v, const AdvanceRun& run) { return v < run.first; });
  if (r != f.begin) {
    --r;
    if (c - r->first < r->count) return f.advances[r->offset + (c - r->first)];
  }
  return f.line;  // drawn from a system font, or as a box: no wider than it is tall
}

// The next character of `s` from `i`; a malformed byte counts as one character.
uint32_t next_char(std::string_view s, size_t& i) {
  const auto at = [&](size_t k) { return static_cast<uint32_t>(static_cast<unsigned char>(s[k])); };
  const uint32_t lead = at(i++);
  if (lead < 0x80) return lead;
  const int more = lead >= 0xF0 ? 3 : lead >= 0xE0 ? 2 : lead >= 0xC0 ? 1 : 0;
  if (more == 0) return 0xFFFD;
  uint32_t c = lead & (0x3Fu >> more);
  for (int k = 0; k < more; ++k) {
    if (i >= s.size() || (at(i) & 0xC0) != 0x80) return 0xFFFD;
    c = (c << 6) | (at(i++) & 0x3F);
  }
  return c;
}

}  // namespace

float text_width(FontWeight weight, float px, std::string_view text) {
  const Face& f = kFaces[weight == FontWeight::SemiBold ? 1 : 0];
  float units = 0.0f;
  for (size_t i = 0; i < text.size();) units += advance(f, next_char(text, i));
  return units * px / f.line;
}

}  // namespace netvis
