// SPDX-License-Identifier: Apache-2.0
// view/CategoryStyle.h — accessible op-category styling (#104).
//
// DECISION (v0.9.4): NetVis has FIFTEEN op categories, and colour alone cannot
// carry fifteen distinguishable classes for a colourblind viewer. Published
// colourblind-safe categorical palettes top out around eight to twelve entries
// for exactly this reason — beyond that, pairs collapse under deuteranopia or
// protanopia no matter how they are chosen. Shipping a "colourblind-safe
// 15-colour palette" would therefore be a claim the palette cannot honour, which
// is the kind of thing the honesty rules exist to prevent everywhere else in this
// codebase.
//
// So accessible mode does two things instead of one:
//   * a colourblind-safe palette for the categories a user actually meets most
//     (Conv, MatMul, Activation, Norm, Pool, Elementwise, Attention, Other), and
//   * a NON-COLOUR cue — a border style — that disambiguates the remainder.
// A viewer who cannot separate two hues can still separate a solid border from a
// dashed one, so the encoding degrades to something that still works rather than
// to something that merely looks like it does.
//
// The default palette is unchanged: this is opt-in, and the existing colours are
// tuned for the dark theme. Enabling accessible mode swaps both the colours and
// the border cue together — they are one encoding, not two independent toggles.
#pragma once

#include <cstdint>

#include "engine/OpCategory.h"

namespace netvis {

/// The non-colour channel, drawn as the node's border: an existing per-node stroke,
/// so this changes its parameters rather than adding a draw call.
enum class CategoryPattern : uint8_t {
  Solid = 0,   // default; no extra cue
  Dashed,      // long dashes
  Dotted,      // short dots
  DoubleLine,  // a second inset stroke
};

struct CategoryStyle {
  /// Packed RGBA in IM_COL32 byte order (0xAABBGGRR), a plain uint32_t so this
  /// header has no ImGui dependency and netvis_core can be tested headless.
  uint32_t color = 0;
  CategoryPattern pattern = CategoryPattern::Solid;
};

/// Style for `c`. `dark` picks the theme variant; the accessible palette carries its
/// own light values rather than scaling, since scaling does not preserve the contrast
/// that made it safe. `accessible` false reproduces the pre-#104 colours exactly and
/// always returns Solid.
CategoryStyle category_style(OpCategory c, bool dark, bool accessible);

/// Short name for the legend, which must show the cue as well as the swatch or the
/// cue goes undiscovered.
const char* pattern_name(CategoryPattern p);

}  // namespace netvis
