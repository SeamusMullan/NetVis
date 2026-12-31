// SPDX-License-Identifier: Apache-2.0
#include "view/CanvasTheme.h"

namespace netvis {
namespace {

constexpr uint32_t rgba(uint32_t r, uint32_t g, uint32_t b, uint32_t a = 255) {
  return (a << 24) | (b << 16) | (g << 8) | r;
}

constexpr CanvasTheme kDark = {
    /*canvas*/ rgba(21, 23, 27),        /*body*/ rgba(37, 41, 48),
    /*body_hover*/ rgba(46, 51, 60),    /*border*/ rgba(255, 255, 255, 30),
    /*shadow*/ rgba(0, 0, 0, 50),       /*edge*/ rgba(116, 126, 143),
    /*text*/ rgba(226, 230, 237),       /*text_muted*/ rgba(156, 165, 179),
    /*accent*/ rgba(96, 165, 250),      /*panel*/ rgba(28, 31, 36, 235),
};

constexpr CanvasTheme kLight = {
    /*canvas*/ rgba(243, 245, 248),     /*body*/ rgba(255, 255, 255),
    /*body_hover*/ rgba(238, 243, 251), /*border*/ rgba(15, 23, 42, 52),
    /*shadow*/ rgba(15, 23, 42, 14),    /*edge*/ rgba(124, 134, 151),
    /*text*/ rgba(27, 31, 40),          /*text_muted*/ rgba(88, 97, 113),
    /*accent*/ rgba(37, 99, 235),       /*panel*/ rgba(255, 255, 255, 235),
};

}  // namespace

const CanvasTheme& canvas_theme(bool dark) { return dark ? kDark : kLight; }

}  // namespace netvis
