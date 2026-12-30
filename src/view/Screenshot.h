// SPDX-License-Identifier: Apache-2.0
// view/Screenshot.h — the offscreen render target and PNG writer behind
// `netvis --screenshot` (#170).
//
// This is the ONLY file pair in the PR that contains OpenGL calls, and it includes
// no system GL header: it declares the handful of types and constants it needs
// locally and loads the entry points with glfwGetProcAddress. That keeps the
// platform `#if` maze of <OpenGL/gl.h> / <windows.h>+<GL/gl.h> out of the capture
// path entirely, and the same code builds on macOS, Windows and Linux. (ImGui's own
// loader has no framebuffer-object functions, which is why it is not reused.)
//
// The rules around it (argument limits, the capture gate, the RGBA->RGB flip) are
// core and unit-tested in engine/ScreenshotCli.h. What is here cannot be linked into
// netvis_tests, so it is deliberately thin.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace netvis {

/// An RGBA8 renderbuffer framebuffer of exactly width x height pixels, whatever the
/// window's HiDPI scale. A GL context must be current for every call, including
/// destruction, so call release() before the context goes away.
class OffscreenTarget {
 public:
  OffscreenTarget();  // allocates nothing; call init() first
  ~OffscreenTarget();  // a GL context must still be current
  OffscreenTarget(const OffscreenTarget&) = delete;  // owns GL objects
  OffscreenTarget& operator=(const OffscreenTarget&) = delete;

  /// Loads the entry points, checks the size against the driver's limits, creates
  /// the framebuffer and checks completeness. On failure returns false with error()
  /// set and nothing left allocated.
  bool init(uint32_t width, uint32_t height);

  /// Bind, set the viewport to the full target and clear; call before each
  /// ImGui_ImplOpenGL3_RenderDrawData. Clear color components are 0..1.
  void begin_frame(float r, float g, float b, float a);

  /// Top-down 8-bit RGB, width*height*3 bytes; false with error() set on a GL error
  /// or an impossible size.
  bool read_rgb(std::vector<uint8_t>& out);

  /// Safe to call again.
  void release();

  const std::string& error() const { return error_; }
  uint32_t width() const { return width_; }
  uint32_t height() const { return height_; }

 private:
  struct Gl;  // the loaded entry points (defined in Screenshot.cpp)
  Gl* gl_ = nullptr;
  uint32_t fbo_ = 0, rbo_ = 0;  // framebuffer and renderbuffer handles
  uint32_t width_ = 0, height_ = 0;
  std::string error_;
};

/// Encode `rgb` (width*height*3, top-down) as a PNG: atomically, through an
/// exclusively-created temp file with an unpredictable name, so a planted symlink is
/// never followed and a good PNG is never truncated. False with `error` set on
/// failure.
bool write_png_rgb(const std::string& path, const std::vector<uint8_t>& rgb, uint32_t width,
                   uint32_t height, std::string& error);

}  // namespace netvis
