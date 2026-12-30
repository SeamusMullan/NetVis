// SPDX-License-Identifier: Apache-2.0
// engine/ScreenshotCli.h — the pure, testable half of `netvis --screenshot` (#170).
//
// The capture itself (hidden window, offscreen FBO, PNG encode) needs OpenGL and
// ImGui, so it lives in the GUI target (view/AppScreenshot.cpp, view/Screenshot.cpp).
// Every RULE that capture depends on is factored out here, into netvis_core, so
// headless ctest can pin it down:
//   * argument parsing and limits            (parse_screenshot_args, parse_screenshot_size)
//   * output/model/view path validation      (resolve_screenshot_paths)
//   * the "is the model finished?" decision  (capture_gate)
//   * the pixel flip/convert                 (rgba_bottom_up_to_rgb_top_down)
//   * the PNG-or-refuse-to-overwrite check   (is_png_signature, screenshot_output_replaceable)
//   * the atomic, symlink-safe PNG file write (write_screenshot_png)
//   * the name shown in a capture            (screenshot_display_name)
//
// No GL, no ImGui, no exceptions. Hostile input is the norm for a CLI: every
// numeric argument is digit-capped before it is converted, so no conversion can
// overflow, and every argument is length-capped.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "engine/NodeContent.h"

namespace netvis {

/// Process exit codes, one class per failure so scripts can branch on the
/// number. The reason is always a single stderr line prefixed
/// "netvis --screenshot: error:".
enum class ScreenshotExit : int {
  Ok = 0,
  Usage = 2,     // bad/missing arguments, conflicting mode, bad output path
  Load = 3,      // model missing or failed to open, parse or lay out
  View = 4,      // bad view file
  Timeout = 5,   // --timeout expired
  Graphics = 6,  // window, OpenGL or framebuffer failure
  Write = 7,     // PNG could not be written
};

constexpr int exit_code(ScreenshotExit e) { return static_cast<int>(e); }

/// Default output width and height, in pixels.
inline constexpr uint32_t kScreenshotDefaultWidth = 1600;
inline constexpr uint32_t kScreenshotDefaultHeight = 1000;
/// Accepted range for either side, in pixels. 8192² RGBA is ~268 MB of readback;
/// peak (readback + RGB copy + PNG + the framebuffer) measured ~590 MB max RSS.
inline constexpr uint32_t kScreenshotMinSide = 64;
inline constexpr uint32_t kScreenshotMaxSide = 8192;
/// Default and maximum `--timeout`, in seconds.
inline constexpr uint32_t kScreenshotDefaultTimeoutS = 120;
inline constexpr uint32_t kScreenshotMaxTimeoutS = 3600;
/// Frames rendered at a fixed delta before the capture is read back.
inline constexpr int kScreenshotSettleFrames = 4;
/// Extra settle rounds allowed when a panel schedules background work.
inline constexpr int kScreenshotMaxSettleRounds = 3;
/// Fixed frame delta the settle loop renders at, in seconds.
inline constexpr float kScreenshotFrameDt = 1.0f / 60.0f;
/// Longest single argument accepted, in bytes.
inline constexpr size_t kScreenshotMaxArgBytes = 4096;

inline constexpr std::string_view kScreenshotUsage =
    "usage: netvis --screenshot <out.png> [--size WxH] [--view <file.netvis-view>]\n"
    "              [--canvas-only] [--fit|--home] [--theme dark|light] [--timeout <seconds>]\n"
    "              [--show none|weights,attributes,names]\n"
    "              [--no-layout-cache] [--] <model>\n"
    "       netvis --screenshot --help\n";

/// What one capture was asked to do.
struct ScreenshotOptions {
  /// Absolute after resolve_screenshot_paths(); "" in view_path means no view.
  std::string out_path, model_path, view_path;
  /// Output size in pixels.
  uint32_t width = kScreenshotDefaultWidth, height = kScreenshotDefaultHeight;
  bool canvas_only = false;  // only the graph canvas (+ minimap), no chrome
  bool fit = false;          // fit the graph even if the view file stores a camera
  bool home = false;         // the view a freshly opened model shows, at 100%
  NodeContentOptions node_content;  // what node boxes show
  bool dark_theme = true;
  /// Seconds before the capture gives up.
  uint32_t timeout_s = kScreenshotDefaultTimeoutS;
  bool use_layout_cache = true;  // --no-layout-cache clears this
};

/// The outcome of parsing a screenshot invocation.
struct ScreenshotArgs {
  ScreenshotOptions options;  ///< meaningful only when status is Ok
  ScreenshotExit status = ScreenshotExit::Ok;
  std::string error;  ///< one line, no prefix; empty when status is Ok
  /// `--help`/`-h` was given. Only set with status Ok, and then nothing in
  /// `options` is meaningful.
  bool help = false;
};

/// True iff some argv[i], i >= 1, is `--screenshot` or starts with
/// `--screenshot=`. main() checks this first, so every other mode is untouched.
bool wants_screenshot(int argc, char** argv);

/// The first argument that selects a different mode, as written (`--report`,
/// `--bench`, `query`, `mcp`, ...), or "". Screenshot mode refuses the
/// combination; `--report` would otherwise silently win.
std::string screenshot_conflict(int argc, char** argv);

/// Parse argv[1..argc) into a capture request. Never throws and never touches
/// the filesystem. On any problem status is Usage; `--help` before a `--` wins
/// over every other problem. Check `status` before using `options`.
ScreenshotArgs parse_screenshot_args(int argc, char** argv);

/// Parse `WxH`: 1..5 ASCII digits per side, no sign, space or exponent, each side
/// in [kScreenshotMinSide, kScreenshotMaxSide]. The digit count is capped before
/// conversion, so it cannot overflow. Leaves both outputs untouched on failure.
bool parse_screenshot_size(std::string_view text, uint32_t& width, uint32_t& height);

/// Make every path absolute and validate it against the filesystem, with
/// error_code overloads only. MUST run before glfwInit: GLFW chdirs into
/// Contents/Resources inside a macOS bundle, which would break relative paths.
///
/// Output parent must exist and be a directory, the output must not be one, and
/// an existing output is replaced only if it already is a PNG (so swapped
/// arguments cannot clobber the model). Model must exist; a directory is fine
/// (.mlpackage, saved_model/). View must be a regular file.
ScreenshotArgs resolve_screenshot_paths(ScreenshotOptions options);

// --- The capture gate ----------------------------------------------------------

/// "Is the model finished loading, and is there something to draw?" Decided from
/// pool quiescence, not LoadStage labels, which have been wrong before.
enum class CaptureGate : uint8_t {
  Wait,        ///< work queued, running or undrained: keep pumping
  Ready,       ///< capture
  LoadFailed,  ///< the load failed, or ended with no model or layout
  NoCanvas,    ///< --canvas-only on a weights-only model
  EmptyGraph,  ///< a graph with zero display nodes
};

/// Snapshot of the session state the gate decides from.
struct CaptureGateInputs {
  bool load_failed;  // session.stage() == LoadStage::Failed
  bool jobs_idle;    // tab JobSystem::idle(), sampled AFTER session.update()
  bool has_model;    // session.model() != nullptr
  bool has_graph;    // session.has_graph()
  bool has_layout;   // session.layout() != nullptr
  bool layout_empty;  // meaningful only when has_layout
  bool canvas_only;
};

/// First match wins: load_failed, then a busy pool (Wait), then no model, then
/// canvas_only without a graph, then a missing layout, then an empty one, else
/// Ready. The no-model and no-layout cases are defensive: idle without a failure
/// should not happen.
CaptureGate capture_gate(const CaptureGateInputs& in);

// --- Pixels --------------------------------------------------------------------

/// Flip glReadPixels' bottom-up RGBA into the top-down RGB a PNG wants, dropping
/// alpha. False (and `out` untouched) when a side is 0, w*h*4 saturates, or
/// src_len < w*h*4.
bool rgba_bottom_up_to_rgb_top_down(const uint8_t* src, size_t src_len,
                                    uint32_t w, uint32_t h, std::vector<uint8_t>& out);

/// True iff the first 8 bytes are the PNG signature.
bool is_png_signature(const uint8_t* data, size_t len);

// --- The output file -----------------------------------------------------------

/// May a capture write to `path`? The one rule behind both the up-front check and
/// the re-check before the rename: a directory, a non-regular file, or an
/// existing non-PNG is refused (swapped arguments, a model, notes); anything else
/// is allowed. A symlink is judged by its target, but replacing it replaces the
/// LINK, never the file it points at.
bool screenshot_output_replaceable(const std::string& path, std::string& error);

/// Create a new file for binary writing, failing with EEXIST if anything at all
/// is already there, including a symlink (live or dangling), which is never
/// opened through. Public so the temp-file step can be tested. The caller
/// fclose()s the stream.
std::FILE* open_new_file_exclusive(const std::filesystem::path& p, int& err);

/// Write a complete PNG to `path` atomically, never following a planted link.
/// The bytes go to an exclusively created temp file in the same directory, and
/// `path` is re-checked before a single rename(2) replaces it, so a failure never
/// truncates a good PNG or leaves a partial file. Never throws.
bool write_screenshot_png(const std::string& path, const uint8_t* png, size_t len,
                          std::string& error);

/// The name a capture draws for a model path: the final component, ignoring a
/// trailing separator as on a `.mlpackage/` bundle. The absolute path loads the
/// model but is never drawn; it would leak the user's directory layout into
/// public screenshots.
std::string screenshot_display_name(const std::string& model_path);

}  // namespace netvis
