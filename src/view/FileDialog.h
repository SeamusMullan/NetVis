// SPDX-License-Identifier: Apache-2.0
#pragma once
// Native file chooser (spec §8.7), non-blocking.
//
// The old path called tinyfiledialogs straight from the frame callback. On Linux
// that popen()s a shell running `zenity ...` and blocks until the user answers —
// so GLFW stops pumping events, the window never repaints and the WM greys it
// out as "not responding". This wrapper instead spawns the desktop's own chooser
// (zenity / kdialog / qarma / matedialog / yad — whichever the session has) in a
// child process on a worker thread, and the caller polls once per frame.
//
// macOS and Windows keep tinyfiledialogs: their native choosers are main-thread
// only and already modal-but-responsive, so there the answer is ready on the
// first poll().

#include <algorithm>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "parsers/Parser.h"

namespace netvis {

/// Pure path/filter helpers, in the header rather than the .cpp so netvis_tests
/// can exercise them: FileDialog.cpp is GUI/platform code linked into `netvis` only.
namespace detail {

inline bool is_path_separator(char c) { return c == '/' || c == '\\'; }

/// Drop trailing separators so a picked `.mlpackage/` matches what drag-and-drop
/// gives; a bare root ("/" or "C:\") is kept as is.
inline std::string strip_trailing_separators(std::string s) {
  while (s.size() > 1 && is_path_separator(s.back())) {
    if (s.size() == 3 && s[1] == ':') break;  // "C:\" is a root; "C:" is not
    s.pop_back();
  }
  return s;
}

/// Last path component, ignoring trailing separators. The returned view aliases
/// `path`, which must outlive it.
inline std::string_view basename_of(std::string_view path) {
  size_t end = path.size();
  while (end > 0 && is_path_separator(path[end - 1])) --end;
  path = path.substr(0, end);
  const size_t slash = path.find_last_of("/\\");
  return slash == std::string_view::npos ? path : path.substr(slash + 1);
}

/// First line only (a chooser prints one path per line; we never ask for
/// multi-select), with any trailing CR or space removed.
inline std::string first_line(std::string s) {
  const size_t nl = s.find('\n');
  if (nl != std::string::npos) s.resize(nl);
  while (!s.empty() && (s.back() == '\r' || s.back() == ' ')) s.pop_back();
  return s;
}

/// "*.png" -> ".png"; empty when the pattern is not a simple suffix glob.
inline std::string suffix_of(const std::string& pattern) {
  if (pattern.size() < 3 || pattern.compare(0, 2, "*.") != 0) return {};
  if (pattern.find_first_of("*?[", 2) != std::string::npos) return {};
  return pattern.substr(1);
}

/// A Save chooser hands back exactly what the user typed; apply the first filter's
/// suffix when the name has none, so "diff" becomes "diff.md" and the export
/// writers, which key off the caller's format, still get an extension.
inline std::string apply_default_extension(
    std::string path, const std::vector<std::string>& patterns) {
  if (path.empty() || patterns.empty()) return path;
  const size_t slash = path.find_last_of('/');
  const size_t name = slash == std::string::npos ? 0 : slash + 1;
  if (path.find('.', name) != std::string::npos) return path;
  return path + suffix_of(patterns.front());
}

/// "*.onnx" -> "*.[oO][nN][nN][xX]": the GTK/Qt choosers match case-sensitively
/// while detection lowercases, so "Model.ONNX" would be hidden. Anything that is
/// not a simple suffix glob is returned unchanged.
inline std::string case_folded_glob(const std::string& pattern) {
  if (suffix_of(pattern).empty()) return pattern;
  std::string out = "*.";
  for (size_t i = 2; i < pattern.size(); ++i) {
    const char c = pattern[i];
    const bool upper = c >= 'A' && c <= 'Z';
    const bool lower = c >= 'a' && c <= 'z';
    if (upper || lower) {
      const char lo = upper ? static_cast<char>(c - 'A' + 'a') : c;
      out += '[';
      out += lo;
      out += static_cast<char>(lo - 'a' + 'A');
      out += ']';
    } else {
      out += c;
    }
  }
  return out;
}

// Space-separated glob list. Open folds case; Save never does: KDE's KFileWidget
// (kdialog, qarma) skips patterns holding '[' when it picks the extension to
// append and when it checks for overwrite, so a folded "*.[nN][pP][yY]" would
// replace an existing "w.npy" without a prompt. apply_default_extension adds the
// suffix afterwards instead.
inline std::string helper_globs(const std::vector<std::string>& patterns,
                                bool open) {
  std::string out;
  for (const std::string& p : patterns) {
    if (!out.empty()) out += ' ';
    out += open ? case_folded_glob(p) : p;
  }
  return out;
}

// kdialog takes ONE newline-separated argument. Open uses Qt's
// "Description (globs)" plus an "All files" entry, because kdialog turns every
// '|' into a newline: KDE-style "globs|Description" would split into two filters.
// Save keeps the single "globs|Description" filter.
inline std::string kdialog_filter(const std::string& globs,
                                  const std::string& description, bool open) {
  if (!open) return globs + "|" + description;
  return description + " (" + globs + ")\nAll files (*)";
}

/// Repeated --file-filter arguments for the zenity family: the model filter, plus
/// an "All files" entry on Open only.
inline std::vector<std::string> zenity_filters(const std::string& globs,
                                               const std::string& description,
                                               bool open) {
  std::vector<std::string> out;
  if (globs.empty()) return out;
  out.push_back("--file-filter=" + description + " | " + globs);
  if (open) out.emplace_back("--file-filter=All files | *");
  return out;
}

}  // namespace detail


/// Extensions the Open choosers offer that detect_format() does not act on:
/// "mlpackage" is a CoreML bundle (a directory engine/ModelPath resolves) which
/// macOS choosers can still pick as one file. GTK/Qt/Win32 cannot select it.
inline constexpr std::string_view kDialogOnlyExtensions[] = {"mlpackage"};

/// Every extension the Open choosers offer: the detector's own table
/// (kExtensionFormats) in table order, then kDialogOnlyExtensions. There is no
/// second hand-kept list, so a format that parses cannot be unpickable.
inline std::vector<std::string_view> openable_extensions() {
  std::vector<std::string_view> out;
  out.reserve(std::size(kExtensionFormats) + std::size(kDialogOnlyExtensions));
  for (const ExtensionFormat& e : kExtensionFormats) out.push_back(e.ext);
  for (const std::string_view ext : kDialogOnlyExtensions) {
    if (std::find(out.begin(), out.end(), ext) == out.end()) out.push_back(ext);
  }
  return out;
}

/// First filter in the chooser; macOS's chooser takes types only and shows neither
/// this label nor an "All files" fallback.
inline constexpr const char* kOpenFilterDescription = "All supported models";

/// openable_extensions() as chooser globs ("*.onnx"), in the same order.
inline std::vector<std::string> openable_patterns() {
  std::vector<std::string> out;
  for (const std::string_view ext : openable_extensions()) {
    out.push_back("*." + std::string(ext));
  }
  return out;
}

/// One in-flight native file chooser, polled once per frame.
class FileDialog {
 public:
  /// Whether the chooser opens an existing file or picks a save path.
  enum class Mode { Open, Save };

  FileDialog() = default;
  /// Starts the chooser immediately. `patterns` are globs ("*.onnx"); on Save the
  /// first pattern's extension is appended to a bare name. `default_path` seeds the
  /// file name (Save) or the start folder (Open).
  FileDialog(Mode mode, const std::string& title, const std::string& default_path,
             const std::vector<std::string>& patterns,
             const std::string& filter_description);

  /// Ask any running chooser to quit and abandon it.
  ~FileDialog();
  FileDialog(FileDialog&&) noexcept = default;
  FileDialog& operator=(FileDialog&&) noexcept = default;
  /// Not copyable: the chooser state is shared with a worker thread.
  FileDialog(const FileDialog&) = delete;
  FileDialog& operator=(const FileDialog&) = delete;

  /// True while a chooser is running.
  bool in_flight() const { return state_ != nullptr; }

  /// Non-blocking; call once per frame. Returns true exactly once, on the frame the
  /// chooser closes; *out is the picked path, or empty when the user cancelled.
  bool poll(std::string* out);

 private:
  // Shared with the (detached) worker thread, defined in the .cpp. Held by
  // shared_ptr so destroying the FileDialog never waits for an unanswered chooser:
  // the destructor asks the helper to quit and walks away.
  struct State;
  std::shared_ptr<State> state_;  // owns the block shared with the worker
};

/// False only on Linux with no chooser binary installed; call sites turn it into a
/// toast instead of opening a dialog that can never appear.
bool file_dialog_available();

/// One in-flight chooser plus a caller-chosen tag, so a draw function can start a
/// dialog on click and finish the work a few frames later. Hold it as a
/// function-local static.
class DeferredFileDialog {
 public:
  /// No-op while a chooser is already up (a second would race the first). `tag` is
  /// handed back by ready().
  void start(FileDialog::Mode mode, const std::string& title,
             const std::string& default_path,
             const std::vector<std::string>& patterns,
             const std::string& filter_description, int tag = 0);

  /// True while a chooser is up.
  bool busy() const { return active_; }

  /// True once, on the frame the chooser closes with a pick; cancellation clears
  /// the request and returns false. `tag` receives the value passed to start().
  bool ready(std::string* out, int* tag = nullptr);

 private:
  FileDialog dialog_;   // the chooser this wrapper owns
  bool active_ = false; // true while a chooser is up
  int tag_ = 0;         // tag handed back by ready()
};

}  // namespace netvis
