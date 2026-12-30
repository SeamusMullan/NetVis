// SPDX-License-Identifier: Apache-2.0
// core/JsonNesting.h — brace/bracket nesting pre-scan for untrusted JSON text.
//
// nlohmann::json::parse is recursive and has no depth limit of its own, so a file
// that is nothing but `[[[[...` can overflow the stack. Callers that parse JSON
// from an untrusted file run this scan FIRST and refuse the file when it fails.
// Promoted from the plugin-manifest loader (declarative/Manifest.cpp) so the
// .netvis-view reader (#170) shares exactly the same check.
#pragma once

#include <cstddef>
#include <string_view>

namespace netvis {

/// False when the text nests more than `max_depth` objects/arrays deep. Brackets
/// inside string literals do not count and an unbalanced closer never drives the
/// depth negative; this is a cheap pre-filter, not a validator.
///
/// `allow_comments` MUST match how the text is parsed. A caller using nlohmann's
/// `ignore_comments = true` must pass true: a quote inside a comment would otherwise
/// flip this scan into string mode, so the real brackets after it go uncounted and a
/// deep document passes here to overflow the stack later.
inline bool json_nesting_ok(std::string_view text, int max_depth, bool allow_comments = false) {
  int depth = 0;
  bool in_str = false, esc = false;
  const size_t n = text.size();
  for (size_t i = 0; i < n; ++i) {
    const char c = text[i];
    if (in_str) {
      if (esc) esc = false;
      else if (c == '\\') esc = true;
      else if (c == '"') in_str = false;
      continue;
    }
    if (allow_comments && c == '/' && i + 1 < n) {
      if (text[i + 1] == '/') {
        // Same terminators as nlohmann's lexer: newline, carriage return, NUL.
        i += 2;
        while (i < n && text[i] != '\n' && text[i] != '\r' && text[i] != '\0') ++i;
        continue;  // the terminator itself is whitespace (or ends the scan)
      }
      if (text[i + 1] == '*') {
        // To the closing "*/". An unterminated comment (or a NUL in one) is a parse
        // error for nlohmann, so there is nothing left to count.
        const size_t end = text.find("*/", i + 2);
        if (end == std::string_view::npos) return true;
        i = end + 1;
        continue;
      }
    }
    if (c == '"') in_str = true;
    else if (c == '{' || c == '[') { if (++depth > max_depth) return false; }
    else if (c == '}' || c == ']') { if (depth > 0) --depth; }
  }
  return true;
}

}  // namespace netvis
