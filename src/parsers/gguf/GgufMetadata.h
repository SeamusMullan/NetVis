// SPDX-License-Identifier: Apache-2.0
// parsers/gguf/GgufMetadata.h — #44: well-known GGUF KV grouping (view-facing).
//
// The GGUF parser already drops EVERY key/value pair into Model::metadata
// (GgufParser.cpp; arrays summarized). The Properties panel renders that table
// verbatim. This helper is the #44 value-add: it pulls the important keys
// (arch / quant / rope / attention / context length / block count, …) out of
// that flat table into a small set of LABELLED, GROUPED summary rows so a reader
// sees the model's shape at a glance, with the full KV table still below.
//
// PURE + read-only over Model::metadata (StringId -> model.str()). Lives in the
// parser module (compiled into netvis_core) rather than src/view/ so it is unit
// testable — the headless test target links netvis_core, not the GUI. The GGUF
// architecture prefix (e.g. "llama.", "qwen2.") is dynamic, so classification is
// pattern-based (".attention.", ".rope.", the "general." namespace) rather than
// a hard-coded key list; unknown architectures still group correctly.
#pragma once

#include <string>
#include <vector>

#include "ir/IR.h"

namespace netvis::gguf {

/// One summary row: a short label (the GGUF namespace/arch prefix stripped) and
/// the resolved value string exactly as the parser stored it.
struct GgufSummaryItem {
  std::string label;  ///< Short label, with the arch prefix stripped.
  std::string value;  ///< Value text exactly as the parser stored it.
};

/// A titled bucket of related rows (e.g. "General", "Attention", "RoPE").
struct GgufSummaryGroup {
  std::string title;                  ///< Section title, e.g. "Attention".
  std::vector<GgufSummaryItem> items;  ///< Rows in this bucket, in order.
};

/// Group the well-known GGUF keys of `model` into labelled rows. Empty when the
/// model is not GGUF (format_name != "GGUF") or carries none of the recognised
/// keys, so a caller can skip the section outright. Groups come in a stable order
/// with empty groups omitted; a key absent from the file simply yields no row.
std::vector<GgufSummaryGroup> summarize_gguf_metadata(const ir::Model& model);

}  // namespace netvis::gguf
