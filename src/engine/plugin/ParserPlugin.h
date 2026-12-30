// SPDX-License-Identifier: Apache-2.0
// engine/plugin/ParserPlugin.h — FROZEN parser-extension ABI (v0.6.0, issue #7).
//
// A ParserPlugin turns one whole file into an ir::Model, run ONCE on a worker
// thread. Built-in parsers (onnx/tflite/.../coreml) register as ParserPlugins on
// the SAME path a WASM parser would (dogfood). The WASM backend supplies an
// ADAPTER implementing this interface and marshalling across wasm3; no C++ object
// crosses the sandbox. Signature MIRRORS the real, precedent-frozen parser form
// `Result<ir::Model> parse(const MappedFile&, ProgressSink&)` — there is no
// HostFileView/ModelBuilder/ParseResult in the codebase; inventing them would fork
// every existing parser. [plan-correction]
//
// ZERO-PAYLOAD OBLIGATION (frozen contract, tested per plugin): the returned Model
// carries only TensorRef{offset,len,...} — the IR has NO decoded-payload field, so
// a plugin structurally cannot inject weight buffers into the view. A WASM parser's
// host_read_range is confined to declared-structure ranges and REJECTED (or marks
// the payload counter) on any read overlapping a recorded tensor range; the
// payload_read_counter()==0 test remains meaningful only because the HOST, not the
// plugin, owns that marking. See docs/v0.6.0-design.md Part 5.2.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "core/JobSystem.h"    // ProgressSink
#include "core/MappedFile.h"   // MappedFile
#include "core/Result.h"       // Result<T>
#include "ir/IR.h"             // ir::Model
#include "parsers/Parser.h"    // Format

namespace netvis::plugin {

/// ABI version a parser plugin must report from api_version().
inline constexpr uint32_t kParserPluginAbiVersion = 1;

/// Turns one whole file into an ir::Model; run ONCE on a worker thread. Built-ins
/// register on the same path a WASM parser would, and the WASM adapter marshals
/// across wasm3, so no C++ object crosses the sandbox.
class ParserPlugin {
 public:
  virtual ~ParserPlugin() = default;

  /// The Format this plugin emits. A third-party format absent from the APPEND-ONLY
  /// Format enum returns Format::Unknown and self-labels via ir::Model::format_name;
  /// the enum is NEVER renumbered or extended per plugin.
  virtual Format format() const = 0;
  /// Human-readable parser name for UI and logs.
  virtual std::string_view display_name() const = 0;

  /// CONTENT sniff over the WHOLE mapped file (EOCD at the file end, HDF5 probes to
  /// offset 8192, SafeTensors u64-len+JSON) — not a bounded head buffer. Pure,
  /// bounded, no payload read.
  virtual bool can_parse(const MappedFile& file,
                         const std::string& ext_hint) const = 0;

  /// Lower = sniffed earlier; reproduces detect_format's fixed order. User plugins
  /// default BELOW built-ins so a plugin cannot hijack a known format.
  virtual int priority() const = 0;

  /// Whole file -> ir::Model, identical to every existing parser: records offset+len
  /// only (inv 3), errors on malformed input (inv 5), never throws.
  virtual Result<ir::Model> parse(const MappedFile& file,
                                  ProgressSink& progress) const = 0;

  /// Must equal kParserPluginAbiVersion, else the plugin is refused.
  virtual uint32_t api_version() const = 0;
};

}  // namespace netvis::plugin
