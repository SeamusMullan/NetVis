// SPDX-License-Identifier: Apache-2.0
// engine/plugin/declarative/Manifest.h — declarative plugin loader (v0.6.0 #9).
//
// Loads a JSONC plugin manifest (one `plugin.json` per plugin dir), compiles each
// [[op]] block's flops / vars / shape expressions ONCE, and registers a
// DeclarativeOpHandler per op into the plugin Registry. Uses the already-linked
// nlohmann/json (no new dependency, design §Q1). A malformed manifest is rejected
// with a legible message; a bad op is skipped; never throws, never crashes.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "engine/plugin/PluginPrefs.h"   // PluginKind

namespace netvis::plugin {

struct LoadedOp {
  std::string op_name;        // normalized key
  std::string category;       // resolved category name, "" when defaulted
  bool overrides_builtin = false;
  bool ok = false;            // false => rejected, see error
  std::string error;          // rejection reason, when ok is false
};

struct LoadedManifest {
  std::string path;
  std::string name;
  std::string author;
  uint32_t api_version = 0;
  bool ok = false;            // false => whole file rejected (parse/api mismatch)
  std::string error;
  std::vector<LoadedOp> ops;  // one per declared op, in file order
  std::string id;             // discovery subdir name — the STABLE enable-key
  PluginKind kind = PluginKind::Declarative;  // declarative | wasm trust tier
  bool enabled = true;        // effective gate result for this session
  bool registered = false;    // did it actually reach the Registry?
};

/// Consulted once per discovered plugin, before registration. A plugin that fails it
/// is still discovered, for the panel's diagnostics, but never reaches the Registry —
/// so a disabled WASM parser's can_parse, which executes code, never runs.
using PluginGate = std::function<bool(std::string_view id, PluginKind kind)>;

/// Parse, compile and register every op in a manifest into the global Registry;
/// never throws. With `register_into` false it is a validation-only dry run.
LoadedManifest load_manifest_file(const std::string& path, bool register_into);

/// Plugin discovery directory: a CONFIG-tree sibling of layout_cache_dir(), not the
/// wipeable cache tree. Created best-effort.
std::string plugin_dir();

/// Discover and load every `<plugin_dir>/*/plugin.json` in deterministic path order,
/// caching the results for the panel. A failing plugin is discovered but left
/// structurally absent from the Registry; a .wasm sidecar registers only when the
/// gate allows AND the WASM engine is enabled. This form registers everything.
std::vector<LoadedManifest> discover_and_load_plugins();
/// Registers only what `gate` allows.
std::vector<LoadedManifest> discover_and_load_plugins(const PluginGate& gate);
/// As above, from an explicit root so tests need not touch the user config dir.
std::vector<LoadedManifest> discover_and_load_plugins(const PluginGate& gate,
                                                      const std::string& root);

/// The most recent discovery pass's results, which the Plugins panel lists; empty
/// until discovery runs.
const std::vector<LoadedManifest>& loaded_manifests();

}  // namespace netvis::plugin
