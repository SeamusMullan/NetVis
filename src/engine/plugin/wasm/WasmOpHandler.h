// SPDX-License-Identifier: Apache-2.0
// engine/plugin/wasm/WasmOpHandler.h — WASM OpHandler adapter (Increment A, #10).
//
// The fourth OpHandler implementor (alongside Builtin/Declarative). It answers
// category/color/flops/infer_shape over a read-only OpContext by running a
// sandboxed .wasm module exporting the "netvis_op_*" entry points and reading the
// OpContext through the frozen "netvis_op" host imports (plugins/sdk/netvis_plugin.h).
//
// THREAD MODEL (design §A.1, critique-fix): a WASM handler is NEVER entered from
// resolve_category on the render thread. All sandbox work happens on the worker
// cost/shape pass and is memoized per op-type by the LEAD (see "LEAD MUST WIRE"
// below). Every WasmEngine load/call is serialized by WasmEngine::lock() (§0.3).
//
// LEAD MUST WIRE (§A.6 — deliberately NOT done here to keep TUs disjoint):
//   - CostModel.cpp / ShapeInferenceExt.cpp: on the worker pass, resolve each
//     Origin::Wasm handler ONCE per op-type and cache category/color/flops into the
//     per-op-type style/cost state the UI reads (call category()/flops()/... here).
//   - Registry.cpp resolve_category: for Origin::Wasm return the CACHED scalar,
//     never enter the sandbox from the render thread.
//   - App.cpp: call load_wasm_op_plugin() behind the Increment-C enable gate.
//   - PluginsPanel.cpp: surface WasmOpDiag (missing-export / budget-tripped / abstain).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "engine/OpCategory.h"
#include "engine/plugin/OpHandler.h"
#include "engine/plugin/wasm/WasmRuntime.h"

namespace netvis::plugin::wasm {

/// Clamp a guest-supplied category int: <0 or >Other becomes Other, so no invalid
/// enum ever reaches `1u<<cat` or kPalette[].
OpCategory clamp_category(int32_t raw);

struct WasmOpDiag {
  bool   loaded = false;         // module loaded and linked
  bool   abi_mismatch = false;   // declares a different ABI version, or none
  bool   unresolved_import = false;  // imports a host function this host lacks
  bool   missing_category = false;   // required export absent
  std::string message;           // human-readable load/abi diagnostic
};

/// Handler backed by an immutable .wasm image: each invocation builds a fresh
/// module under the engine lock, so no module is shared across threads. category()
/// is required; the rest answer honest-unknown on abstain, trap or load error.
/// api_version() reports what the MODULE declared, so Registry's version check is a
/// real gate: a mismatched or unimportable module is dropped at registration.
class WasmOpHandler final : public OpHandler {
 public:
  /// Probes the image for its ABI.
  WasmOpHandler(std::string plugin_name, std::shared_ptr<const std::vector<uint8_t>> image);
  /// Reuses an existing probe, so the loader probes once per image, not per op.
  WasmOpHandler(std::string plugin_name, std::shared_ptr<const std::vector<uint8_t>> image,
                const WasmAbiProbe& probe);

  /// Runs the module's category export; the clamped value, Other on abstain/trap.
  OpCategory  category(const OpContext& ctx) const override;
  ColorResult color(const OpContext& ctx) const override;
  FlopResult  flops(const OpContext& ctx) const override;
  ShapeResult infer_shape(const OpContext& ctx) const override;
  uint32_t    api_version() const override { return abi_version_; }  // 0 if unknown

  const WasmOpDiag& diag() const { return diag_; }

 private:
  void adopt_probe(const WasmAbiProbe& probe);

  std::string plugin_name_;
  std::shared_ptr<const std::vector<uint8_t>> image_;
  uint32_t abi_version_ = 0;    // what the module declared
  mutable WasmOpDiag diag_;     // mutable: an abstaining call records into it
};

/// Load `image` once and report whether this host can honour it as an op handler:
/// it loads, every import binds and it declares kOpHandlerAbiVersion. Takes the
/// engine lock; with WASM disabled the probe is not compatible. Never throws.
WasmAbiProbe probe_op_module(const std::vector<uint8_t>& image);

struct WasmOpDecl {
  std::string op_key;     // normalized key this handler answers for
  std::string domain;     // "" or e.g. "com.example"
  bool override_builtin = false;
};

/// Load a sidecar (plugin.json + its .wasm) and register one WasmOpHandler per
/// declared op at Origin::Wasm. Only for ENABLED plugins: the enable gate is the
/// caller's. Empty string on success, else a human-readable diagnostic.
std::string load_wasm_op_plugin(const std::string& plugin_json_path);

}  // namespace netvis::plugin::wasm
