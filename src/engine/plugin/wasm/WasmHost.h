// SPDX-License-Identifier: Apache-2.0
// engine/plugin/wasm/WasmHost.h — capability-scoped host API + WasmPassPlugin
// (v0.6.0 #10). This is the THESIS-ENFORCEMENT surface: the set of imports a WASM
// pass plugin may call is finite and contains NO function that returns a decoded
// tensor buffer — so a plugin structurally cannot exfiltrate weight bytes to the
// view. A pass sees IR STRUCTURE (node/op counts, the CostReport scalars) and can
// only EMIT named metrics back. Coarse entry point: run(whole model) once.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "engine/CostModel.h"
#include "engine/plugin/PassPlugin.h"
#include "engine/plugin/wasm/WasmRuntime.h"
#include "ir/IR.h"

namespace netvis::plugin::wasm {

/// A WASM analysis pass exporting `run() -> i32` (0 = ok); while it runs it may call
/// the host imports to read the model and report and emit metrics. ABI: a module
/// exporting netvis_pass_abi_version must return kPassPluginAbiVersion or be refused;
/// no export means a v1 pass, still loaded, and a failing export is refused, never
/// taken for v1. That tolerance is the one place the pass facet differs.
class WasmPassPlugin final : public PassPlugin {
 public:
  WasmPassPlugin(std::string name, std::vector<uint8_t> image);
  std::string_view display_name() const override { return name_; }
  /// Once over a whole model; the emitted metrics, empty on abstain.
  PassResult run(const ir::Model& model, uint32_t graph_index,
                 const CostReport& report) const override;
  /// The version the module declared, so the Registry can drop a mismatch; 0 when
  /// it cannot run here.
  uint32_t api_version() const override {
    return probe_.reported_version(kPassPluginAbiVersion);
  }
  const WasmAbiProbe& probe() const { return probe_; }

 private:
  std::string name_;
  std::vector<uint8_t> image_;
  WasmAbiProbe probe_;
};

}  // namespace netvis::plugin::wasm
