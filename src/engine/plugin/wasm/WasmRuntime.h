// SPDX-License-Identifier: Apache-2.0
// engine/plugin/wasm/WasmRuntime.h — runtime-agnostic WASM sandbox wrapper
// (v0.6.0 Increment 3, #10).
//
// Wraps the wasm3 interpreter behind a thin, runtime-AGNOSTIC surface so wasmtime
// is a later drop-in (design §Q4). Enforces the sandbox: a linear-memory cap and a
// STEP/DEADLINE cap (via a strong m3_Yield override + the loop-backedge patch) so a
// hostile or buggy module that loops or over-allocates is trapped and the plugin is
// disabled — the app always survives. NO host import returns a decoded weight
// buffer (the zero-payload thesis is a property of the exposed import SET, enforced
// in WasmHost.cpp): a parser plugin can only DECLARE a tensor by offset+len.
//
// Compiles to safe no-ops when NETVIS_ENABLE_WASM is undefined.
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace netvis::plugin::wasm {

/// Sandbox limits. Defaults are deliberately small — a plugin is metadata-scale.
struct SandboxLimits {
  uint32_t max_memory_pages = 256;   // 256 * 64KiB = 16 MiB linear-memory cap
  uint64_t max_steps = 200'000'000;  // fuel: yield-check decrements; 0 => trap
  /// false: the start section and the call each get max_steps. true: they draw on one
  /// budget (an ABI probe sets this).
  bool share_start_budget = false;
};

/// Step budget of an ABI probe, shared by the module's start section and its version
/// export. A probe runs on the UI thread, so it must not inherit the run budget (up to
/// 200M steps). Bounds STEPS, not wall-clock: bulk-memory work can still stretch a probe
/// to seconds (#182).
inline constexpr uint64_t kAbiProbeStepBudget = 50'000;
// Far below every budget a facet runs under (the smallest, the parser sniff, is
// 500,000 steps; the op handler gets 2,000,000 and parse/run the 200M ceiling).
static_assert(kAbiProbeStepBudget * 100 <= SandboxLimits{}.max_steps,
              "the ABI probe budget must stay far below the run budget");

/// The limits one ABI probe runs under: the facet's memory cap with the shared probe
/// step budget.
inline SandboxLimits abi_probe_limits(uint32_t max_memory_pages) {
  SandboxLimits lim;
  lim.max_memory_pages = max_memory_pages;
  lim.max_steps = kAbiProbeStepBudget;
  lim.share_start_budget = true;
  return lim;
}

/// Outcome of a sandboxed run.
enum class RunStatus : uint8_t {
  Ok,  ///< ran to completion
  Trap,  ///< wasm trap (OOB, unreachable, div-0, ...) — plugin survives-safe
  FuelExhausted,  ///< step cap hit (runaway loop/recursion killed)
  LoadError,  ///< module failed to parse/load/link
  Disabled,  ///< built without NETVIS_ENABLE_WASM
};

/// Result of one sandboxed run: how it ended and why.
struct RunResult {
  RunStatus status = RunStatus::Disabled;  ///< How the run ended.
  std::string message;   ///< human-readable (trap text / link error)
  /// LoadError only: the named export does not exist at all, as opposed to existing with
  /// the wrong signature or failing to compile. Decided by has_export(), never from the
  /// error text, which cannot tell the two apart.
  bool export_missing = false;
};

/// A loaded, sandboxed WASM module instance. One instance per run (fresh state, no
/// cross-call leakage). Move-only. Construction loads+links; call() runs an export.
class WasmModule {
 public:
  ~WasmModule();
  WasmModule(WasmModule&&) noexcept;
  WasmModule& operator=(WasmModule&&) noexcept;
  WasmModule(const WasmModule&) = delete;  // one instance per run
  WasmModule& operator=(const WasmModule&) = delete;

  bool loaded() const { return impl_ != nullptr; }

  /// Call an export taking no args and returning an i32 status (0=ok). Host imports are
  /// bound at load (WasmHost); a runaway module returns FuelExhausted, never hangs.
  RunResult call_i32(const char* export_name, int32_t* out_ret);

  /// True when the module exports this name, read straight off the module: it neither
  /// compiles anything nor runs the start section, so "absent" never means "present but
  /// broken".
  bool has_export(const char* export_name) const;

  /// The instance's linear memory, or nullptr/0 when absent.
  uint8_t* memory(uint32_t* out_size);

  /// Function imports no host answers, as "module.name" strings; call after the link
  /// step. Names both a missing host function and a signature mismatch, either of which
  /// would otherwise surface only when the entry point that reaches it is called.
  std::vector<std::string> unresolved_imports() const;

  /// Opaque native handles for the host-linking TU (WasmHost.cpp); nullptr when built
  /// without WASM. Typed void* so this header stays free of wasm3 types.
  void* raw_module() const;
  void* raw_runtime() const;

 private:
  friend class WasmEngine;
  /// Construct an unloaded module; WasmEngine::load fills it in.
  WasmModule() = default;
  /// Runtime-specific state, defined in the .cpp.
  struct Impl;
  std::unique_ptr<Impl> impl_;  ///< Runtime-specific state; null when unloaded.
};

/// What a module says about the ABI it was built against: the result of calling its
/// `netvis_<facet>_abi_version` export. The version policy lives with each facet (op and
/// parser refuse a missing export; pass reads it as a pre-negotiation v1 plugin).
struct AbiDeclaration {
  bool declared = false;         ///< the export exists and returned
  bool export_missing = false;   ///< export absent (vs. present but failing)
  bool fuel_exhausted = false;   ///< start section or export ran out of steps
  uint32_t version = 0;          ///< declared version; 0 when !declared
  std::string message;           ///< why it was not read, when !declared
};

/// Call a module's ABI-version export and record what it declared.
inline AbiDeclaration read_abi_declaration(WasmModule& mod, const char* export_name) {
  AbiDeclaration d;
  int32_t v = -1;
  RunResult r = mod.call_i32(export_name, &v);
  if (r.status == RunStatus::Ok) {
    d.declared = true;
    d.version = v < 0 ? 0u : static_cast<uint32_t>(v);
  } else {
    d.export_missing = r.export_missing;
    d.fuel_exhausted = (r.status == RunStatus::FuelExhausted);
    d.message = r.message;
  }
  return d;
}

/// The outcome of loading a module once and asking whether THIS host can honour it: it
/// loads, every import it declares is bound, and it declares the ABI version the host
/// speaks. Taken when an adapter is built, so api_version() reports what was declared.
struct WasmAbiProbe {
  bool loaded = false;    ///< parsed, instantiated and linked
  AbiDeclaration abi;     ///< what it declared
  std::vector<std::string> unresolved_imports;  ///< imports no host answers
  std::string message;    ///< load failure text, when !loaded

  /// True when this host can run the module at the given ABI version.
  bool compatible(uint32_t host_version) const {
    return loaded && abi.declared && abi.version == host_version &&
           unresolved_imports.empty();
  }
  /// The version an adapter reports through api_version(): what the module declared when
  /// that differs from the host's, and 0 ("not speakable") when it declared the host's
  /// version but cannot run here.
  uint32_t reported_version(uint32_t host_version) const {
    if (compatible(host_version)) return host_version;
    if (loaded && abi.declared && abi.version != host_version) return abi.version;
    return 0;
  }
  /// Why a loader refuses the module; empty when compatible.
  std::string refusal(uint32_t host_version, const char* abi_export) const {
    if (compatible(host_version)) return {};
    if (!loaded) return "module failed to load: " + message;
    if (!abi.declared) {
      if (abi.fuel_exhausted) {
        // The probe is bounded so that loading a plugin cannot hang the app.
        return "module exceeded the ABI probe budget (" +
               std::to_string(kAbiProbeStepBudget) + " steps): its start section and `" +
               abi_export + "` must finish within it together";
      }
      if (!abi.export_missing) {
        // Present but unusable (traps, will not compile, wrong signature): not the
        // same as a module that never declared a version. wasm3 runs the start
        // section inside the export's lookup, so a trap there reaches us as this
        // export failing; name both rather than send the author to the wrong one.
        return std::string("module's start section or `") + abi_export +
               "` export failed (" + abi.message + "); this NetVis speaks ABI v" +
               std::to_string(host_version);
      }
      return std::string("module does not declare an ABI version (no usable `") +
             abi_export + "` export); this NetVis speaks ABI v" +
             std::to_string(host_version);
    }
    if (abi.version != host_version) {
      return "module declares ABI v" + std::to_string(abi.version) +
             "; this NetVis speaks ABI v" + std::to_string(host_version);
    }
    std::string list;
    for (const std::string& u : unresolved_imports) {
      if (!list.empty()) list += ", ";
      list += u;
    }
    return "module imports host functions this NetVis does not provide (or declares "
           "them with a different signature): " + list;
  }
};

/// Process-wide engine: owns the wasm3 environment. Thread-compat: build one module
/// per parse/pass call on the worker thread; do not share a WasmModule across threads.
class WasmEngine {
 public:
  /// The process-wide engine instance, created on first use.
  static WasmEngine& instance();

  /// Load a .wasm image (bytes copied). On failure returns a module with loaded()==false
  /// and a message; `host_ctx` is threaded to the host imports.
  WasmModule load(const std::vector<uint8_t>& wasm, const SandboxLimits& lim,
                  void* host_ctx, RunResult* out_err);

  /// Whether this build can run WASM plugins.
  bool enabled() const;   // false if built without NETVIS_ENABLE_WASM

  /// Process-wide lock serialising ALL load/link/call access: wasm3's IM3Environment is
  /// shared mutable state (m3_ParseModule mutates env->funcTypes) and fuel is
  /// thread-local, so two sandbox entries must not race. Hold it across the whole
  /// load()+link+call_i32() sequence; not recursive (no nested sandbox entry).
  std::mutex& lock() { return call_mutex_; }

 private:
  WasmEngine();
  ~WasmEngine();
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::mutex call_mutex_;   // see lock()
};

}  // namespace netvis::plugin::wasm
