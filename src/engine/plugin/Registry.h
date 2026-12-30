// SPDX-License-Identifier: Apache-2.0
// engine/plugin/Registry.h — FROZEN registry spine (v0.6.0, issue #7 / Increment 1).
//
// Immutable-snapshot, lock-free reads. Reads come from BOTH the worker thread
// (CostModel + infer_shapes_ext run as jobs) and the UI thread (per-frame color)
// concurrently, so the active table is a shared_ptr<const RegistryTable> swapped
// atomically on the rare user-driven reload (plugin enable/disable). Handlers are
// owned by unique_ptr and looked up ONCE PER OP-TYPE (hoisted), never copied per
// node — no std::function-copy cost on the 3095-node hot path.
//
// See docs/v0.6.0-design.md Part 2.4 + Part 3.3 (two-tier resolution + hoist).
#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/MappedFile.h"
#include "engine/plugin/OpHandler.h"
#include "engine/plugin/ParserPlugin.h"
#include "engine/plugin/PassPlugin.h"
#include "parsers/Parser.h"          // Format

namespace netvis::plugin {

/// Exact-tier registry key: strip the domain (keep the last dot-segment) and
/// lowercase ("com.microsoft.QLinearConv" -> "qlinearconv"). Byte-identical to
/// CostModel's norm_op, so built-in dispatch and registry lookup share one key.
std::string normalize_op_key(std::string_view op);

/// Color category of a node, from the winning handler's category(). With no user
/// plugins this equals categorize_op. Only view sites come here; layout predictors
/// call categorize_op directly, so a plugin category can never shift the layout.
OpCategory resolve_category(const ir::Model& model, const ir::Graph& g,
                            const ir::Node& node);

/// Backend tier, the primary key of the override order: higher wins.
enum class Origin : uint8_t { Builtin = 0, Declarative = 1, Wasm = 2 };

/// The handler that wins for one normalized op key, plus where it came from.
struct OpResolution {
  const OpHandler* handler = nullptr;   // never null for a resolved op
  Origin           origin  = Origin::Builtin;
  bool             overrides_builtin = false;  // a user handler shadows a builtin key
  std::string_view plugin_name;                // "" for builtin
};

/// Immutable snapshot of the registered handlers and their backing storage.
struct RegistryTable {
  /// Exact-op tier: normalized key -> winning user handler. The built-in is not
  /// in here; it is the catch-all below.
  std::unordered_map<std::string, OpResolution> op_by_key;   // owns key strings
  const OpHandler* builtin_op = nullptr;  // answers EVERY op; honest-unknown lives here
  std::vector<const ParserPlugin*> parsers;                  // sorted by priority()
  std::unordered_map<std::string, const PassPlugin*> passes; // display_name -> pass

  std::vector<std::unique_ptr<OpHandler>>     op_storage;
  std::vector<std::unique_ptr<ParserPlugin>>  parser_storage;
  std::vector<std::unique_ptr<PassPlugin>>    pass_storage;
  /// Backing for OpResolution::plugin_name string_views: a deque keeps element
  /// addresses stable across growth, where a vector would dangle.
  std::deque<std::string> plugin_names;
};

/// The process-wide handler registry: lock-free reads, atomic swap on the rare
/// user-driven reload. Handlers are owned by unique_ptr and looked up once per
/// op-type, never copied per node.
class Registry {
 public:
  static Registry& instance();                              // Meyers singleton
  /// Immutable snapshot, taken under a short mutex guard.
  std::shared_ptr<const RegistryTable> snapshot() const;    // mutex-guarded load

  /// Two-tier resolution: exact normalized-op key first, else the builtin
  /// category-dispatching catch-all.
  OpResolution resolve_op(std::string_view op_norm) const;

  /// A read-only context borrowing its arguments. `mmap_base` is non-null only
  /// from the shape driver, which resolves constant inputs against the mapping.
  OpContext make_context(const ir::Model&, const ir::Graph&, const ir::Node&,
                         std::string_view op_norm,
                         const uint8_t* mmap_base = nullptr,
                         uint64_t mmap_size = 0) const;

  /// Content sniff first, then a separate ext-hint fallback; Format::Unknown
  /// when neither decides.
  Format detect_format(const MappedFile&, const std::string& ext_hint) const;
  /// nullptr when no plugin claims that format.
  const ParserPlugin* parser_for_format(Format) const;

  /// Takes ownership. `norm_key` is the exact-tier key, `domain` the originating
  /// operator domain, `override_flag` true when it shadows a builtin. An
  /// api_version mismatch drops the handler outright, never half-registering it.
  void register_op_handler(std::string norm_key, std::string domain,
                           std::unique_ptr<OpHandler>, Origin, bool override_flag,
                           std::string plugin_name);
  /// Takes ownership; refused on an ABI mismatch.
  void register_parser(std::unique_ptr<ParserPlugin>);
  /// Takes ownership; refused on an ABI mismatch.
  void register_pass(std::unique_ptr<PassPlugin>);

  /// Last resort for a file no built-in format claimed: the first registered
  /// parser (priority order) whose can_parse accepts it. nullopt when none do, so
  /// the caller reports "unrecognized format"; Detect.cpp tries built-ins first.
  std::optional<Result<ir::Model>> try_unknown_parsers(
      const MappedFile& file, const std::string& ext_hint, ProgressSink& progress) const;

  /// Drop every user plugin, leaving built-ins only, so a disabled plugin becomes
  /// structurally absent from the table.
  void reset_to_builtins();

  /// Category for a WASM op type, resolved once per op-type on the worker: a
  /// handler's category() enters the sandbox, which must never happen on the
  /// render thread nor race the worker's environment. Worker-only writer.
  void warm_wasm_category(std::string_view op_norm, OpCategory cat);
  /// nullopt until the worker has warmed that op type.
  std::optional<OpCategory> cached_wasm_category(std::string_view op_norm) const;

  void reload(std::shared_ptr<const RegistryTable> next);   // guarded swap

 private:
  // NOT std::atomic<shared_ptr>: libc++ lacks that C++20 specialization and
  // static_asserts on it. Reads copy the pointer under a short lock, which is
  // negligible since resolve_op is hoisted once per op-type.
  mutable std::mutex table_mutex_;
  mutable std::shared_ptr<const RegistryTable> table_;   // lazy-inited in snapshot()

  // Separate mutex from table_mutex_, so a worker warm() never contends the
  // per-frame table reads. Cleared by reset_to_builtins, since a reload may
  // change which op-type a WASM handler answers.
  mutable std::mutex wasm_cat_mutex_;
  std::unordered_map<std::string, OpCategory> wasm_cat_;
};

}  // namespace netvis::plugin
