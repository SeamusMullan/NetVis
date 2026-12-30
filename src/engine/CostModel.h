// SPDX-License-Identifier: Apache-2.0
// engine/CostModel.h — static compute/memory cost analysis (v0.3.0 analyzer).
//
// DECISION (v0.3.0): NetVis moves from "see the model" to "understand its cost".
// compute_cost is a PURE headless function over an already-parsed ir::Model — it
// reads ONLY structure (resolved value shapes/dtypes + initializer metadata) and
// NEVER a tensor payload, so it upholds the zero-payload-read thesis (spec §2.1)
// and runs on a worker thread / in tests without a GUI, exactly like infer_shapes
// and GraphAdjacency. It is an ESTIMATE, best-effort: unsupported ops or
// unresolved shapes are reported honestly as flops_known=false and excluded from
// the total (never faked), mirroring shape inference's best-effort contract.
//
// Depends only on ir/IR.h. No engine/view coupling; collapse-group rollup is done
// by the caller via CollapseGroup::member_nodes (see view/CostPanel.cpp).
#pragma once

#include <cstdint>
#include <vector>

#include "engine/HeatmapGradient.h"  // HeatmapMetric (engine-leaf, only <cstdint>)
#include "engine/OpCategory.h"       // OpCategory (engine-leaf, string_view->enum)
#include "ir/IR.h"

namespace netvis {

/// Per-node cost. Every field is 0 when the cost could not be derived; check
/// flops_known before reading flops as a real value.
struct NodeCost {
  /// FLOPs. MAC=2 convention: a multiply-accumulate is 2 FLOPs, pure-elementwise
  /// ops count 1 FLOP per output element. 0 when !flops_known.
  uint64_t flops = 0;
  /// Weight/initializer ELEMENTS feeding this node; dtype-independent.
  uint64_t params = 0;
  /// Bytes of those weights: initializer.byte_len when recorded (the truth for
  /// quantized blocks), else elem_count * dtype_size.
  uint64_t weight_bytes = 0;
  /// Output activation bytes. dtype_size == 0 (quant/unknown) contributes 0.
  uint64_t act_bytes = 0;
  /// false => unsupported op, or a shape it needs is unresolved. Such a node adds
  /// 0 to total_flops and counts in (nodes_total - nodes_flops_known).
  bool flops_known = false;

  // --- v0.4.0: efficiency / arithmetic-intensity ----------------------------
  /// Activation bytes READ by this node. Per-node attribution: a value read by K
  /// consumers counts K times, so never sum these into a model-level total.
  uint64_t input_act_bytes = 0;

  /// Total forward-pass bytes touched: weight reads + activation reads + writes.
  /// Saturating (clamps UINT64_MAX); denominator of arithmetic_intensity().
  uint64_t bytes_moved() const {
    uint64_t s = weight_bytes;
    if (UINT64_MAX - s < input_act_bytes) return UINT64_MAX;
    s += input_act_bytes;
    if (UINT64_MAX - s < act_bytes) return UINT64_MAX;
    return s + act_bytes;
  }
  /// FLOP per byte moved. 0.0 when undefined — gate on intensity_known(), not on
  /// the value, to tell an honest unknown apart from a genuine 0.
  double arithmetic_intensity() const {
    if (!flops_known) return 0.0;
    uint64_t bm = bytes_moved();
    if (bm == 0) return 0.0;
    return static_cast<double>(flops) / static_cast<double>(bm);
  }
  /// True when FLOPs are known and at least one byte moves.
  bool intensity_known() const { return flops_known && bytes_moved() > 0; }
};

// --- v0.4.0: roofline classification -------------------------------------
/// Memory-bound below the machine balance point (ridge) in FLOP/byte, else
/// compute-bound. An ESTIMATE relative to a chosen balance: label it approximate.
enum class RooflineClass : uint8_t { Unknown, MemoryBound, ComputeBound };

/// Approximate machine-balance presets, not measurements. See ridge_flop_per_byte().
enum class RooflinePreset : uint8_t { Generic, CpuServer, GpuFp32, GpuTensor, MobileNpu };

/// Default ridge (Generic): a representative mixed-precision accelerator balance.
constexpr double kDefaultRidgeFlopPerByte = 40.0;

/// Approximate ridge in FLOP/byte: Generic 40, CpuServer 8, GpuFp32 13,
/// GpuTensor 200, MobileNpu 30. Pure; never throws.
double ridge_flop_per_byte(RooflinePreset p);

/// Model-level roofline verdict over the flops-known nodes at one ridge.
struct RooflineSummary {
  double ridge_flop_per_byte = kDefaultRidgeFlopPerByte;  ///< Ridge in use.
  uint64_t compute_bound_flops = 0;  // sum of flops over compute-bound nodes
  uint64_t memory_bound_flops = 0;   // sum of flops over memory-bound nodes
  uint32_t compute_bound_nodes = 0;  ///< Nodes classified compute-bound.
  uint32_t memory_bound_nodes = 0;   ///< Nodes classified memory-bound.
  /// Compute-bound share of classified FLOPs; Unknown nodes are excluded from both
  /// buckets. Guards div-by-zero to 0.0 and saturates the denominator add (both
  /// buckets can reach UINT64_MAX). Defined in the .cpp to reach TU-local safe_add.
  double compute_bound_fraction() const;
};

/// Aggregate weight usage for one dtype (quant-coverage report).
struct DTypeUsage {
  ir::DType dtype = ir::DType::Unknown;  ///< Element type described.
  uint64_t params = 0;   // element count across initializers/flat_tensors of dtype
  uint64_t bytes = 0;    // byte count across the same
};

/// The whole-graph cost report. Cheap to compute (O(V + E) arithmetic).
struct CostReport {
  /// Indexed 1:1 by IR node index. EMPTY in table mode (from_graph == false).
  std::vector<NodeCost> per_node;

  uint64_t total_flops = 0;          // sum of per_node.flops over flops_known nodes
  /// Aggregates over ALL initializers (graph mode) or flat_tensors (table mode),
  /// NOT sum(per_node.*): a shared weight counts once and an unconsumed one still
  /// counts. The model view; per_node.params is the double-counting node view.
  uint64_t total_params = 0;
  uint64_t total_weight_bytes = 0;  ///< Weight bytes, model view.
  /// Copied from ir::Model::unlocated_weights. Non-zero => total_params and
  /// total_weight_bytes are lower bounds.
  uint64_t unlocated_weights = 0;
  uint64_t peak_activation_bytes = 0;// see peak-liveness algorithm below

  uint32_t nodes_total = 0;          // == per_node.size()
  uint32_t nodes_flops_known = 0;    // (total - this) == nodes with unknown FLOPs

  /// Per-dtype weight usage, SORTED by bytes descending (ties: dtype enum order).
  std::vector<DTypeUsage> dtype_usage;

  bool from_graph = true;  // false => report built from model.flat_tensors

  /// Average bits stored per parameter; 0.0 when there are none.
  double effective_bits_per_param() const {
    if (total_params == 0) return 0.0;
    return static_cast<double>(total_weight_bytes) * 8.0 /
           static_cast<double>(total_params);
  }
  /// Weight bytes relative to fp32 (4 bytes/param); <1 means compressed.
  double size_vs_fp32() const {
    if (total_params == 0) return 0.0;
    return static_cast<double>(total_weight_bytes) /
           (static_cast<double>(total_params) * 4.0);
  }

  // --- v0.4.0: efficiency aggregates ----------------------------------------
  /// Sum of per_node.bytes_moved() over ALL nodes. An UPPER BOUND: a shared weight
  /// is re-read per consumer (opposite of total_weight_bytes) and view ops that
  /// move nothing are still counted. Saturating; 0 in table mode.
  uint64_t total_bytes_moved = 0;
  /// Same sum over flops-known nodes — the matched denominator for
  /// overall_arithmetic_intensity().
  uint64_t bytes_moved_flops_known = 0;
  /// Snapshot at kDefaultRidgeFlopPerByte; the view recomputes per preset.
  RooflineSummary roofline;

  /// Model FLOP/byte over the flops-known set (matched numerator/denominator).
  /// Guards div-by-zero -> 0.0.
  double overall_arithmetic_intensity() const {
    if (bytes_moved_flops_known == 0) return 0.0;
    return static_cast<double>(total_flops) /
           static_cast<double>(bytes_moved_flops_known);
  }
};

/// Classify one node against a ridge in FLOP/byte. Unknown when flops are unknown
/// or no bytes move — never forced into a bucket. ai >= ridge is compute-bound.
RooflineClass classify_node(const NodeCost& nc, double ridge_flop_per_byte);

/// Summary over report.per_node at a ridge. Pure, O(V), never throws; the view
/// calls it again per preset without rebuilding the report.
RooflineSummary compute_roofline(const CostReport& report, double ridge_flop_per_byte);

// --- issue #23: roofline-based per-node/model LATENCY estimate --------------
// A first-order, ORDER-OF-MAGNITUDE time estimate from the roofline model:
//   time = max(flops / peak_flops_per_s, bytes_moved / bandwidth_bytes_per_s).
// This is NOT a measurement — it assumes perfect overlap of compute and memory
// and a fixed datasheet peak, so it will be optimistic vs. a real run. Label it
// an estimate in any UI. All functions are PURE over shapes/dtypes already in the
// CostReport (zero payload reads) and never throw / never divide by zero.

/// Returned by estimate_latency_s when latency is UNKNOWN. Negative so callers gate
/// with `(lat < 0.0)`; a real latency is always >= 0.
constexpr double kLatencyUnknown = -1.0;

/// Representative datasheet-ESTIMATE peak in FLOP/s under MAC=2, always > 0:
/// Generic ~10, CpuServer ~1, GpuFp32 ~15, GpuTensor ~300, MobileNpu ~5 TFLOP/s.
/// Order-of-magnitude numbers, NOT measurements.
double peak_flops_per_s(RooflinePreset p);

/// Peak bandwidth in bytes/s, derived as peak_flops_per_s(p) / ridge_flop_per_byte(p)
/// so it stays coherent with the ridge used everywhere else. Always > 0.
double bandwidth_bytes_per_s(RooflinePreset p);

/// Roofline latency in SECONDS: max(flops/peak, bytes/bandwidth). A zero numerator
/// contributes 0 (a pure-memory op is timed by its bytes alone); both zero returns
/// kLatencyUnknown. The caller decides whether the inputs are trustworthy.
double estimate_latency_s(uint64_t flops, uint64_t bytes_moved, RooflinePreset p);

/// Whole-model latency over the flops-known set (total_flops and
/// bytes_moved_flops_known). kLatencyUnknown when no node has known FLOPs.
double estimate_model_latency_s(const CostReport& report, RooflinePreset p);

// --- v0.4.0: selectable heatmap metric extractor --------------------------
/// The SINGLE source the heatmap range, per-node tint and legend all read, so they
/// cannot diverge.
struct MetricValue {
  uint64_t value = 0;  ///< Metric magnitude (ArithIntensity scaled).
  bool known = false;  // false => tint neutral gray (honest unknown), not cold
};
/// Fixed-point scale so ArithIntensity rides the same uint64 range/normalize/legend
/// path as the byte/count metrics; the legend divides it back out for display.
constexpr uint64_t kArithIntensityScale = 1000;

/// Extract the selected metric from a NodeCost or a group sum. ArithIntensity is
/// ratio-of-sums over the aggregate (the correct value for a fused region), never a
/// precomputed per-node intensity. Params 0 is real (cold); ActBytes 0 is unresolved.
MetricValue metric_value(const NodeCost& nc, HeatmapMetric m);

// --- v0.4.0 (#26): per-op-category cost rollup ----------------------------
/// Cost rolled up by op CATEGORY; one entry per category with at least one node.
struct CategoryCost {
  OpCategory category = OpCategory::Other;  ///< Op category of these nodes.
  uint64_t flops = 0;         // sum of per_node.flops over this category's nodes
  uint64_t params = 0;        // sum of per_node.params (per-node attribution)
  uint64_t weight_bytes = 0;  // sum of per_node.weight_bytes
  uint64_t act_bytes = 0;     // sum of per_node.act_bytes
  uint32_t node_count = 0;    // number of nodes mapped to this category
};

/// Roll up report.per_node by op category. A flops_known==false node adds 0 FLOPs
/// but its params/bytes still roll up and it still counts in node_count. Returns
/// only non-empty categories, SORTED by flops descending; empty in table mode.
std::vector<CategoryCost> rollup_by_category(const ir::Model& model,
                                             uint32_t graph_index,
                                             const CostReport& report);

// --- v0.8.3 (#5): cost-report cache key -----------------------------------
/// The (generation, graph, collapse_hash, enrich_generation) tuple the view keys
/// its cached CostReport on, extracted so the rebuild decision is unit-tested
/// against the SAME predicate the view runs (ensure_cost uses stale()).
struct CostCacheKey {
  uint64_t generation = UINT64_MAX;  ///< Model generation.
  uint32_t graph = UINT32_MAX;  ///< Graph index.
  uint64_t collapse_hash = UINT64_MAX;  ///< Collapse-group hash.
  uint64_t enrich_generation = UINT64_MAX;  ///< Enrichment generation.

  /// True when every key field matches.
  bool operator==(const CostCacheKey& o) const {
    return generation == o.generation && graph == o.graph &&
           collapse_hash == o.collapse_hash &&
           enrich_generation == o.enrich_generation;
  }
  /// True if a report cached under *this must be recomputed for `now`; no cached
  /// report is always stale. enrich_generation counts because shape inference
  /// mutates shapes in place after publish WITHOUT bumping generation.
  bool stale(const CostCacheKey& now, bool has_report) const {
    return !has_report || !(*this == now);
  }
};

/// Build the cost report for graphs[graph_index]; an out-of-range index or a model
/// with has_graph == false yields a table-mode report (from_graph == false,
/// per_node empty) from flat_tensors. Deterministic, zero payload reads, no throw.
/// FLOPs route through an explicit op-name dispatch first, then category-generic
/// formulas (MAC=2); any unresolved dim sets flops_known=false rather than guessing.
CostReport compute_cost(const ir::Model& model, uint32_t graph_index);

// --- v0.6.0 (#8): plugin-registry bridge ----------------------------------
// The BuiltinOpHandler (engine/plugin) delegates node FLOP estimation to the SAME
// v0.4.0 formula table used by compute_cost, so the built-in path and the plugin
// path are one path. This is a thin public wrapper over the (anonymous-namespace)
// compute_flops; it sets nc.flops / nc.flops_known and reads no tensor payload.
// Keeping the formula table itself TU-local means the byte-identical acceptance
// gate is protected: the registry adds an indirection, never a reimplementation.
namespace detail {
/// Fill nc.flops / nc.flops_known from the same formula table compute_cost uses.
/// Reads structure only, never a tensor payload.
void builtin_compute_flops(const ir::Model& model, const ir::Graph& g,
                           const ir::Node& node, NodeCost& nc);
}  // namespace detail

// --- v0.9.0 (#32): per-node receptive-field size (conv/pool stacks) ---------
/// How many input-image pixels per spatial axis influence one output pixel —
/// shape/attr-only, zero payload. Multiple inputs take the widest (max) incoming
/// RF; a node whose RF can't be derived is unknown.
struct NodeReceptiveField {
  /// RF along the first spatial axis (most stacks are square). 0 when unknown;
  /// `known` tells an honest 0 apart.
  uint64_t rf = 0;
  bool known = false;  ///< False when the RF could not be derived.
};

/// Per-node receptive field for graphs[graph_index], indexed 1:1 by node.
/// Graph-mode only; empty in table mode or for an out-of-range graph. Best-effort:
/// an unresolved node is {0,false}, never faked.
std::vector<NodeReceptiveField> compute_receptive_fields(const ir::Model& model,
                                                         uint32_t graph_index);

/// Live activation bytes per node in topological (node-index) order — the full
/// curve behind the single peak_activation_bytes scalar. Sampled after node i's
/// outputs are produced but BEFORE its last-use values are freed, which is where
/// the peak pass takes its max, so max(curve) == CostReport::peak_activation_bytes
/// by construction (doctest-asserted). Empty in table mode.
std::vector<uint64_t> activation_liveness_curve(const ir::Model& model,
                                                uint32_t graph_index);

}  // namespace netvis
