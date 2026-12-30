// SPDX-License-Identifier: Apache-2.0
// engine/TensorStats.h — lazy weight decode -> streaming stats + NPY export.
//
// DECISION (spec §7.5, §2.1): the ONLY place a tensor payload is read. Stats are
// computed streaming (one pass, no converted copy materialized) so inspecting a
// 500 MB tensor never allocates 500 MB or blocks the UI. Runs as TensorDecodeJob
// on a worker; the inspector shows a progress state until done.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "core/MappedFile.h"
#include "core/Result.h"
#include "ir/IR.h"

namespace netvis {

/// Number of buckets in a TensorStats histogram.
constexpr int kHistogramBuckets = 64;

/// Per-output-channel accumulation stops here: a weight with a huge dim 0 (a
/// vocab-sized embedding) must not allocate an unbounded vector or blow the decode
/// budget. Beyond it per_channel stays empty and per_channel_capped is set.
constexpr uint32_t kMaxChannels = 4096;

/// Per-output-channel summary. A channel is an index along dim 0, since weights
/// are [Cout, ...] by convention.
struct ChannelStat {
  double min = 0, max = 0, mean = 0;
  uint64_t zero_count = 0;
  uint64_t nan_inf_count = 0;
  /// Elements in this channel, so a per-channel mean can be recombined.
  uint64_t count = 0;
  bool all_zero() const { return count > 0 && zero_count == count; }  // dead channel
  bool has_nan_inf() const { return nan_inf_count > 0; }
};

/// One-pass summary of a tensor's values. Stats are streamed, so inspecting a
/// 500 MB tensor never materializes a 500 MB copy.
struct TensorStats {
  /// Population standard deviation (divide by count, not count-1). Like min, max
  /// and mean, it is computed over finite values only.
  double min = 0, max = 0, mean = 0, std = 0;
  uint64_t zero_count = 0;
  uint64_t nan_inf_count = 0;
  uint64_t count = 0;  ///< elements scanned
  /// Bucketed value counts over [hist_min, hist_max].
  std::array<uint64_t, kHistogramBuckets> histogram{};
  double hist_min = 0, hist_max = 0;
  bool quantized_unsupported = false;  ///< GGUF Q*: metadata only
  /// Flat index of the first minimum / maximum over finite values, or UINT64_MAX
  /// when no finite element was scanned (empty, or all NaN).
  uint64_t min_index = UINT64_MAX;
  uint64_t max_index = UINT64_MAX;

  bool all_zero() const { return count > 0 && zero_count == count; }
  bool has_nan_inf() const { return nan_inf_count > 0; }

  /// Dim-0 slices, or empty when the tensor is rank < 1, has one channel, or
  /// exceeds kMaxChannels (then per_channel_capped is set).
  std::vector<ChannelStat> per_channel;
  bool per_channel_capped = false;
};

/// Decode a tensor's payload and compute stats. `base` is the model's mmap and
/// `model_dir` resolves ONNX external_data; `model` resolves StringId in
/// external_path (nullptr when external_path is already a path string).
///
/// This is the one place a payload is read: it bumps
/// ByteReader::mark_payload_read() exactly once (tests assert the structural parse
/// left that counter at 0), and streams in chunks without materializing a copy.
Result<TensorStats> compute_tensor_stats(const ir::TensorRef& t,
                                         const MappedFile& base,
                                         const std::string& model_dir,
                                         const ir::Model* model = nullptr);

/// Why compute_tensor_stats() can produce neither statistics nor a histogram for
/// `t`, as one sentence for the inspector, or "" when it can. Covers dtypes with no
/// ir::DType (dtype == Unknown), named from t.dtype_label: the FP4 E2M1 codes of
/// MXFP4 / NVFP4, their E8M0 / FP8 block scales, and any other label. GGUF block
/// quants are not covered here. `model` may be null, and the reason then omits the
/// type name.
std::string stats_unavailable_reason(const ir::TensorRef& t,
                                     const ir::Model* model);

/// A 2D heatmap thumbnail of a tensor slice, produced by streaming decode; the
/// last two dims are the [rows, cols] plane and higher dims are fixed at index 0.
constexpr uint32_t kThumbMax = 128;

/// RGBA8 heatmap thumbnail of a tensor's first 2D slice. Values are normalized to
/// [0,1] over the slice's own [min,max] and packed blue->red, ready to upload as a
/// texture. A slice larger than kThumbMax per side is block-averaged down.
struct TensorThumbnail {
  uint32_t width = 0, height = 0;  // <= kThumbMax each; 0 => unavailable
  std::vector<uint8_t> rgba;       // width*height*4, row-major, or empty
  double slice_min = 0, slice_max = 0;  // the normalization range used
  bool available = false;               // false => quant/unknown/rank<2/dynamic
};

/// Compute a 2D heatmap thumbnail for `t`, resolving the payload exactly like
/// compute_tensor_stats. Returns available=false — not an error — for quantized or
/// unknown dtypes, rank < 2, or dynamic dims; bumps mark_payload_read() once.
Result<TensorThumbnail> compute_tensor_thumbnail(const ir::TensorRef& t,
                                                 const MappedFile& base,
                                                 const std::string& model_dir,
                                                 const ir::Model* model = nullptr);

// --- #49: opt-in, view-only single-block dequant preview ---------------------
/// Largest block the preview will write into one fixed buffer.
constexpr uint32_t kQuantPreviewMaxElems = 64;

/// Opt-in, view-only single-block dequant preview — the ONLY dequantization entry
/// point in NetVis. It decodes exactly one block into a fixed-size buffer and
/// nothing may persist or export the result: no downstream consumer may treat a
/// dequantized tensor as data. Reads at most one block's bytes, fewer than the
/// whole-tensor pass the inspector already runs.
///
/// Only Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 and the MXFP4/NVFP4 microscaling layouts decode;
/// K-quants and the IQ* family report available=false with a reason rather than an
/// approximation (see parsers/gguf/GgufBlocks.h).
struct QuantBlockPreview {
  bool available = false;
  std::string type_name;     // exact source quant type, e.g. "Q4_0"; "" if unknown
  uint32_t block_index = 0;
  uint64_t total_blocks = 0;  // 0 when the geometry is unknown
  uint32_t elem_count = 0;    // floats written to `values`
  std::array<float, kQuantPreviewMaxElems> values{};
  /// Flat element index of values[0], so the inspector can show where in the
  /// tensor the preview came from: block_index * elems_per_block.
  uint64_t first_elem = 0;
  /// Non-empty whenever available is false: a fixed, honest explanation, never a
  /// guess and never a partly decoded result.
  std::string unavailable_reason;
};

/// Decode one block of `t` for preview, resolving the payload exactly like
/// compute_tensor_stats (ONNX external data and the CoreML blob_indirect header
/// included). An out-of-range block_index yields available=false, not an error; an
/// error Result means the mapping itself was unreadable. Bumps
/// mark_payload_read() once.
Result<QuantBlockPreview> preview_quant_block(const ir::TensorRef& t,
                                              const MappedFile& base,
                                              uint32_t block_index,
                                              const std::string& model_dir,
                                              const ir::Model* model = nullptr);

/// Export a tensor to NumPy .npy (v1.0 header) or raw .bin, reading the payload
/// from the mmap or external file and writing to `out_path`.
Result<bool> export_npy(const ir::TensorRef& t, const MappedFile& base,
                        const std::string& model_dir, const std::string& out_path,
                        const ir::Model* model = nullptr);
/// Export a tensor's raw payload, no header.
Result<bool> export_raw(const ir::TensorRef& t, const MappedFile& base,
                        const std::string& model_dir, const std::string& out_path,
                        const ir::Model* model = nullptr);

}  // namespace netvis
