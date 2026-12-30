// SPDX-License-Identifier: Apache-2.0
// parsers/caffe/CaffeNet.h — the format-neutral raw Caffe network both
// front-ends produce (#138/#109).
//
// read_prototxt (CaffeText.cpp, text NetParameter through TextProto) and
// read_caffemodel (CaffeBinary.cpp, binary NetParameter through
// onnx::WireReader) both fill a NetRaw; CaffeParser.cpp turns a NetRaw into an
// ir::Model. Keeping the two readers to one output shape is what lets the
// sibling-pairing step graft binary blobs onto text layers, and lets tests
// prove a prototxt and its caffemodel describe the same graph.
//
// ZERO PAYLOAD: a BlobRaw records the absolute offset + length of its single
// packed payload chunk; nothing here ever reads weight bytes.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "core/JobSystem.h"
#include "core/Result.h"
#include "core/SmallVec.h"
#include "ir/IR.h"

namespace netvis::caffe {

// ---- limits (spec §5.1) -----------------------------------------------------------
constexpr uint64_t kMaxNameBytes = 64 * 1024;       // layer / blob / type names
constexpr size_t kMaxLayers = 1000000;
constexpr size_t kMaxBlobsPerLayer = 1024;
constexpr size_t kMaxBottomsOrTops = 65536;         // each, per layer
constexpr size_t kMaxBlobAxes = 32;                 // Caffe's own kMaxBlobAxes
constexpr size_t kMaxRepeatedScalars = 4096;        // per non-blob repeated field
// Binary string fields share the text reader's decoded-string cap (TextProto.h).
constexpr uint64_t kMaxBinaryStringBytes = 1ull << 20;

/// Which NetParameter field carried the layers.
enum class Generation : uint8_t { None, Layer /*NetParameter.layer=100*/, V1 /*NetParameter.layers=2*/ };
/// How much of a binary NetParameter to decode.
enum class ReadMode : uint8_t { Full, BlobsOnly };

/// One blob's shape and the location of its packed payload.
struct BlobRaw {
  SmallVec<int64_t, 6> shape;          // BlobShape.dim, else legacy {num,channels,height,width}
  bool shape_known = false;            ///< `shape` was declared and sanitised
  bool legacy_dims = false;            // came from fields 1..4
  ir::DType dtype = ir::DType::Unknown;// F32 from `data`(5), F64 from `double_data`(8)
  uint64_t offset = UINT64_MAX;        // absolute offset of the ONE packed payload chunk
  uint64_t byte_len = 0;               ///< payload size in bytes
  uint64_t value_count = 0;            // byte_len/4|8, or elided text value count
  bool addressable = false;            // exactly one packed chunk in a binary file
  bool unpacked = false;               // saw wire-type-5/1 elements -> abandoned (§3.6)
  bool text = false;                   // inline text-format blob (never addressable)
  bool external = false;               // set by pairing: lives in the sibling file
  uint64_t proto_offset = 0;           // offset of the BlobProto, for notes/errors
};

/// One NetStateRule: phase, level and stage filters.
struct RuleRaw {                       // NetStateRule
  int32_t phase = -1;                  // -1 = absent
  bool has_min_level = false;          ///< min_level was declared
  int32_t min_level = 0;               ///< lowest level the rule applies to
  bool has_max_level = false;          ///< max_level was declared
  int32_t max_level = 0;               ///< highest level the rule applies to
  std::vector<std::string> stage, not_stage;  ///< stages that select / reject
};

/// One layer as read, before it becomes an IR node.
struct LayerRaw {
  std::string name;                    ///< layer name
  std::string type;                    // modern type string; V1 enum translated (§3.3)
  std::string v1_type_ident;           // "CONVOLUTION" / raw number text; empty for modern
  bool v1 = false, v0 = false;         ///< V1LayerParameter / V0 layer syntax
  bool has_type = false;               // a type field was present at all
  std::vector<std::string> bottom, top;      ///< input / output blob names
  std::vector<RuleRaw> include, exclude;     ///< include / exclude rules
  std::vector<BlobRaw> blobs;          ///< declared blobs
  std::vector<ir::Attribute> attrs;    // native, dotted names (§3.9), interned in the target model
  // input_param.shape entries, already sanitised (§5.4); has_input_param when the
  // layer carried an input_param at all.
  bool has_input_param = false;
  std::vector<SmallVec<int64_t, 6>> input_param_shapes;  ///< sanitised shapes
  std::vector<bool> input_param_shape_ok;   // false => oversized, left unknown
  uint64_t offset = 0;                 // absolute offset of the layer's first byte/token
};

/// A whole network as read from a prototxt or a caffemodel.
struct NetRaw {
  std::string name;                    ///< network name
  Generation gen = Generation::None;   ///< which layer field was used
  bool saw_layer = false, saw_layers = false;  ///< `layer` / `layers` was seen
  uint64_t second_kind_offset = UINT64_MAX;     // first field of whichever kind came second
  std::vector<std::string> inputs;              // NetParameter.input (3)
  std::vector<SmallVec<int64_t, 6>> input_shapes;   // input_shape (8), sanitised
  std::vector<bool> input_shape_ok;             // false => oversized, left unknown
  std::vector<int64_t> input_dims;              // input_dim (4)
  bool has_state = false;              ///< a NetState was present
  int32_t state_phase = 1 /*TEST*/;
  int32_t state_level = 0;             ///< NetState.level
  std::vector<std::string> state_stages;   ///< NetState.stage
  std::vector<LayerRaw> layers;        ///< layers in file order
  // counters surfaced as metadata (§3.11)
  uint32_t v0_layers = 0, text_blobs = 0, unpacked_blobs = 0, undecoded_fields = 0,
           ignored_top_level = 0, oversized_shapes = 0, blob_size_mismatch = 0;
};

/// Read a text NetParameter (prototxt) into a raw network.
///
/// Attributes are flattened into `model`; no layer is mapped to an op here.
Result<NetRaw> read_prototxt(const uint8_t* d, uint64_t n, ir::Model& model, ProgressSink* p);
/// Read a binary NetParameter (caffemodel) into a raw network.
Result<NetRaw> read_caffemodel(const uint8_t* d, uint64_t n, ir::Model* model /*null ok in BlobsOnly*/,
                               ReadMode mode, ProgressSink* p);

/// Record that a generation was seen at `offset`.
///
/// Shared by both readers so the "both 'layer' and 'layers'" error points at
/// the same place.
inline void note_generation(NetRaw& net, Generation g, uint64_t offset) {
  const bool first_of_kind = g == Generation::Layer ? !net.saw_layer : !net.saw_layers;
  if (g == Generation::Layer) net.saw_layer = true;
  else net.saw_layers = true;
  if (net.gen == Generation::None) {
    net.gen = g;
  } else if (net.gen != g && first_of_kind && net.second_kind_offset == UINT64_MAX) {
    net.second_kind_offset = offset;
  }
}

/// Sanitise a declared shape in place (§5.4).
///
/// Negative dims (and anything below -1) become -1. Returns false when the
/// non-negative dims' product overflows int64 or exceeds Caffe's INT32_MAX
/// element limit; the caller must then leave the shape unknown.
bool sanitize_shape(SmallVec<int64_t, 6>& dims);

// ---- native attribute builder (both front-ends) -------------------------------------
/// Flatten values into dotted-name attributes with one rule set.
///
/// A repeated scalar is ONE list attribute in occurrence order (created at its
/// first occurrence); a non-repeated scalar seen twice keeps its first position
/// and takes the last value.
class AttrSink {
 public:
  /// Bind the sink to a model and an output attribute list.
  AttrSink(ir::Model& model, std::vector<ir::Attribute>& out) : model_(model), out_(out) {}

  /// Record an integer value.
  bool add_int(const std::string& name, int64_t v, bool repeated);
  /// Record a floating-point value.
  bool add_float(const std::string& name, double v, bool repeated);
  /// Record a string value.
  bool add_string(const std::string& name, std::string_view v, bool repeated);

 private:
  /// Find or create the slot for `name`.
  ir::AttrValue* slot(const std::string& name, ir::AttrValue::Kind kind, bool* fresh);

  ir::Model& model_;                    ///< model used for interning
  std::vector<ir::Attribute>& out_;     ///< flattened attributes
  std::unordered_map<std::string, size_t> index_;   // lookup only, never iterated
};

}  // namespace netvis::caffe
