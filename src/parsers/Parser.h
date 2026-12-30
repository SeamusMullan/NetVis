// SPDX-License-Identifier: Apache-2.0
// parsers/Parser.h — common parser interface + content-based format detection.
//
// DECISION (spec §3, §5): the view never touches parsers directly; it goes
// through ModelSession. Every parser exposes the same signature
//   Result<ir::Model> parse(const MappedFile&, ProgressSink&)
// and detection is by CONTENT (magic bytes / structure), with the file
// extension used only as a tiebreaker.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "core/JobSystem.h"
#include "core/MappedFile.h"
#include "core/Result.h"
#include "ir/IR.h"

namespace netvis {

/// A model file format NetVis can detect and parse.
///
/// Values are matched by name, never by number: append only, never renumber.
enum class Format : uint8_t {
  Unknown,        ///< Unrecognised format; no signal matched.
  ONNX,           ///< ONNX protobuf model.
  TFLite,         ///< TensorFlow Lite flatbuffer.
  SafeTensors,    ///< HuggingFace safetensors header + payload.
  GGUF,           ///< llama.cpp GGUF container.
  PyTorchZip,     // modern zip-based .pt/.pth/.bin/.ptl (incl. PyTorch Mobile lite-interpreter)
  PyTorchLegacy,  // standalone pickle
  // v0.5.0 format-breadth additions. APPEND ONLY — detection & any persisted
  // state key off the format NAME, but never renumber the existing values.
  OpenVINO,       // .xml topology + sibling .bin weight blob
  Npz,            // NumPy .npz — zip of .npy arrays
  Keras,          // .h5 / .keras (HDF5, or keras-v3 zip)
  CoreML,         // .mlmodel — CoreML Model protobuf
  // v0.9.5 Pillar 5 (#107).
  TensorFlow,     // frozen .pb (GraphDef) + SavedModel (saved_model.pb)
  // v0.9.5 Pillar 5 (#138/#109): .prototxt text + .caffemodel binary NetParameter
  Caffe,          ///< Caffe NetParameter, .prototxt text or .caffemodel binary.
};

/// Human-readable name for a format ("ONNX", "GGUF", ...).
const char* format_name(Format f);

/// Every file extension (lowercased, no dot) detect_format() acts on, with the
/// Format it breaks an otherwise-ambiguous file toward. The ONE home of that
/// knowledge: the detector's three extension routes and the file chooser's
/// openable list all read this table, so a format that parses can never be
/// unpickable from the GUI. First match wins.
struct ExtensionFormat {
  std::string_view ext;  ///< Extension, lowercased and without the dot.
  Format format;         ///< Format this extension breaks a tie toward.
};

/// The CoreML `.mlmodel` extension; see (1) above.
inline constexpr std::string_view kCoreMLExtension = "mlmodel";

/// Every extension the detector recognises, with the format it favours.
inline constexpr ExtensionFormat kExtensionFormats[] = {
    {"onnx", Format::ONNX},
    {"tflite", Format::TFLite},
    {"safetensors", Format::SafeTensors},
    {"gguf", Format::GGUF},
    {"xml", Format::OpenVINO},
    {"npz", Format::Npz},
    {"keras", Format::Keras},
    {"h5", Format::Keras},
    {"hdf5", Format::Keras},
    {kCoreMLExtension, Format::CoreML},
    {"pb", Format::TensorFlow},
    {"prototxt", Format::Caffe},
    {"caffemodel", Format::Caffe},
    {"pt", Format::PyTorchZip},
    {"pth", Format::PyTorchZip},
    {"ptl", Format::PyTorchZip},
    {"bin", Format::PyTorchZip},
    {"pkl", Format::PyTorchLegacy},
    {"pickle", Format::PyTorchLegacy},
};

/// The subset of extensions that break a tie for a ZIP archive whose central
/// directory carries no content signal (see (2) above). It is deliberately
/// narrower than kExtensionFormats: an `.h5` or `.onnx` name on a zip is not
/// evidence of that format, so such a zip falls through to the content default
/// (PyTorch zip) instead. A new zip-based format (say, TorchScript-Lite) adds its
/// extension HERE and in kExtensionFormats; the test fails if an extension is in
/// this table but missing from kExtensionFormats (the reverse is allowed: the main
/// table is the wider one).
inline constexpr ExtensionFormat kZipExtensionFormats[] = {
    {"npz", Format::Npz},
    {"keras", Format::Keras},
    {"pt", Format::PyTorchZip},
    {"pth", Format::PyTorchZip},
    {"ptl", Format::PyTorchZip},
    {"bin", Format::PyTorchZip},
};

/// Detect the format from file content. `ext_hint` is a lowercased extension
/// (without dot), used only to break ties (spec §5). Returns Format::Unknown if
/// nothing matches.
Format detect_format(const MappedFile& file, const std::string& ext_hint);

/// #45: how a format was decided, surfaced in the status bar so a user can see
/// WHY NetVis picked a parser (a magic-byte match is trustworthy; an
/// extension-only tiebreak on ambiguous content is worth flagging).
enum class DetectReason : uint8_t {
  None,          // Unknown / nothing matched
  Magic,         // a magic-byte / file-identifier match (high confidence)
  Structure,     // a bounded structural sniff matched (e.g. protobuf/XML shape)
  Extension,     // content ambiguous; the file extension broke the tie
  ContentDefault // content matched a family (e.g. a zip) but the specific format
                 // fell back to a default (lower confidence)
};
/// Human-readable name for a detection reason.
const char* detect_reason_name(DetectReason r);

/// Same detection, additionally reporting WHY (#45). `reason` is set to the signal
/// that decided the returned Format. The plain overload above delegates to this.
Format detect_format(const MappedFile& file, const std::string& ext_hint,
                     DetectReason& reason);

/// Parse dispatch: detect then route to the right parser. Runs on a worker
/// thread (never the UI thread). `progress` receives stage updates.
Result<ir::Model> parse_model(const MappedFile& file, const std::string& ext_hint,
                              ProgressSink& progress);

// --- Individual parser entry points (one per format module) -----------------
// Each lives in its own translation unit under parsers/<fmt>/.
/// ONNX parser entry point.
namespace onnx { Result<ir::Model> parse(const MappedFile&, ProgressSink&); }
/// TensorFlow Lite parser entry point.
namespace tflite { Result<ir::Model> parse(const MappedFile&, ProgressSink&); }
/// safetensors parser entry point.
namespace safetensors { Result<ir::Model> parse(const MappedFile&, ProgressSink&); }
/// GGUF parser entry point.
namespace gguf { Result<ir::Model> parse(const MappedFile&, ProgressSink&); }
/// PyTorch parser entry points: zip-based and legacy pickle.
namespace pytorch {
/// Parse a zip-based checkpoint (.pt/.pth/.bin/.ptl).
Result<ir::Model> parse_zip(const MappedFile&, ProgressSink&);
/// Parse a standalone legacy pickle checkpoint.
Result<ir::Model> parse_legacy(const MappedFile&, ProgressSink&);
}  // namespace pytorch
// v0.5.0 format-breadth parsers (one TU each under parsers/<fmt>/).
/// OpenVINO parser entry point (.xml topology + sibling .bin).
namespace openvino { Result<ir::Model> parse(const MappedFile&, ProgressSink&); }
/// NumPy .npz parser entry point.
namespace npz { Result<ir::Model> parse(const MappedFile&, ProgressSink&); }
/// Keras parser entry point (.h5 / .keras).
namespace keras { Result<ir::Model> parse(const MappedFile&, ProgressSink&); }
/// CoreML parser entry point (.mlmodel protobuf).
namespace coreml { Result<ir::Model> parse(const MappedFile&, ProgressSink&); }
/// v0.9.5 Pillar 5 parsers (#107). One entry point covers both TF containers: a
/// frozen GraphDef and a SavedModel (whose meta_graphs[0].graph_def it unwraps).
namespace tensorflow { Result<ir::Model> parse(const MappedFile&, ProgressSink&); }
/// One entry point for both Caffe files: a text NetParameter (.prototxt, which also
/// picks up weights from a sibling .caffemodel) or a binary one (.caffemodel).
namespace caffe { Result<ir::Model> parse(const MappedFile&, ProgressSink&); }

}  // namespace netvis
