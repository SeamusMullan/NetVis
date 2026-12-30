// SPDX-License-Identifier: Apache-2.0
// engine/ModelPath.h — resolve a user-opened path to the single file to mmap.
//
// DECISION (#85): a CoreML `.mlpackage` is a DIRECTORY bundle, but the whole
// pipeline maps one file (MappedFile) and every parser takes `const MappedFile&`.
// Rather than teach parsers about directories, we resolve the bundle to its inner
// model file HERE, at the open layer. The inner file's directory then becomes the
// session's model_dir(), so the existing external-data plumbing (resolve_payload)
// finds weights/weight.bin with no parser changes. Non-bundle paths pass through.
#pragma once

#include <string>

namespace netvis {

/// The display path a session reports and the file it actually maps.
struct ResolvedModelPath {
  std::string display_path;  // what the user opened (.mlpackage dir, or file)
  std::string map_path;      // the single file to mmap (inner model for a bundle)
};

/// Resolve a path to the single file the pipeline should mmap.
///
/// A SavedModel directory resolves to its `saved_model.pb`, so `variables/` stays a
/// sibling. A `.mlpackage` resolves through Manifest.json
/// (rootModelIdentifier -> itemInfoEntries[uuid].path -> `<root>/Data/<path>`),
/// falling back to Data/com.apple.CoreML/model.mlmodel; a resolved path that
/// escapes the bundle root is rejected rather than followed. Any other path yields
/// map_path == display_path.
ResolvedModelPath resolve_model_path(const std::string& path);

}  // namespace netvis
