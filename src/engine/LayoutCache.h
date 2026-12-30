// SPDX-License-Identifier: Apache-2.0
// engine/LayoutCache.h — persistent per-file layout cache.
//
// DECISION (spec §2.7, §7.2.7): same file -> same layout, so we serialize node
// positions keyed by (structure hash, collapse hash) into a local cache dir.
// Reopening a file skips layout entirely. The key hashes STRUCTURE only, never
// weights, so a re-export with identical topology still hits the cache.
#pragma once

#include <cstdint>
#include <string>

#include "core/Result.h"
#include "engine/Layout.h"

namespace netvis {

/// The platform cache directory (%LOCALAPPDATA%/NetVis/cache,
/// $XDG_CACHE_HOME/netvis or ~/.cache/netvis, ~/Library/Caches/NetVis), created on
/// first use.
std::string layout_cache_dir();

/// Load the layout cached for (structure_hash, collapse_hash, style). An error when the
/// entry is absent or the file is stale/corrupt, and the caller then recomputes.
Result<LayoutResult> load_cached_layout(uint64_t structure_hash,
                                        uint64_t collapse_hash, uint32_t style = 0);

/// Persist a layout; its hashes form the cache key. Best-effort: a write failure is
/// non-fatal and the app keeps working with the in-memory layout.
Result<bool> store_cached_layout(const LayoutResult& layout);

}  // namespace netvis
