// SPDX-License-Identifier: Apache-2.0
// engine/SearchIndex.h — background-built fuzzy search over model names.
//
// DECISION (spec §7.4): the index is a flat array of precomputed lowercase
// strings + a tag of what each entry is (node / op / value / tensor). Query is a
// linear memchr-style scan — at model sizes (<=~1M entries) this returns in
// <5ms and needs no fancier structure. Built on a worker thread; the UI reads it
// once built (ownership transfer, no shared mutation while building).
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "ir/IR.h"

namespace netvis {

/// What a search entry refers to.
enum class SearchKind : uint8_t { Node, OpType, Value, Tensor };

/// One searchable entity. `ref` is interpreted per (graph, kind): a node index, a
/// value index, or a flat_tensors index.
struct SearchEntry {
  std::string lower;    // precomputed lowercased text
  std::string display;  // original text for the results list
  SearchKind kind = SearchKind::Node;
  uint32_t graph = 0;
  uint32_t ref = 0;
};

/// One ranked query result.
struct SearchHit {
  uint32_t entry = 0;  // index into entries()
  int score = 0;       // higher is better: prefix > word-boundary > sub > subseq
};

/// One predicate of a structured query. A query with a field token ("op:",
/// "name:", "dtype:", "shape:", "params:") is FIELD mode: every token is a
/// predicate ANDed with the rest, and bare words fuzzy-match the name. Values take
/// a leading or trailing '*' glob (prefix/suffix/contains), never a regex, so the
/// linear per-entry scan has no ReDoS surface.
struct QueryField {
  enum class Key : uint8_t { Name, Op, Dtype, Shape, Params } key = Key::Name;
  enum class Cmp : uint8_t { Match, Lt, Le, Gt, Ge, Eq } cmp = Cmp::Match;
  std::string text;  // lowercased match text (Name/Op/Dtype/Shape)
  int64_t num = 0;   // parsed threshold for Params, K/M/G suffix expanded
};
/// A parsed query: the ANDed predicates, plus whether parsing succeeded.
struct ParsedQuery {
  std::vector<QueryField> fields;  // ANDed
  bool is_field_query = false;     // true when any explicit field: token appeared
  bool valid = true;               // false on a malformed token (yields no hits)
};
/// Parse a raw query string into predicates; pure and testable. A query with no
/// field token yields one Name/Match field holding the whole lowercased string —
/// the legacy fuzzy path.
ParsedQuery parse_query(std::string_view q);

/// Fuzzy and field-scoped search over one model's names. Built once on a worker and
/// read-only afterwards; ownership passes to the UI when the build finishes.
class SearchIndex {
 public:
  /// Build from a fully-parsed model, in a deterministic order.
  void build(const ir::Model& model);

  /// Case-insensitive substring plus subsequence fuzzy match, ranked, at most
  /// `limit` hits. An empty query returns no hits.
  std::vector<SearchHit> query(const std::string& q, size_t limit = 100) const;

  /// Field-scoped query; `model` supplies dtype/shape/params for those predicates,
  /// resolved live because shape inference fills them in after the index is built.
  /// A query with no field token behaves exactly like the overload above.
  ///
  /// `types_ready` must stay false until shape inference has published: until then
  /// ShapeInferJob mutates ValueInfo.dtype/.shape in place on a worker, so reading
  /// them from the main thread is a race. While false the dtype:/shape:/params:
  /// predicates match nothing; op:/name: read immutable parse-time data and are
  /// always safe.
  std::vector<SearchHit> query(const std::string& q, const ir::Model& model,
                               bool types_ready, size_t limit = 100) const;

  /// True when entry `e` satisfies every predicate in `pq`. Exposed for testing;
  /// `name_score` receives the Name/Op fuzzy score for ranking, or 0.
  bool matches(const SearchEntry& e, const ParsedQuery& pq, const ir::Model& model,
               bool types_ready, int& name_score) const;

  /// All entries in build order.
  const std::vector<SearchEntry>& entries() const { return entries_; }
  size_t size() const { return entries_.size(); }

 private:
  std::vector<SearchEntry> entries_;
};

/// Score `query` against `text`; both must already be lowercased. Positive on a
/// match, -1 otherwise. Exposed for testing.
int fuzzy_score(std::string_view query, std::string_view text);

/// The one canonical ASCII fold used to prepare inputs for fuzzy_score; non-ASCII
/// bytes pass through unchanged. Shared so the search bar and command palette do
/// not each re-implement the loop.
std::string to_lower(std::string_view s);

}  // namespace netvis
