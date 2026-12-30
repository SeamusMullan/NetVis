// SPDX-License-Identifier: Apache-2.0
// core/Result.h — Result<T, Error>-style error handling.
//
// DECISION: No exceptions cross module boundaries (spec §13). Parsers and jobs
// return Result<T>; malformed input is a value, not a throw. This keeps error
// paths explicit and lets us carry a byte offset for diagnostics (spec §6).
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <variant>

namespace netvis {

/// A parse/engine error. `offset` is the byte position in the source file when
/// meaningful (UINT64_MAX when not applicable), so error toasts can point at the
/// exact spot a malformed file went wrong.
struct Error {
  std::string message;           ///< Human-readable description of the failure.
  uint64_t offset = UINT64_MAX;  ///< Byte position, or UINT64_MAX when unknown.

  /// Construct an error with an empty message and no offset.
  Error() = default;
  /// Construct an error from a message and an optional byte offset.
  explicit Error(std::string msg, uint64_t off = UINT64_MAX)
      : message(std::move(msg)), offset(off) {}
};

/// Result<T>: either a value or an Error. Move-only-friendly, no exceptions.
/// Usage:
///   Result<ir::Model> r = parse(...);
///   if (!r) return r.error();
///   use(*r);
template <typename T>
class Result {
 public:
  /// Wrap a success value.
  Result(T value) : data_(std::move(value)) {}          // NOLINT: implicit ok
  /// Wrap a failure.
  Result(Error error) : data_(std::move(error)) {}      // NOLINT: implicit err

  /// Whether a value (not an error) is held.
  bool ok() const { return std::holds_alternative<T>(data_); }
  /// Whether a value (not an error) is held.
  explicit operator bool() const { return ok(); }

  /// Access the held value.
  T& value() { return std::get<T>(data_); }
  /// Access the held value.
  const T& value() const { return std::get<T>(data_); }
  /// Access the held value.
  T& operator*() { return std::get<T>(data_); }
  /// Access the held value.
  const T& operator*() const { return std::get<T>(data_); }
  /// Access the held value through a pointer.
  T* operator->() { return &std::get<T>(data_); }
  /// Access the held value through a pointer.
  const T* operator->() const { return &std::get<T>(data_); }

  /// Access the held error.
  const Error& error() const { return std::get<Error>(data_); }

  /// Consume the value (moves it out). Caller must have checked ok().
  T take() { return std::move(std::get<T>(data_)); }

 private:
  std::variant<T, Error> data_;  ///< The value or the error, whichever is held.
};

/// Convenience: build an error Result at a byte offset.
inline Error err(std::string msg, uint64_t offset = UINT64_MAX) {
  return Error(std::move(msg), offset);
}

}  // namespace netvis