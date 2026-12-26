/// \file
/// Named scalar parameters of an extension type (ADR 0004). `input` parses every type generically from
/// these declarations, so type headers never include yaml-cpp.
#pragma once

#include "common/real.hpp"

namespace sphiros {

/// One scalar parameter: its input key, and its default when the input may leave it out.
struct Param {
    const char* name;    ///< the input key
    bool has_default;    ///< whether the input may leave it out
    Real default_value;  ///< the value used when it is left out (meaningless without has_default)
};

/// A parameter the input must give.
constexpr Param required(const char* name) { return {name, false, Real(0)}; }
/// A parameter the input may leave out, then taking default_value.
constexpr Param optional(const char* name, Real default_value) { return {name, true, default_value}; }

}  // namespace sphiros
