/// \file
/// Named scalar parameters of an extension type. `input` parses every type generically from
/// these declarations, so type headers never include yaml-cpp.
#pragma once

#include <limits>

#include "common/real.hpp"

namespace sphiros {

/// One scalar parameter: its input key, its default when the input may leave it out, and the lowest
/// value the input may give.
struct Param {
    const char* name;    ///< the input key
    bool has_default;    ///< whether the input may leave it out
    Real default_value;  ///< the value used when it is left out (meaningless without has_default)
    Real minimum = -std::numeric_limits<Real>::infinity();  ///< the lowest value accepted
};

/// A parameter the input must give.
constexpr Param required(const char* name) { return {name, false, Real(0)}; }
/// A parameter the input must give, at least `minimum`.
constexpr Param requiredAtLeast(const char* name, Real minimum) { return {name, false, Real(0), minimum}; }
/// A parameter the input may leave out, then taking default_value.
constexpr Param optional(const char* name, Real default_value) { return {name, true, default_value}; }
/// A parameter the input may leave out, then taking default_value, and otherwise gives as at least `minimum`.
constexpr Param optionalAtLeast(const char* name, Real default_value, Real minimum) {
    return {name, true, default_value, minimum};
}

}  // namespace sphiros
