// Named scalar parameters of an extension type (ADR 0004). `input` parses every type generically from
// these declarations, so type headers never include yaml-cpp.
#pragma once

#include "common/real.hpp"

namespace sphiros {

/// One scalar parameter: its input key, and its default when the input may leave it out.
struct Param {
    const char* name;
    bool has_default;
    Real default_value;
};

constexpr Param required(const char* name) { return {name, false, Real(0)}; }
constexpr Param optional(const char* name, Real default_value) { return {name, true, default_value}; }

}  // namespace sphiros
