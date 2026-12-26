/// \file
/// Requirements shared by every extension-type family (ADR 0004; DEV-02): trivially copyable (captured
/// by value), derived from its CRTP base, a `name` and named scalar `params`, and constructible from
/// the parameter values in declaration order.
#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <type_traits>

#include "common/real.hpp"

namespace sphiros {

/// The requirements every extension type (an EOS, a kernel, a material model) meets, Base being its
/// family's CRTP base: trivially copyable and default constructible, derived from Base<T>, with a
/// `name` and a `params` array of Param, and constructible from the parameter values in that order.
template <class T, template <class> class Base>
concept ExtensionType = std::is_trivially_copyable_v<T> && std::is_default_constructible_v<T> &&
                        std::derived_from<T, Base<T>> && requires {
                            { T::name } -> std::convertible_to<const char*>;
                            { T::params.size() } -> std::convertible_to<std::size_t>;
                        } && std::constructible_from<T, const std::array<Real, T::params.size()>&>;

}  // namespace sphiros
