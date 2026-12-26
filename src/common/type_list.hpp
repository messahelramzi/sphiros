/// \file
/// Closed compile-time type lists (ADR 0004). A type's index in its family's list is its tag.
/// Compile-time only: no std::tuple, nothing here exists at run time.
#pragma once

#include <cstddef>
#include <type_traits>

namespace sphiros {

/// A closed list of types, known at compile time; a type's index in it is its tag.
template <class... Ts>
struct TypeList {
    static constexpr std::size_t size = sizeof...(Ts);  ///< the number of types
};

namespace detail {
/// The I-th type of Ts, as `type` (by recursion on I).
template <std::size_t I, class... Ts>
struct TypeAtImpl;
/// The end of the recursion: the first type.
template <class T, class... Ts>
struct TypeAtImpl<0, T, Ts...> {
    using type = T;  ///< the type found
};
/// Drops the first type and looks for the (I − 1)-th of the rest.
template <std::size_t I, class T, class... Ts>
struct TypeAtImpl<I, T, Ts...> : TypeAtImpl<I - 1, Ts...> {};

/// Lookups in a TypeList, by index and by type.
template <class List>
struct ListOf;
/// Lookups in TypeList<Ts...>.
template <class... Ts>
struct ListOf<TypeList<Ts...>> {
    /// The I-th type.
    template <std::size_t I>
    using At = typename TypeAtImpl<I, Ts...>::type;

    /// The index of T, or -1 if T is not in the list.
    template <class T>
    static constexpr int indexOf() {
        constexpr bool same[] = {std::is_same_v<T, Ts>...};
        for (std::size_t i = 0; i < sizeof...(Ts); ++i)
            if (same[i]) return static_cast<int>(i);
        return -1;
    }
};
}  // namespace detail

/// The I-th type of List.
template <class List, std::size_t I>
using TypeAt = typename detail::ListOf<List>::template At<I>;

/// Tag of T in List, or -1 if T is not in it.
template <class List, class T>
inline constexpr int kTagOf = detail::ListOf<List>::template indexOf<T>();

}  // namespace sphiros
