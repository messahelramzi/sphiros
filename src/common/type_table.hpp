/// \file
/// Per-type, fixed-capacity instance tables for the mixed-per-Particle families (EOS, material model),
/// captured by value into kernels (ADR 0002, ADR 0004). A TypeRef (tag, slot) names one instance; device
/// code selects it with the tag through a fold over the list's indices: one `tag == I` branch per type,
/// the "tag + switch" of ADR 0002 written without a hand-maintained switch.
#pragma once

#include <Kokkos_Array.hpp>
#include <Kokkos_Abort.hpp>
#include <Kokkos_Macros.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "common/type_list.hpp"
#include "sphiros_config.hpp"

namespace sphiros {

/// One instance in a TypeTable: the type's tag in its list, and its slot in that type's table.
struct TypeRef {
    int tag  = -1;  ///< the type's index in its TypeList (-1: none)
    int slot = -1;  ///< the instance's index among that type's instances (-1: none)
};
static_assert(std::is_trivially_copyable_v<TypeRef>, "TypeRef is captured by value (DEV-02)");

namespace detail {
/// The instances of one type. I (the type's tag) only keeps the base classes of TypeTableImpl distinct.
template <std::size_t I, class T, int Capacity>
struct TypeSlots {
    Kokkos::Array<T, Capacity> items{};  ///< the instances, in the order added
    int count = 0;                       ///< how many of items are in use
};

/// The table behind TypeTable: one TypeSlots base per type of List, Indices being 0 … size − 1.
template <class List, int Capacity, class Indices>
class TypeTableImpl;

/// The table for TypeList<Ts...>, with at most Capacity instances per type.
template <class... Ts, int Capacity, std::size_t... Is>
class TypeTableImpl<TypeList<Ts...>, Capacity, std::index_sequence<Is...>> : TypeSlots<Is, Ts, Capacity>... {
    using List = TypeList<Ts...>;  ///< the table's type list

    /// The instances of the I-th type.
    template <std::size_t I>
    using SlotsOf = TypeSlots<I, TypeAt<List, I>, Capacity>;

   public:
    static constexpr int kCapacity = Capacity;  ///< the instances each type may hold

    /// Adds an instance and returns its (tag, slot). Host only. Throws, naming the type and the limit,
    /// when the type already holds Capacity instances (a start-up error, ADR 0004).
    template <class T>
    TypeRef add(const T& instance) {
        constexpr int tag = kTagOf<List, T>;
        static_assert(tag >= 0, "TypeTable::add: the type is not in this table's type list");
        auto& slots = static_cast<SlotsOf<tag>&>(*this);
        if (slots.count == Capacity)
            throw std::length_error(std::string("more than ") + std::to_string(Capacity) + " instances of " +
                                    T::name + " (raise SPHIROS_TYPE_CAPACITY)");
        slots.items[slots.count] = instance;
        return {tag, slots.count++};
    }

    /// Number of instances of T.
    template <class T>
    int count() const {
        return static_cast<const SlotsOf<kTagOf<List, T>>&>(*this).count;
    }

    /// The instance in `slot` of the I-th type.
    template <std::size_t I>
    KOKKOS_FUNCTION const TypeAt<List, I>& get(int slot) const {
        return static_cast<const SlotsOf<I>&>(*this).items[slot];
    }

    /// f(instance) for the instance ref names. Every f(T) must return the same type R. Input validation
    /// guarantees a known tag (ADR 0004); a Kokkos debug build aborts on an unknown one, a release build
    /// returns R{}. The fold expands to one branch per type: no virtuals, function pointers or tuples.
    template <class F>
    KOKKOS_FUNCTION auto visit(TypeRef ref, const F& f) const {
        using R = decltype(f(get<0>(0)));
        static_assert((std::is_same_v<R, decltype(f(get<Is>(0)))> && ...),
                      "TypeTable::visit: f must return the same type for every type in the list");
#ifdef KOKKOS_ENABLE_DEBUG
        if (ref.tag < 0 || ref.tag >= static_cast<int>(sizeof...(Ts)) || ref.slot < 0 || ref.slot >= Capacity)
            Kokkos::abort("TypeTable::visit: TypeRef out of range");
#endif
        if constexpr (std::is_void_v<R>) {
            (void)((ref.tag == static_cast<int>(Is) && (f(get<Is>(ref.slot)), true)) || ...);
        } else {
            R result{};
            (void)((ref.tag == static_cast<int>(Is) && ((result = f(get<Is>(ref.slot))), true)) || ...);
            return result;
        }
    }
};
}  // namespace detail

/// Instance tables for every type of List, SPHIROS_TYPE_CAPACITY instances each by default.
/// Trivially copyable, so kernels capture it by value (DEV-02).
template <class List, int Capacity = SPHIROS_TYPE_CAPACITY>
class TypeTable : public detail::TypeTableImpl<List, Capacity, std::make_index_sequence<List::size>> {};

}  // namespace sphiros
