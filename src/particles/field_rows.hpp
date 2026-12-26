/// \file
/// Row access to a field View of any rank (1, 2 or 3) as a flat list of components, independent of the
/// View's layout: what packing for MPI and the one-time partition need (spec §8).
#pragma once

#include <Kokkos_Core.hpp>

#include <cstddef>

namespace sphiros {

/// Components per row: the product of the extents after the first.
template <class V>
std::size_t rowComponents(const V& view) {
    std::size_t c = 1;
    for (std::size_t r = 1; r < V::rank; ++r) c *= view.extent(r);
    return c;
}

/// Component k of row `row` (row-major over the trailing extents).
template <class V>
KOKKOS_INLINE_FUNCTION typename V::reference_type rowElement(const V& view, std::size_t row, std::size_t k) {
    if constexpr (V::rank == 1) {
        return view(row);
    } else if constexpr (V::rank == 2) {
        return view(row, k);
    } else {
        return view(row, k / view.extent(2), k % view.extent(2));
    }
}

}  // namespace sphiros
