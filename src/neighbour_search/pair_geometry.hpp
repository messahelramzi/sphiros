/// \file
/// Pair geometry shared by every neighbour-search backend (spec §5, ADR 0008): the separation
/// x_ij = x_i − x_j, r² = |x_ij|², and the symmetric criterion d < max(κh_i, κh_j). Every backend selects
/// and delivers pairs through these same functions, so the BVH and brute force pick the same pairs.
/// ArborX-free: pair functors in spatial_solvers receive (i, j, x_ij, r²) and never see the tree.
#pragma once

#include <Kokkos_Core.hpp>
#include <Kokkos_MinMax.hpp>

#include "common/real.hpp"
#include "common/tensors.hpp"

namespace sphiros::detail {

/// |v|².
template <int D>
KOKKOS_INLINE_FUNCTION Real squaredNorm(const Vec<D>& v) {
    Real r2 = 0;
    for (int k = 0; k < D; ++k) r2 += v[k] * v[k];
    return r2;
}

/// x_ij = x_i − x_j and r² = |x_ij|² from the position View.
template <int D>
KOKKOS_INLINE_FUNCTION Real separation(const Kokkos::View<const Real* [D]>& x, int i, int j, Vec<D>& x_ij) {
    for (int k = 0; k < D; ++k) x_ij[k] = x(i, k) - x(j, k);
    return squaredNorm<D>(x_ij);
}

/// The symmetric neighbour criterion d < max(r_i, r_j), on squared distances (ADR 0008).
KOKKOS_INLINE_FUNCTION bool isSymmetricNeighbour(Real r2, Real support_i, Real support_j) {
    const Real r = Kokkos::max(support_i, support_j);
    return r2 < r * r;
}

}  // namespace sphiros::detail
