/// \file
/// The one-time sort of the Owned Particles by (Part, space-filling-curve cell) (spec §3): each Part
/// becomes a contiguous, spatially ordered range, so the per-Particle EOS and material-model dispatch
/// rarely diverges within a warp. Run at start-up and after a restart, never during the run.
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/profiling.hpp"
#include "common/real.hpp"
#include "particles/particles.hpp"

namespace sphiros {

namespace detail {

/// Interleaves the low `bits` bits of each coordinate, axis 0 the lowest: a Morton (Z-order) code.
template <int D>
std::uint64_t morton(const std::uint32_t (&cell)[D], int bits) {
    std::uint64_t code = 0;
    for (int b = 0; b < bits; ++b)
        for (int k = 0; k < D; ++k) code |= static_cast<std::uint64_t>((cell[k] >> b) & 1u) << (b * D + k);
    return code;
}

}  // namespace detail

/// Permutes every field of the Owned Particles so they are ordered by part_id, then by the Morton code
/// of their cell in a 2²¹-per-axis grid over the Owned Particles' bounding box. A stable sort: ties
/// keep their order. Host-side, at start-up only.
template <int D>
void sortByPartAndCell(Particles<D>& particles) {
    const ProfilingRegion region("sphiros::sortByPartAndCell");
    constexpr int bits  = 21;
    static_assert(bits * D <= 64, "the Morton code must fit in 64 bits");
    const std::size_t n = particles.n_owned();
    if (n == 0) return;
    const auto x    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, particles.x);
    const auto part = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, particles.part_id);

    Real lo[D], hi[D];
    for (int k = 0; k < D; ++k) {
        lo[k] = std::numeric_limits<Real>::max();
        hi[k] = std::numeric_limits<Real>::lowest();
    }
    for (std::size_t i = 0; i < n; ++i)
        for (int k = 0; k < D; ++k) {
            if (!std::isfinite(x(i, k)))
                throw std::invalid_argument("sortByPartAndCell: Particle " + std::to_string(i) +
                                            " has a non-finite position");
            lo[k] = std::min(lo[k], x(i, k));
            hi[k] = std::max(hi[k], x(i, k));
        }
    constexpr Real top = static_cast<Real>((1u << bits) - 1);
    std::vector<std::uint64_t> code(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t cell[D];
        for (int k = 0; k < D; ++k) {
            const Real extent = hi[k] - lo[k];
            const Real s      = extent > 0 ? (x(i, k) - lo[k]) / extent : 0;
            cell[k]           = static_cast<std::uint32_t>(std::clamp(s * top, Real(0), top));
        }
        code[i] = detail::morton<D>(cell, bits);
    }

    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return part(a) != part(b) ? part(a) < part(b) : code[a] < code[b];
    });
    Kokkos::View<int*> perm("sort_by_part_and_cell", n);
    auto host_perm = Kokkos::create_mirror_view(perm);
    for (std::size_t i = 0; i < n; ++i) host_perm(i) = order[i];
    Kokkos::deep_copy(perm, host_perm);
    particles.permute(perm);
}

}  // namespace sphiros
