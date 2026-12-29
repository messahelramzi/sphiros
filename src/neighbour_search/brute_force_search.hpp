/// \file
/// O(N²) neighbour search behind the same seam as BVHSearch (spec §4.6, §5): the test reference and a
/// fallback for tiny problems. Each Owned Particle checks every Particle, Owned and Ghost.
#pragma once

#include <Kokkos_Core.hpp>

#include <climits>
#include <cstddef>
#include <stdexcept>

#include "common/profiling.hpp"
#include "neighbour_search/pair_geometry.hpp"
#include "particles/particles.hpp"

namespace sphiros {

namespace detail {
/// The brute-force pass: Owned Particle i against every Particle j, calling f for each neighbour.
template <int D, class F>
struct BruteForcePairs {
    Kokkos::View<const Real* [D]> x;  ///< positions
    Kokkos::View<const Real*> h;      ///< smoothing lengths
    Real kappa;                       ///< the support radius in units of h
    int n_total;                      ///< Owned plus Ghost, the candidates
    F f;                              ///< the pair callback f(i, j, x_ij, r²)
    /// Tests every j against Owned Particle i.
    KOKKOS_FUNCTION void operator()(const int i) const {
        const Real support_i = kappa * h(i);
        for (int j = 0; j < n_total; ++j) {
            Vec<D> x_ij;
            const Real r2 = separation<D>(x, i, j, x_ij);
            if (isSymmetricNeighbour(r2, support_i, kappa * h(j))) f(i, j, x_ij, r2);
        }
    }
};
}  // namespace detail

/// O(N²) neighbour search with the BVHSearch interface: each Owned Particle checks every Particle, Owned
/// and Ghost. The reference for the tests, and a fallback for tiny problems.
template <int D>
class BruteForceSearch {
   public:
    /// Records the Particles' positions and supports κh. Call after h is updated (spec §5); like
    /// BVHSearch it keeps the x and h Views, so rebuild after ensureCapacity or a permutation.
    void build(const Particles<D>& particles, Real kappa) {
        const ProfilingRegion region("sphiros::BruteForceSearch::build");
        if (particles.size() > static_cast<std::size_t>(INT_MAX))
            throw std::length_error("BruteForceSearch: more than INT_MAX Particles on one rank");
        x_       = particles.x;
        h_       = particles.h;
        kappa_   = kappa;
        n_owned_ = particles.n_owned();
        n_total_ = particles.size();
    }

    /// f(i, j, x_ij, r²) for every Owned i and every neighbour j, self included; f writes only to i.
    template <class F>
    void forEachPair(const F& f) const {
        const ProfilingRegion region("sphiros::BruteForceSearch::forEachPair");
        Kokkos::parallel_for("sphiros::BruteForceSearch::forEachPair", n_owned_,
                             detail::BruteForcePairs<D, F>{x_, h_, kappa_, static_cast<int>(n_total_), f});
    }

   private:
    Kokkos::View<const Real* [D]> x_;  ///< the Particles' positions, from build()
    Kokkos::View<const Real*> h_;      ///< their smoothing lengths
    Real kappa_          = 0;          ///< the kernel's support radius in units of h
    std::size_t n_owned_ = 0;          ///< the Owned Particles, the queries
    std::size_t n_total_ = 0;          ///< Owned plus Ghost, the candidates
};

}  // namespace sphiros
