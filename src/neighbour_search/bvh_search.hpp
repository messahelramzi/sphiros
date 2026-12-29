/// \file
/// Exact symmetric SPH neighbours through an ArborX BVH (spec §5, ADR 0008), promoted from the
/// prototype on branch prototype/symmetric-neighbour-search.
///
///  - Leaves hold only a Particle index; an IndexableGetter gives Sphere{x_j, κh_j} over Owned + Ghost.
///  - Each Owned Particle queries with SymmetricSphere{x_i, κh_i}: a sphere–box test at internal nodes
///    (conservative: every box contains its leaf spheres) and the exact d < max(κh_i, κh_j) at leaves.
///  - Pure callbacks, no neighbour list, no early_exit: each match is exactly one callback, and the
///    self pair arrives once. tests/neighbour_search/ guards these properties on every backend.
///
/// ArborX appears only in this module (DEV-07).
#pragma once

#include <ArborX.hpp>
#include <Kokkos_Core.hpp>

#include <climits>
#include <cstddef>
#include <stdexcept>
#include <type_traits>

#include "common/profiling.hpp"
#include "neighbour_search/pair_geometry.hpp"
#include "particles/particles.hpp"

namespace sphiros {

/// The query geometry of Owned Particle i: centre x_i, radius κh_i.
template <int D>
struct SymmetricSphere {
    ArborX::Point<D, Real> centre;  ///< x_i
    Real support;  ///< κh_i
    /// The centre, for ArborX's ordering of the queries.
    KOKKOS_FUNCTION const ArborX::Point<D, Real>& centroid() const { return centre; }
    /// The radius κh_i.
    KOKKOS_FUNCTION Real radius() const { return support; }
};
static_assert(std::is_trivially_copyable_v<SymmetricSphere<3>>, "captured by value in queries (DEV-02)");

// Found by ADL from ArborX's Intersects<Geometry>, which calls intersects(geometry, other) unqualified.
/// Internal nodes: the plain sphere–box test.
template <int D>
KOKKOS_FUNCTION bool intersects(const SymmetricSphere<D>& s, const ArborX::Box<D, Real>& box) {
    return ArborX::intersects(ArborX::Sphere<D, Real>{s.centre, s.support}, box);
}
/// Leaves: the exact symmetric criterion, the same expression the brute-force backend uses.
template <int D>
KOKKOS_FUNCTION bool intersects(const SymmetricSphere<D>& s, const ArborX::Sphere<D, Real>& leaf) {
    Vec<D> x_ij;
    for (int k = 0; k < D; ++k) x_ij[k] = s.centre[k] - leaf.centroid()[k];
    return detail::isSymmetricNeighbour(detail::squaredNorm<D>(x_ij), s.support, leaf.radius());
}

}  // namespace sphiros

// ArborX trait specialisations: their scopes are outside src/, so Doxygen cannot place them.
/// \cond
template <int D>
struct ArborX::GeometryTraits::dimension<sphiros::SymmetricSphere<D>> {
    static constexpr int value = D;
};
template <int D>
struct ArborX::GeometryTraits::tag<sphiros::SymmetricSphere<D>> {
    using type = SphereTag;
};
template <int D>
struct ArborX::GeometryTraits::coordinate_type<sphiros::SymmetricSphere<D>> {
    using type = sphiros::Real;
};
/// \endcond

namespace sphiros {
namespace detail {

/// The tree's values: Particle indices 0..n−1.
struct LeafIndices {
    std::size_t n;  ///< the number of leaves, Owned plus Ghost
};

/// Leaf geometry of Particle j: Sphere{x_j, κh_j}.
template <int D>
struct LeafSphere {
    Kokkos::View<const Real* [D]> x;  ///< positions
    Kokkos::View<const Real*> h;      ///< smoothing lengths
    Real kappa = 0;                   ///< the support radius in units of h
    /// The sphere of leaf j.
    KOKKOS_FUNCTION ArborX::Sphere<D, Real> operator()(int j) const {
        ArborX::Point<D, Real> c;
        for (int k = 0; k < D; ++k) c[k] = x(j, k);
        return {c, kappa * h(j)};
    }
};

/// The queries: one SymmetricSphere per Owned Particle, tagged with its index.
template <int D>
struct OwnedQueries {
    LeafSphere<D> leaf;    ///< the spheres, from which each query's is taken
    std::size_t n_owned;   ///< the number of queries
};

/// Turns an ArborX match (query i, value j) into f(i, j, x_ij, r²).
template <int D, class F>
struct PairCallback {
    Kokkos::View<const Real* [D]> x;  ///< positions, for x_ij
    F f;                              ///< the pair callback
    /// Calls f for the match of query `predicate` (Particle i) with leaf j.
    template <class Predicate>
    KOKKOS_FUNCTION void operator()(const Predicate& predicate, int j) const {
        const int i = ArborX::getData(predicate);
        Vec<D> x_ij;
        const Real r2 = separation<D>(x, i, j, x_ij);
        f(i, j, x_ij, r2);
    }
};

}  // namespace detail
}  // namespace sphiros

// ArborX trait specialisations (see above).
/// \cond
template <>
struct ArborX::AccessTraits<sphiros::detail::LeafIndices> {
    using memory_space = Kokkos::DefaultExecutionSpace::memory_space;
    static KOKKOS_FUNCTION std::size_t size(const sphiros::detail::LeafIndices& v) { return v.n; }
    static KOKKOS_FUNCTION int get(const sphiros::detail::LeafIndices&, std::size_t j) { return static_cast<int>(j); }
};

template <int D>
struct ArborX::AccessTraits<sphiros::detail::OwnedQueries<D>> {
    using memory_space = Kokkos::DefaultExecutionSpace::memory_space;
    static KOKKOS_FUNCTION std::size_t size(const sphiros::detail::OwnedQueries<D>& q) { return q.n_owned; }
    static KOKKOS_FUNCTION auto get(const sphiros::detail::OwnedQueries<D>& q, std::size_t i) {
        const auto s = q.leaf(static_cast<int>(i));
        return ArborX::attach(ArborX::intersects(sphiros::SymmetricSphere<D>{s.centroid(), s.radius()}),
                              static_cast<int>(i));
    }
};
/// \endcond

namespace sphiros {

/// The neighbour search of a rate evaluation: an ArborX BVH over the Owned and Ghost Particles, queried
/// with the exact symmetric criterion d < max(κh_i, κh_j); each match (i Owned, j any) is passed once to
/// a callback, the self pair included.
template <int D>
class BVHSearch {
    using MemorySpace = Kokkos::DefaultExecutionSpace::memory_space;  ///< where the tree lives
    /// The BVH: leaves hold a Particle index, their spheres from LeafSphere.
    using Tree        = ArborX::BoundingVolumeHierarchy<MemorySpace, int, detail::LeafSphere<D>>;

   public:
    /// Builds the tree over Owned + Ghost Particles with leaf radii κh. Call once per step, after h is
    /// updated, so leaf radii and queries use the same h (spec §5). The search keeps the Particles' x
    /// and h Views: rebuild after any change to x or h, after ensureCapacity and after a permutation.
    /// Predicate sorting is left at ArborX's default; turning it off for (Part, cell)-sorted Particles
    /// is performance tuning.
    void build(const Particles<D>& particles, Real kappa) {
        const ProfilingRegion region("sphiros::BVHSearch::build");
        if (particles.size() > static_cast<std::size_t>(INT_MAX))
            throw std::length_error("BVHSearch: more than INT_MAX Particles on one rank");
        leaf_    = detail::LeafSphere<D>{particles.x, particles.h, kappa};
        n_owned_ = particles.n_owned();
        tree_    = Tree(Kokkos::DefaultExecutionSpace{}, detail::LeafIndices{particles.size()}, leaf_);
    }

    /// f(i, j, x_ij, r²) for every Owned i and every neighbour j, self included; f writes only to i.
    template <class F>
    void forEachPair(const F& f) const {
        const ProfilingRegion region("sphiros::BVHSearch::forEachPair");
        if (n_owned_ == 0) return;
        tree_.query(Kokkos::DefaultExecutionSpace{}, detail::OwnedQueries<D>{leaf_, n_owned_},
                    detail::PairCallback<D, F>{leaf_.x, f});
    }

   private:
    detail::LeafSphere<D> leaf_;  ///< x, h and κ of the last build
    std::size_t n_owned_ = 0;     ///< the Owned Particles, the queries
    Tree tree_;                   ///< the tree over Owned + Ghost
};

}  // namespace sphiros
