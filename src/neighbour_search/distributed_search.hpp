/// \file
/// Remote symmetric neighbours through an ArborX DistributedTree (spec §8, ADR 0009): the send-list
/// query of the MPI halo, built once per step at halo point 1.
///
///  - Leaves are the Owned Particles of every rank, Sphere{x_j, κh_j}, each valued by its (owner rank,
///    local index) packed into one 64-bit integer (PairValueIndex needs an integral index).
///  - Each Owned Particle that can reach another rank (boundaryQueries) queries with
///    SymmetricSphere{x_i, κh_i}: the same exact criterion d < max(κh_i, κh_j) as the local BVH
///    (bvh_search.hpp).
///  - With periodic axes, each Owned Particle within `reach` of a periodic face also queries at each of
///    its images' positions (x_i shifted by ±L, common/periodic.hpp), so this rank receives the remote
///    Particles its periodic images need.
///  - The matches on other ranks are kept, sorted by (rank, index) and deduplicated on the device.
///
/// ArborX appears only in this module (DEV-07).
#pragma once

#include <mpi.h>

#include <ArborX.hpp>
#include <ArborX_DistributedTree.hpp>
#include <Kokkos_Core.hpp>
#include <Kokkos_Sort.hpp>
#include <Kokkos_StdAlgorithms.hpp>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/periodic.hpp"
#include "neighbour_search/bvh_search.hpp"
#include "particles/particles.hpp"

namespace sphiros {

/// (owner rank, index on the owner) of a remote Particle, packed as rank · 2³² + index.
using RemoteKey = std::int64_t;
/// The key of Particle `index` on `rank`.
KOKKOS_INLINE_FUNCTION RemoteKey remoteKey(int rank, int index) {
    return (static_cast<RemoteKey>(rank) << 32) | static_cast<RemoteKey>(static_cast<std::uint32_t>(index));
}
/// The owner rank of a key.
KOKKOS_INLINE_FUNCTION int remoteRank(RemoteKey key) { return static_cast<int>(key >> 32); }
/// The index on the owner of a key.
KOKKOS_INLINE_FUNCTION int remoteIndex(RemoteKey key) { return static_cast<int>(key & 0xffffffff); }

namespace detail {

/// The distributed tree's values: Owned Particle j of this rank as (Sphere{x_j, κh_j}, its key).
template <int D>
struct OwnedLeaves {
    LeafSphere<D> leaf;    ///< the spheres of this rank's Particles
    std::size_t n_owned;   ///< the number of Owned Particles, the values
    int rank;              ///< this rank, for each value's key
};

/// Explicit query spheres: the shifted queries of the periodic images.
template <int D>
struct SphereQueries {
    Kokkos::View<const SymmetricSphere<D>*> spheres;  ///< the queries
};

}  // namespace detail
}  // namespace sphiros

// ArborX trait specialisations: their scopes are outside src/, so Doxygen cannot place them.
/// \cond
template <int D>
struct ArborX::AccessTraits<sphiros::detail::SphereQueries<D>> {
    using memory_space = Kokkos::DefaultExecutionSpace::memory_space;
    static KOKKOS_FUNCTION std::size_t size(const sphiros::detail::SphereQueries<D>& q) { return q.spheres.extent(0); }
    static KOKKOS_FUNCTION auto get(const sphiros::detail::SphereQueries<D>& q, std::size_t i) {
        return ArborX::intersects(q.spheres(i));
    }
};
template <int D>
struct ArborX::AccessTraits<sphiros::detail::OwnedLeaves<D>> {
    using memory_space = Kokkos::DefaultExecutionSpace::memory_space;
    static KOKKOS_FUNCTION std::size_t size(const sphiros::detail::OwnedLeaves<D>& l) { return l.n_owned; }
    static KOKKOS_FUNCTION auto get(const sphiros::detail::OwnedLeaves<D>& l, std::size_t j) {
        return ArborX::PairValueIndex<ArborX::Sphere<D, sphiros::Real>, sphiros::RemoteKey>{
            l.leaf(static_cast<int>(j)), sphiros::remoteKey(l.rank, static_cast<int>(j))};
    }
};
/// \endcond

namespace sphiros {

namespace detail {

/// The query spheres at the periodic images of the Owned Particles within `reach` of a periodic face.
template <int D>
Kokkos::View<SymmetricSphere<D>*> periodicQueries(const Particles<D>& particles, Real kappa, const PeriodicBox& box,
                                                  Real reach) {
    const std::size_t n = particles.n_owned();
    Kokkos::View<int*> offset(Kokkos::view_alloc(Kokkos::WithoutInitializing, "sphiros::periodicQueries::offset"), n);
    const Kokkos::View<const Real* [D]> x = particles.x;
    const Kokkos::View<const Real*> h     = particles.h;
    std::size_t total                     = 0;
    Kokkos::parallel_scan(
        "sphiros::periodicQueries::count", n,
        KOKKOS_LAMBDA(const std::size_t i, std::size_t& running, const bool final) {
            if (final) offset(i) = static_cast<int>(running);
            Vec<D> xi;
            for (int a = 0; a < D; ++a) xi[a] = x(i, a);
            running += static_cast<std::size_t>(imageCount(nearMask(box, nearFaces<D>(box, xi, reach))));
        },
        total);
    Kokkos::View<SymmetricSphere<D>*> spheres(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "sphiros::periodicQueries::spheres"), total);
    Kokkos::parallel_for(
        "sphiros::periodicQueries::spheres", n, KOKKOS_LAMBDA(const std::size_t i) {
            Vec<D> xi;
            for (int a = 0; a < D; ++a) xi[a] = x(i, a);
            const Kokkos::Array<int, 3> side = nearFaces<D>(box, xi, reach);
            const std::uint32_t mask         = nearMask(box, side);
            int slot                         = offset(i);
            for (std::uint32_t set = 1; set < 8u; ++set) {
                if ((set & mask) != set) continue;  // the one data-dependent write
                const Vec<D> shift = imageShift<D>(box, side, set);
                ArborX::Point<D, Real> c;
                for (int a = 0; a < D; ++a) c[a] = xi[a] + shift[a];
                spheres(slot++) = SymmetricSphere<D>{c, kappa * h(i)};
            }
        });
    return spheres;
}

/// The query spheres of the Owned Particles that can have a neighbour on another rank: those whose
/// sphere {x_i, κh_i} meets another rank's bounding box of leaf spheres {x_j, κh_j}. A match on rank r
/// needs exactly that (it is the test the distributed tree routes a query by: a match d < max(κh_i,
/// κh_j) puts x_i inside leaf j's sphere or x_j inside query i's, either way within κh_i of r's box), so
/// querying only these finds the same remote matches. Without the filter every Owned Particle queried
/// its own rank too, which found every local pair each step only to drop it (half the run in the 2D
/// Sedov example on 4 ranks). The test is widened by a relative 1e-12: an extra query changes nothing,
/// a missed one would. Collective over `comm`.
template <int D>
Kokkos::View<SymmetricSphere<D>*> boundaryQueries(const Particles<D>& particles, Real kappa, MPI_Comm comm) {
    static_assert(std::is_same_v<Real, double>, "the boxes are gathered as MPI_DOUBLE");
    const int n                           = static_cast<int>(particles.n_owned());
    const Kokkos::View<const Real* [D]> x = particles.x;
    const Kokkos::View<const Real*> h     = particles.h;
    // This rank's box of leaf spheres, [lo_0, hi_0, lo_1, hi_1, ...]; empty (lo > hi) without Particles.
    std::vector<Real> mine(2 * D);
    for (int a = 0; a < D; ++a) {
        Kokkos::parallel_reduce(
            "sphiros::boundaryQueries::low", n,
            KOKKOS_LAMBDA(const int i, Real& lo) { lo = Kokkos::min(lo, x(i, a) - kappa * h(i)); },
            Kokkos::Min<Real>(mine[2 * a]));
        Kokkos::parallel_reduce(
            "sphiros::boundaryQueries::high", n,
            KOKKOS_LAMBDA(const int i, Real& hi) { hi = Kokkos::max(hi, x(i, a) + kappa * h(i)); },
            Kokkos::Max<Real>(mine[2 * a + 1]));
    }
    int rank = 0, ranks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ranks);
    std::vector<Real> all(static_cast<std::size_t>(2 * D * ranks));
    MPI_Allgather(mine.data(), 2 * D, MPI_DOUBLE, all.data(), 2 * D, MPI_DOUBLE, comm);
    for (int a = 0; a < D; ++a) {  // this rank's own box never needs a query: make it empty
        all[2 * D * rank + 2 * a]     = Kokkos::Experimental::infinity_v<Real>;
        all[2 * D * rank + 2 * a + 1] = -Kokkos::Experimental::infinity_v<Real>;
    }
    Kokkos::View<Real**, Kokkos::LayoutRight> boxes(Kokkos::view_alloc(Kokkos::WithoutInitializing, "sphiros::boundaryQueries::boxes"),
                               ranks, 2 * D);
    Kokkos::deep_copy(boxes, Kokkos::View<const Real**, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                                 all.data(), ranks, 2 * D));

    // 1 where Particle i's sphere meets another rank's box: squared distance to the box within (κh_i)².
    const auto meets = KOKKOS_LAMBDA(const int i) {
        const Real r  = kappa * h(i) * (1 + Real(1e-12));
        Real any      = 0;
        for (int q = 0; q < ranks; ++q) {
            Real d2 = 0;
            for (int a = 0; a < D; ++a) {
                const Real below = Kokkos::max(boxes(q, 2 * a) - x(i, a), Real(0));
                const Real above = Kokkos::max(x(i, a) - boxes(q, 2 * a + 1), Real(0));
                d2 += below * below + above * above;
            }
            // An empty box (lo = +∞) gives d2 = ∞, never within reach.
            any = Kokkos::max(any, Real(d2 <= r * r));
        }
        return any;
    };
    Kokkos::View<int*> slot(Kokkos::view_alloc(Kokkos::WithoutInitializing, "sphiros::boundaryQueries::slot"), n);
    int total = 0;
    Kokkos::parallel_scan(
        "sphiros::boundaryQueries::count", n,
        KOKKOS_LAMBDA(const int i, int& running, const bool final) {
            if (final) slot(i) = running;
            running += static_cast<int>(meets(i));
        },
        total);
    Kokkos::View<SymmetricSphere<D>*> spheres(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "sphiros::boundaryQueries::spheres"), total);
    Kokkos::parallel_for(
        "sphiros::boundaryQueries::spheres", n, KOKKOS_LAMBDA(const int i) {
            if (meets(i) == 0) return;  // the one data-dependent write
            ArborX::Point<D, Real> c;
            for (int a = 0; a < D; ++a) c[a] = x(i, a);
            spheres(slot(i)) = SymmetricSphere<D>{c, kappa * h(i)};
        });
    return spheres;
}

/// The matches of `values` on other ranks than `rank`, sorted and unique.
template <class Values>
Kokkos::View<RemoteKey*> remoteKeys(const Values& values, int rank) {
    using ExecutionSpace = Kokkos::DefaultExecutionSpace;
    const ExecutionSpace space;
    // Keep the remote matches (a scan, so the kernel is branch-free apart from the write).
    const std::size_t n_matches = values.extent(0);
    Kokkos::View<RemoteKey*> keys(Kokkos::view_alloc(Kokkos::WithoutInitializing, "sphiros::remoteNeighbours::keys"),
                                  n_matches);
    std::size_t n_remote = 0;
    Kokkos::parallel_scan(
        "sphiros::remoteNeighbours::remote", n_matches,
        KOKKOS_LAMBDA(const std::size_t k, std::size_t& running, const bool final) {
            const RemoteKey key = values(k).index;
            const bool remote   = remoteRank(key) != rank;
            if (final && remote) keys(running) = key;
            running += static_cast<std::size_t>(remote);
        },
        n_remote);
    Kokkos::resize(keys, n_remote);
    Kokkos::sort(space, keys);
    namespace KE        = Kokkos::Experimental;
    const auto last     = KE::unique(space, keys);
    const auto n_unique = static_cast<std::size_t>(KE::distance(KE::begin(keys), last));
    Kokkos::resize(keys, n_unique);
    return keys;
}

}  // namespace detail

/// The Owned Particles of other ranks that are symmetric neighbours of this rank's Owned Particles
/// (and, with periodic axes, of their periodic images within `reach` of a face), as sorted, unique
/// keys. Collective over `comm`; reads x and h of the Owned Particles only.
template <int D>
Kokkos::View<RemoteKey*> remoteNeighbours(const Particles<D>& particles, Real kappa, MPI_Comm comm,
                                          const detail::PeriodicBox& box = {}, Real reach = 0) {
    using ExecutionSpace = Kokkos::DefaultExecutionSpace;
    using MemorySpace    = ExecutionSpace::memory_space;
    using Value          = ArborX::PairValueIndex<ArborX::Sphere<D, Real>, RemoteKey>;
    if (particles.n_owned() > static_cast<std::size_t>(INT_MAX))
        throw std::length_error("remoteNeighbours: more than INT_MAX Owned Particles on one rank");
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const ExecutionSpace space;
    const detail::LeafSphere<D> leaf{particles.x, particles.h, kappa};
    const ArborX::DistributedTree<MemorySpace, Value> tree(comm, space,
                                                            detail::OwnedLeaves<D>{leaf, particles.n_owned(), rank});
    Kokkos::View<Value*, MemorySpace> values("sphiros::remoteNeighbours::values", 0);
    Kokkos::View<int*, MemorySpace> offsets("sphiros::remoteNeighbours::offsets", 0);
    tree.query(space, detail::SphereQueries<D>{detail::boundaryQueries<D>(particles, kappa, comm)}, values, offsets);
    if (box.count == 0) return detail::remoteKeys(values, rank);

    const auto shifted = detail::periodicQueries<D>(particles, kappa, box, reach);
    Kokkos::View<Value*, MemorySpace> more("sphiros::remoteNeighbours::periodic_values", 0);
    Kokkos::View<int*, MemorySpace> more_offsets("sphiros::remoteNeighbours::periodic_offsets", 0);
    tree.query(space, detail::SphereQueries<D>{shifted}, more, more_offsets);
    Kokkos::View<Value*, MemorySpace> all(Kokkos::view_alloc(Kokkos::WithoutInitializing, "sphiros::remoteNeighbours::all"),
                                          values.extent(0) + more.extent(0));
    Kokkos::deep_copy(Kokkos::subview(all, std::make_pair(std::size_t{0}, values.extent(0))), values);
    Kokkos::deep_copy(Kokkos::subview(all, std::make_pair(values.extent(0), all.extent(0))), more);
    return detail::remoteKeys(all, rank);
}

}  // namespace sphiros
