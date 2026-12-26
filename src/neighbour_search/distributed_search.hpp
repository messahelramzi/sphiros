/// \file
/// Remote symmetric neighbours through an ArborX DistributedTree (spec §8, ADR 0009): the send-list
/// query of the MPI halo, built once per step at halo point 1.
///
///  - Leaves are the Owned Particles of every rank, Sphere{x_j, κh_j}, each valued by its (owner rank,
///    local index) packed into one 64-bit integer (PairValueIndex needs an integral index).
///  - Each Owned Particle queries with SymmetricSphere{x_i, κh_i}: the same exact criterion
///    d < max(κh_i, κh_j) as the local BVH (bvh_search.hpp).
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

}  // namespace detail
}  // namespace sphiros

// An ArborX trait specialisation: its scope is outside src/, so Doxygen cannot place it.
/// \cond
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

/// The Owned Particles of other ranks that are symmetric neighbours of this rank's Owned Particles,
/// as sorted, unique keys. Collective over `comm`; reads x and h of the Owned Particles only.
template <int D>
Kokkos::View<RemoteKey*> remoteNeighbours(const Particles<D>& particles, Real kappa, MPI_Comm comm) {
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
    tree.query(space, detail::OwnedQueries<D>{leaf, particles.n_owned()}, values, offsets);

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
    namespace KE         = Kokkos::Experimental;
    const auto last      = KE::unique(space, keys);
    const auto n_unique  = static_cast<std::size_t>(KE::distance(KE::begin(keys), last));
    Kokkos::resize(keys, n_unique);
    return keys;
}

}  // namespace sphiros
