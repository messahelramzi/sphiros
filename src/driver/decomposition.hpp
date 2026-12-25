// The one-time partition (spec §3, §8, ADR 0009): ownership is fixed, so this runs once, at start-up
// (and after a restart), never during the run.
//
// Rank 0 holds every Particle. It orders them along a Morton (Z-order) curve over their bounding box,
// ties broken by store order, and splits the order into equal blocks: rank r gets the r-th block, the
// first N mod P ranks one Particle more. Every allocated field goes with its Particle (MPI_Scatterv,
// one message per field). The caller then sorts each rank's block by (Part, cell).
#pragma once

#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/real.hpp"
#include "ghosts/mpi_check.hpp"
#include "particles/field_rows.hpp"
#include "particles/particles.hpp"

namespace sphiros {
namespace detail {

/// Bits per axis of the Morton key: 63 bits shared by the D axes, at most 52 so that the scale
/// 2^bits − 1 is exact in a double (2^63 − 1 rounds up to 2^63, which loses the top bit).
template <int D>
constexpr int kMortonBits = 63 / D < 52 ? 63 / D : 52;

/// The Morton key of a point with coordinates already scaled to [0, 1].
template <int D>
std::uint64_t mortonKey(const Real (&t)[D]) {
    constexpr int bits = kMortonBits<D>;
    constexpr Real top = static_cast<Real>((std::uint64_t{1} << bits) - 1);
    std::uint64_t q[D];
    for (int a = 0; a < D; ++a) q[a] = static_cast<std::uint64_t>(std::clamp(t[a], Real(0), Real(1)) * top);
    std::uint64_t key = 0;
    for (int b = bits - 1; b >= 0; --b)
        for (int a = 0; a < D; ++a) key = (key << 1) | ((q[a] >> b) & 1u);
    return key;
}

/// The Morton order of the n first rows of x (host), as a permutation: order[k] is the k-th Particle.
template <int D, class HostX>
std::vector<int> mortonOrder(const HostX& x, std::size_t n) {
    Real lo[D], hi[D];
    for (int a = 0; a < D; ++a) {
        lo[a] = hi[a] = n > 0 ? x(0, a) : 0;
        for (std::size_t k = 1; k < n; ++k) {
            lo[a] = std::min(lo[a], x(k, a));
            hi[a] = std::max(hi[a], x(k, a));
        }
    }
    std::vector<std::uint64_t> keys(n);
    for (std::size_t k = 0; k < n; ++k) {
        Real t[D];
        for (int a = 0; a < D; ++a) t[a] = hi[a] > lo[a] ? (x(k, a) - lo[a]) / (hi[a] - lo[a]) : 0;
        keys[k] = mortonKey<D>(t);
    }
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return keys[i] < keys[j]; });
    return order;
}

/// Rows [0, n) of `view` on rank 0 → rows [0, counts[r]) on rank r (Scatterv over a row type).
template <class V>
void scatterRows(const V& view, const std::vector<int>& counts, const std::vector<int>& offsets, int rank, MPI_Comm comm) {
    using T             = typename V::non_const_value_type;
    const std::size_t c = rowComponents(view);
    const auto host     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view);
    const std::size_t n_send = rank == 0 ? static_cast<std::size_t>(offsets.back()) : 0;
    const std::size_t n_mine = static_cast<std::size_t>(counts[rank]);
    std::vector<T> send(n_send * c), recv(n_mine * c);
    for (std::size_t k = 0; k < n_send; ++k)
        for (std::size_t a = 0; a < c; ++a) send[k * c + a] = rowElement(host, k, a);
    MPI_Datatype row;
    checkMPI(MPI_Type_contiguous(static_cast<int>(c * sizeof(T)), MPI_BYTE, &row), "partition", "MPI_Type_contiguous");
    checkMPI(MPI_Type_commit(&row), "partition", "MPI_Type_commit");
    checkMPI(MPI_Scatterv(send.data(), counts.data(), offsets.data(), row, recv.data(), counts[rank], row, 0, comm),
             "partition", "MPI_Scatterv");
    MPI_Type_free(&row);
    for (std::size_t k = 0; k < n_mine; ++k)
        for (std::size_t a = 0; a < c; ++a) rowElement(host, k, a) = recv[k * c + a];
    Kokkos::deep_copy(view, host);
}

}  // namespace detail

/// Distributes rank 0's Owned Particles over the ranks of `comm` in equal space-filling-curve blocks.
/// Collective. Every rank must hold the same ParticleOptions and no ghosts; ranks other than 0 must
/// hold no Particles (std::invalid_argument on every rank otherwise).
template <int D>
void partition(Particles<D>& particles, MPI_Comm comm) {
    int rank = 0, size = 1;
    detail::checkMPI(MPI_Comm_rank(comm, &rank), "partition", "MPI_Comm_rank");
    detail::checkMPI(MPI_Comm_size(comm, &size), "partition", "MPI_Comm_size");
    const int misplaced = (rank != 0 && particles.n_owned() > 0) || particles.n_ghost() > 0;
    int any_misplaced   = 0;
    detail::checkMPI(MPI_Allreduce(&misplaced, &any_misplaced, 1, MPI_INT, MPI_MAX, comm), "partition", "MPI_Allreduce");
    if (any_misplaced)
        throw std::invalid_argument("partition: only rank 0 may hold Particles, and no rank ghosts, before the partition");

    unsigned long long total = rank == 0 ? particles.n_owned() : 0;
    detail::checkMPI(MPI_Bcast(&total, 1, MPI_UNSIGNED_LONG_LONG, 0, comm), "partition", "MPI_Bcast");
    if (total > static_cast<unsigned long long>(INT_MAX))
        throw std::length_error("partition: more than INT_MAX Particles");
    // Rank 0 permutes its store into curve order; then rows [offset_r, offset_r + count_r) go to rank r.
    if (rank == 0 && total > 0) {
        const auto x                 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, particles.x);
        const std::vector<int> order = detail::mortonOrder<D>(x, total);
        Kokkos::View<int*> perm("sphiros::partition::order", order.size());
        Kokkos::deep_copy(perm, Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(order.data(), order.size()));
        particles.permute(perm);
    }
    if (size == 1) return;
    const int n = static_cast<int>(total);
    std::vector<int> counts(size), offsets(size + 1, 0);
    for (int r = 0; r < size; ++r) counts[r] = n / size + (r < n % size ? 1 : 0);
    std::partial_sum(counts.begin(), counts.end(), offsets.begin() + 1);

    if (rank != 0) particles.ensureCapacity(static_cast<std::size_t>(counts[rank]));
    particles.forEachField([&](const FieldDescriptor& field, auto& view) {
        if (particles.allocated(field.group)) detail::scatterRows(view, counts, offsets, rank, comm);
    });
    particles.setCounts(static_cast<std::size_t>(counts[rank]), 0);
}

}  // namespace sphiros
