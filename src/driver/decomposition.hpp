/// \file
/// The one-time partition (spec §3, §8, ADR 0009): ownership is fixed, so this runs once, at start-up
/// and after a restart, never during the run.
///
/// The Particles may start on any ranks: on rank 0 alone at a cold start, in contiguous blocks of the
/// checkpoint after a restart (build ticket 13). They are ordered along a Morton (Z-order) curve over
/// their global bounding box, ties broken by (rank, store order), and the order is split into equal
/// blocks: rank r gets the r-th block, the first N mod P ranks one Particle more. Only the keys go to
/// rank 0, which sorts them and sends each Particle's place in the order back to its rank; then every
/// allocated field goes with its Particle (MPI_Alltoallv, one message per field). From rank 0 alone this
/// is the cold-start partition of ticket 12. The caller then sorts each rank's block by (Part, cell).
#pragma once

#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/profiling.hpp"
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

/// The equal block of [0, total) that rank r of P holds, as (first, count): the first total mod P ranks
/// hold one more.
inline std::pair<std::size_t, std::size_t> equalBlock(std::size_t total, int r, int P) {
    const std::size_t p = static_cast<std::size_t>(P), k = static_cast<std::size_t>(r);
    const std::size_t base = total / p, extra = total % p;
    return {k * base + std::min(k, extra), base + (k < extra ? 1 : 0)};
}

/// The Morton keys of the n first rows of x (host) over the box [lo, hi].
template <int D, class HostX>
std::vector<std::uint64_t> mortonKeys(const HostX& x, std::size_t n, const Real (&lo)[D], const Real (&hi)[D]) {
    std::vector<std::uint64_t> keys(n);
    for (std::size_t k = 0; k < n; ++k) {
        Real t[D];
        for (int a = 0; a < D; ++a) t[a] = hi[a] > lo[a] ? (x(k, a) - lo[a]) / (hi[a] - lo[a]) : 0;
        keys[k] = mortonKey<D>(t);
    }
    return keys;
}

/// Sends rows of `view` to their new places: local row send_rows[j] goes to the rank and slot its
/// position in the send order says (send_counts per rank, in rank order); the rows received land at
/// slots recv_slots (in the order received). Host staging; one Alltoallv over a row type.
template <class V>
void exchangeRows(const V& view, const std::vector<int>& send_rows, const std::vector<int>& send_counts,
                  const std::vector<int>& recv_slots, const std::vector<int>& recv_counts, MPI_Comm comm) {
    using T             = typename V::non_const_value_type;
    const std::size_t c = rowComponents(view);
    const auto host     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view);
    std::vector<T> send(send_rows.size() * c), recv(recv_slots.size() * c);
    for (std::size_t j = 0; j < send_rows.size(); ++j)
        for (std::size_t a = 0; a < c; ++a) send[j * c + a] = rowElement(host, static_cast<std::size_t>(send_rows[j]), a);
    std::vector<int> send_offsets(send_counts.size() + 1, 0), recv_offsets(recv_counts.size() + 1, 0);
    std::partial_sum(send_counts.begin(), send_counts.end(), send_offsets.begin() + 1);
    std::partial_sum(recv_counts.begin(), recv_counts.end(), recv_offsets.begin() + 1);
    MPI_Datatype row;
    checkMPI(MPI_Type_contiguous(static_cast<int>(c * sizeof(T)), MPI_BYTE, &row), "partition", "MPI_Type_contiguous");
    checkMPI(MPI_Type_commit(&row), "partition", "MPI_Type_commit");
    checkMPI(MPI_Alltoallv(send.data(), send_counts.data(), send_offsets.data(), row, recv.data(), recv_counts.data(),
                           recv_offsets.data(), row, comm),
             "partition", "MPI_Alltoallv");
    MPI_Type_free(&row);
    for (std::size_t j = 0; j < recv_slots.size(); ++j)
        for (std::size_t a = 0; a < c; ++a) rowElement(host, static_cast<std::size_t>(recv_slots[j]), a) = recv[j * c + a];
    Kokkos::deep_copy(view, host);
}

}  // namespace detail

/// Distributes the Owned Particles of every rank of `comm` in equal space-filling-curve blocks.
/// Collective. Every rank must hold the same ParticleOptions and no ghosts (std::invalid_argument on
/// every rank otherwise).
template <int D>
void partition(Particles<D>& particles, MPI_Comm comm) {
    const ProfilingRegion region("sphiros::partition");
    using detail::checkMPI;
    int rank = 0, size = 1;
    checkMPI(MPI_Comm_rank(comm, &rank), "partition", "MPI_Comm_rank");
    checkMPI(MPI_Comm_size(comm, &size), "partition", "MPI_Comm_size");
    const int has_ghosts = particles.n_ghost() > 0;
    int any_ghosts       = 0;
    checkMPI(MPI_Allreduce(&has_ghosts, &any_ghosts, 1, MPI_INT, MPI_MAX, comm), "partition", "MPI_Allreduce");
    if (any_ghosts) throw std::invalid_argument("partition: no rank may hold ghosts before the partition");

    const unsigned long long n_local = particles.n_owned();
    unsigned long long total         = 0;
    checkMPI(MPI_Allreduce(&n_local, &total, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, comm), "partition", "MPI_Allreduce");
    if (total > static_cast<unsigned long long>(INT_MAX))
        throw std::length_error("partition: more than INT_MAX Particles");
    const int n = static_cast<int>(n_local), n_total = static_cast<int>(total);

    // The keys, over the global bounding box.
    const auto x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, particles.x);
    Real lo[D], hi[D];
    for (int a = 0; a < D; ++a) {
        lo[a] = INFINITY;
        hi[a] = -INFINITY;
        for (int k = 0; k < n; ++k) {
            lo[a] = std::min(lo[a], x(k, a));
            hi[a] = std::max(hi[a], x(k, a));
        }
    }
    static_assert(std::is_same_v<Real, double>, "the bounding box reduces MPI_DOUBLE");
    checkMPI(MPI_Allreduce(MPI_IN_PLACE, lo, D, MPI_DOUBLE, MPI_MIN, comm), "partition", "MPI_Allreduce");
    checkMPI(MPI_Allreduce(MPI_IN_PLACE, hi, D, MPI_DOUBLE, MPI_MAX, comm), "partition", "MPI_Allreduce");
    const std::vector<std::uint64_t> keys = detail::mortonKeys<D>(x, static_cast<std::size_t>(n), lo, hi);

    // Rank 0 orders every key, ties by (rank, store order), and sends each Particle its place.
    std::vector<int> counts(size), offsets(size + 1, 0);
    checkMPI(MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm), "partition", "MPI_Allgather");
    std::partial_sum(counts.begin(), counts.end(), offsets.begin() + 1);
    std::vector<std::uint64_t> all_keys(rank == 0 ? n_total : 0);
    checkMPI(MPI_Gatherv(keys.data(), n, MPI_UINT64_T, all_keys.data(), counts.data(), offsets.data(), MPI_UINT64_T, 0,
                         comm),
             "partition", "MPI_Gatherv");
    std::vector<int> place_of(rank == 0 ? n_total : 0);  // the place in the curve order of the j-th gathered key
    if (rank == 0) {
        std::vector<int> order(n_total);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return all_keys[i] < all_keys[j]; });
        for (int k = 0; k < n_total; ++k) place_of[order[k]] = k;
    }
    std::vector<int> place(n);
    checkMPI(MPI_Scatterv(place_of.data(), counts.data(), offsets.data(), MPI_INT, place.data(), n, MPI_INT, 0, comm),
             "partition", "MPI_Scatterv");

    // The blocks of the order: rank r holds places [first_r, first_r + count_r).
    std::vector<int> first(size + 1, 0);
    for (int r = 0; r < size; ++r) first[r + 1] = first[r] + static_cast<int>(detail::equalBlock(n_total, r, size).second);
    const auto owner = [&](int k) { return static_cast<int>(std::upper_bound(first.begin(), first.end(), k) - first.begin()) - 1; };

    // Send in place order: the rows to each rank are contiguous, and each carries its place.
    std::vector<int> send_rows(n);
    std::iota(send_rows.begin(), send_rows.end(), 0);
    std::sort(send_rows.begin(), send_rows.end(), [&](int i, int j) { return place[i] < place[j]; });
    std::vector<int> send_counts(size, 0), send_places(n);
    for (int j = 0; j < n; ++j) {
        send_places[j] = place[send_rows[j]];
        ++send_counts[owner(send_places[j])];
    }
    std::vector<int> recv_counts(size);
    checkMPI(MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, comm), "partition",
             "MPI_Alltoall");
    std::vector<int> send_offsets(size + 1, 0), recv_offsets(size + 1, 0);
    std::partial_sum(send_counts.begin(), send_counts.end(), send_offsets.begin() + 1);
    std::partial_sum(recv_counts.begin(), recv_counts.end(), recv_offsets.begin() + 1);
    const int n_mine = first[rank + 1] - first[rank];
    std::vector<int> recv_slots(n_mine);
    checkMPI(MPI_Alltoallv(send_places.data(), send_counts.data(), send_offsets.data(), MPI_INT, recv_slots.data(),
                           recv_counts.data(), recv_offsets.data(), MPI_INT, comm),
             "partition", "MPI_Alltoallv");
    for (int& slot : recv_slots) slot -= first[rank];

    particles.ensureCapacity(static_cast<std::size_t>(std::max(n, n_mine)));
    particles.forEachField([&](const FieldDescriptor& field, auto& view) {
        if (particles.allocated(field.group))
            detail::exchangeRows(view, send_rows, send_counts, recv_slots, recv_counts, comm);
    });
    particles.setCounts(static_cast<std::size_t>(n_mine), 0);
}

}  // namespace sphiros
