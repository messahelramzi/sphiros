/// \file
/// The MPI halo provider of the ghost refresh: fixed ownership, send-lists from a
/// DistributedTree once per step, both halo points over the same lists.
///
///  - Halo point 1: remoteNeighbours gives the (rank, index) of every remote Owned Particle this rank
///    needs; the requests go to their owners (MPI_Alltoall of counts, MPI_Alltoallv of indices), which
///    keep them as their send-lists. The MPI ghosts land after the Owned Particles in (source rank,
///    source index) order.
///  - Halo point 2: the halo-point-2 fields (Ω, ∇v) over the same lists, into the same slots.
///  - Packing and unpacking run on the device into one contiguous buffer, a row of every halo field per
///    requested Particle, so each destination's rows are one contiguous segment: one MPI_Isend /
///    MPI_Irecv per neighbour rank and halo point. Each field starts at a multiple of 8 bytes in a row.
///    Buffers persist between steps. They are staged through the host unless SPHIROS_GPU_AWARE_MPI is
///    set (a build option, off by default).
///
/// Every rank must hold the same ParticleOptions (the same fields, so the same row layout): the
/// one-time partition and the restart give every rank the input's options.
///
/// On one rank there are no MPI ghosts and nothing is communicated.
#pragma once

#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "common/profiling.hpp"
#include "ghosts/mpi_check.hpp"
#include "neighbour_search/distributed_search.hpp"
#include "particles/field_rows.hpp"
#include "particles/particles.hpp"
#include "sphiros_config.hpp"

namespace sphiros {
namespace detail {

using HaloWord = std::uint64_t;  ///< buffer unit: 8 bytes, so every field in a row is 8-byte aligned

/// Component a of field row index(k) → row k of the buffer, at byte `offset` within the row.
template <class V>
struct PackRows {
    using T = typename V::non_const_value_type;  ///< the field's element type
    V view;                                      ///< the field packed
    Kokkos::View<const int*> index;              ///< the send-list: the local index of each row's Particle
    Kokkos::View<HaloWord*> buffer;              ///< the send buffer
    std::size_t row_words;                       ///< the buffer row size, in HaloWords
    std::size_t offset;                          ///< the field's byte offset within a row
    std::size_t components;                      ///< the field's components per Particle
    /// Packs element e = k · components + a.
    KOKKOS_FUNCTION void operator()(const std::size_t e) const {
        const std::size_t k = e / components, a = e % components;
        T* row = reinterpret_cast<T*>(reinterpret_cast<char*>(buffer.data() + k * row_words) + offset);
        row[a] = rowElement(view, static_cast<std::size_t>(index(k)), a);
    }
};

/// Row k of the buffer → component a of field row first + k.
template <class V>
struct UnpackRows {
    using T = typename V::non_const_value_type;  ///< the field's element type
    V view;                                      ///< the field unpacked
    Kokkos::View<const HaloWord*> buffer;        ///< the receive buffer
    std::size_t row_words;                       ///< the buffer row size, in HaloWords
    std::size_t offset;                          ///< the field's byte offset within a row
    std::size_t components;                      ///< the field's components per Particle
    std::size_t first;                           ///< the store slot of the first MPI ghost
    /// Unpacks element e = k · components + a.
    KOKKOS_FUNCTION void operator()(const std::size_t e) const {
        const std::size_t k = e / components, a = e % components;
        const T* row =
            reinterpret_cast<const T*>(reinterpret_cast<const char*>(buffer.data() + k * row_words) + offset);
        rowElement(view, first + k, a) = row[a];
    }
};

}  // namespace detail

/// The MPI halo: copies the Owned Particles other ranks need into their ghost slots, over send-lists
/// built once per step from a distributed tree; halo point 2 sends Ω and ∇v over the same lists.
template <int D>
class MPIHalo {
   public:
    /// MPI_COMM_SELF makes no MPI call at all, so single-rank code needs no MPI_Init.
    explicit MPIHalo(MPI_Comm comm) : comm_(comm) {
        if (comm_ == MPI_COMM_SELF) return;
        detail::checkMPI(MPI_Comm_size(comm_, &size_), "MPIHalo", "MPI_Comm_size");
    }

    /// Halo point 1: appends the MPI ghosts after the Owned Particles (call with no ghosts in the
    /// store), with those the periodic images of `box` within `reach` of a face need. Collective over
    /// the communicator.
    void build(Particles<D>& particles, Real kappa, const detail::PeriodicBox& box = {}, Real reach = 0) {
        const ProfilingRegion region("sphiros::MPIHalo::build");
        first_ghost_slot_ = particles.n_owned();
        if (size_ == 1) {
            n_recv_total_ = 0;
            return;
        }
        buildSendLists(particles, kappa, box, reach);
        particles.ensureCapacity(first_ghost_slot_ + n_recv_total_);
        particles.setCounts(particles.n_owned(), n_recv_total_);
        exchange(particles, HaloPoint::One);
    }

    /// Halo point 2: Ω (and ∇v) of the MPI ghosts of the last build, in place.
    void update(Particles<D>& particles) {
        const ProfilingRegion region("sphiros::MPIHalo::update");
        if (size_ == 1) return;
        if (particles.n_owned() != first_ghost_slot_ || particles.n_ghost() < n_recv_total_)
            throw std::logic_error("MPIHalo::update: the store changed since halo point 1");
        exchange(particles, HaloPoint::Two);
    }

    /// The number of MPI ghosts of the last build.
    std::size_t ghostCount() const { return n_recv_total_; }

   private:
    /// Halo point 1's set-up: which remote Particles this rank needs, sent to their owners as their
    /// send-lists (counts by MPI_Alltoall, indices by MPI_Alltoallv), and the receive layout.
    void buildSendLists(const Particles<D>& particles, Real kappa, const detail::PeriodicBox& box, Real reach) {
        const ProfilingRegion region("sphiros::MPIHalo::buildSendLists");
        const Kokkos::View<RemoteKey*> keys = remoteNeighbours<D>(particles, kappa, comm_, box, reach);
        const auto host_keys                = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, keys);
        recv_counts_.assign(size_, 0);
        std::vector<int> requests(host_keys.extent(0));
        for (std::size_t k = 0; k < host_keys.extent(0); ++k) {  // sorted by (rank, index)
            ++recv_counts_[remoteRank(host_keys(k))];
            requests[k] = remoteIndex(host_keys(k));
        }
        send_counts_.assign(size_, 0);
        detail::checkMPI(MPI_Alltoall(recv_counts_.data(), 1, MPI_INT, send_counts_.data(), 1, MPI_INT, comm_),
                         "MPIHalo", "MPI_Alltoall of the request counts");
        recv_offsets_            = offsets(recv_counts_);
        send_offsets_            = offsets(send_counts_);
        n_recv_total_            = static_cast<std::size_t>(recv_offsets_.back());
        const std::size_t n_send = static_cast<std::size_t>(send_offsets_.back());
        std::vector<int> send_index(n_send);
        detail::checkMPI(MPI_Alltoallv(requests.data(), recv_counts_.data(), recv_offsets_.data(), MPI_INT,
                                       send_index.data(), send_counts_.data(), send_offsets_.data(), MPI_INT, comm_),
                         "MPIHalo", "MPI_Alltoallv of the requests");
        Kokkos::realloc(Kokkos::view_alloc(Kokkos::WithoutInitializing), send_index_, n_send);
        Kokkos::deep_copy(send_index_, Kokkos::View<const int*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                                           send_index.data(), n_send));
    }

    /// Exclusive prefix sums with the total last (MPI displacements are int). Request counts are
    /// bounded by the Owned count (INT_MAX, checked by remoteNeighbours) times the ranks, so the sum is
    /// checked once more here.
    static std::vector<int> offsets(const std::vector<int>& counts) {
        std::vector<int> o(counts.size() + 1, 0);
        long long running = 0;
        for (std::size_t r = 0; r < counts.size(); ++r) {
            o[r] = static_cast<int>(running);
            running += counts[r];
            if (running > INT_MAX) throw std::length_error("MPIHalo: more than INT_MAX halo rows on one rank");
        }
        o.back() = static_cast<int>(running);
        return o;
    }

    /// Bytes of one field's row, rounded up to whole buffer words.
    template <class V>
    static std::size_t rowBytes(const V& view) {
        const std::size_t bytes = rowComponents(view) * sizeof(typename V::non_const_value_type);
        return (bytes + sizeof(detail::HaloWord) - 1) / sizeof(detail::HaloWord) * sizeof(detail::HaloWord);
    }

    /// Packs the fields of halo point `point` for the send-lists, exchanges them with the neighbour ranks
    /// and unpacks them into the ghost slots.
    void exchange(Particles<D>& particles, HaloPoint point) {
        const ProfilingRegion region("sphiros::MPIHalo::exchange");
        const auto selected = [&](const FieldDescriptor& field) {
            return field.halo == point && particles.allocated(field.group);
        };
        std::size_t row_bytes = 0;
        particles.forEachField([&](const FieldDescriptor& field, auto& view) {
            if (selected(field)) row_bytes += rowBytes(view);
        });
        if (row_bytes == 0) return;
        const std::size_t row_words = row_bytes / sizeof(detail::HaloWord);
        const std::size_t n_send    = send_index_.extent(0);
        growTo(send_, n_send * row_words, "sphiros::MPIHalo::send");
        growTo(recv_, n_recv_total_ * row_words, "sphiros::MPIHalo::recv");

        std::size_t offset = 0;
        particles.forEachField([&](const FieldDescriptor& field, auto& view) {
            if (!selected(field)) return;
            using V             = std::remove_reference_t<decltype(view)>;
            const std::size_t c = rowComponents(view);
            Kokkos::parallel_for("sphiros::MPIHalo::pack", n_send * c,
                                 detail::PackRows<V>{view, send_index_, send_, row_words, offset, c});
            offset += rowBytes(view);
        });
        Kokkos::fence("sphiros::MPIHalo::packed");
        auto send_buf = stage(send_, send_host_);
        auto recv_buf = stage(recv_, recv_host_);
        if constexpr (!SPHIROS_GPU_AWARE_MPI) Kokkos::deep_copy(send_buf, send_);

        MPI_Datatype row;
        detail::checkMPI(MPI_Type_contiguous(static_cast<int>(row_bytes), MPI_BYTE, &row), "MPIHalo",
                         "MPI_Type_contiguous");
        detail::checkMPI(MPI_Type_commit(&row), "MPIHalo", "MPI_Type_commit");
        const int tag = static_cast<int>(point);
        std::vector<MPI_Request> requests;
        for (int r = 0; r < size_; ++r)
            if (recv_counts_[r] > 0) {
                requests.emplace_back();
                detail::checkMPI(MPI_Irecv(recv_buf.data() + recv_offsets_[r] * row_words, recv_counts_[r], row, r, tag,
                                           comm_, &requests.back()),
                                 "MPIHalo", "MPI_Irecv");
            }
        for (int r = 0; r < size_; ++r)
            if (send_counts_[r] > 0) {
                requests.emplace_back();
                detail::checkMPI(MPI_Isend(send_buf.data() + send_offsets_[r] * row_words, send_counts_[r], row, r, tag,
                                           comm_, &requests.back()),
                                 "MPIHalo", "MPI_Isend");
            }
        detail::checkMPI(MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE),
                         "MPIHalo", "MPI_Waitall");
        MPI_Type_free(&row);
        if constexpr (!SPHIROS_GPU_AWARE_MPI) Kokkos::deep_copy(recv_, recv_buf);

        offset = 0;
        particles.forEachField([&](const FieldDescriptor& field, auto& view) {
            if (!selected(field)) return;
            using V             = std::remove_reference_t<decltype(view)>;
            const std::size_t c = rowComponents(view);
            Kokkos::parallel_for("sphiros::MPIHalo::unpack", n_recv_total_ * c,
                                 detail::UnpackRows<V>{view, recv_, row_words, offset, c, first_ghost_slot_});
            offset += rowBytes(view);
        });
    }

    /// Grows a buffer (never shrinks it), so steady steps allocate nothing.
    static void growTo(Kokkos::View<detail::HaloWord*>& buffer, std::size_t words, const char* label) {
        if (buffer.extent(0) < words)
            buffer = Kokkos::View<detail::HaloWord*>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, std::string(label)), words);
    }

    /// The host mirror type of a halo buffer.
    using HostBuffer = Kokkos::View<detail::HaloWord*>::host_mirror_type;
    /// The buffer MPI reads or writes: the device View itself with GPU-aware MPI, else its persistent
    /// host mirror (resized with the device buffer).
    static auto stage(const Kokkos::View<detail::HaloWord*>& device, HostBuffer& host) {
        if constexpr (SPHIROS_GPU_AWARE_MPI) {
            return device;
        } else {
            if (host.extent(0) != device.extent(0)) host = Kokkos::create_mirror_view(device);
            return host;
        }
    }

    MPI_Comm comm_;                     ///< the ranks sharing the Particles
    int size_                     = 1;  ///< the number of ranks in comm_
    std::size_t first_ghost_slot_ = 0;  ///< the store slot of the first MPI ghost (n_owned at halo point 1)
    std::size_t n_recv_total_     = 0;  ///< the number of MPI ghosts received
    std::vector<int> send_counts_;      ///< per rank, the Particles sent to it
    std::vector<int> recv_counts_;      ///< per rank, the Particles received from it
    std::vector<int> send_offsets_;     ///< per rank, its first entry in send_index_
    std::vector<int> recv_offsets_;     ///< per rank, its first ghost among the received
    Kokkos::View<int*> send_index_{"sphiros::MPIHalo::send_index",
                                   0};  ///< the send-lists: local indices, rank after rank
    Kokkos::View<detail::HaloWord*> send_{"sphiros::MPIHalo::send", 0};  ///< the packed send buffer
    Kokkos::View<detail::HaloWord*> recv_{"sphiros::MPIHalo::recv", 0};  ///< the packed receive buffer
    HostBuffer send_host_;  ///< send_'s host mirror (without GPU-aware MPI)
    HostBuffer recv_host_;  ///< recv_'s host mirror (without GPU-aware MPI)
};

}  // namespace sphiros
