/// \file
/// The ghost-refresh seam (spec §6.3 stages 3 and 6, §8): one entry point per halo point, with the
/// providers run in a fixed order. Ghost slots hold MPI ghosts first, then periodic images, then mirror
/// ghosts, so a periodic image's source may be an MPI ghost and a mirror ghost's source any of them
/// (ADR 0009). On one rank there are no MPI ghosts.
#pragma once

#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <mpi.h>

#include "common/periodic.hpp"
#include "common/profiling.hpp"
#include "ghosts/mirror_ghosts.hpp"
#include "ghosts/mpi_check.hpp"
#include "ghosts/mpi_halo.hpp"
#include "ghosts/periodic_ghosts.hpp"
#include "particles/particles.hpp"

namespace sphiros {
namespace detail {

/// The largest h of the Owned Particles of every rank in `comm`. A free function: nvcc refuses an
/// extended lambda in a private member function.
template <int D>
Real globalMaxH(const Particles<D>& particles, MPI_Comm comm) {
    const ProfilingRegion region("sphiros::globalMaxH");
    static_assert(std::is_same_v<Real, double>, "the reduction sends MPI_DOUBLE");
    Real h_max                        = 0;
    const Kokkos::View<const Real*> h = particles.h;
    Kokkos::parallel_reduce(
        "sphiros::GhostRefresh::h_max", particles.n_owned(),
        KOKKOS_LAMBDA(const std::size_t i, Real& m) { m = Kokkos::max(m, h(i)); }, Kokkos::Max<Real>(h_max));
    if (comm != MPI_COMM_SELF)
        checkMPI(MPI_Allreduce(MPI_IN_PLACE, &h_max, 1, MPI_DOUBLE, MPI_MAX, comm), "GhostRefresh",
                 "MPI_Allreduce of h_max");
    return h_max;
}

}  // namespace detail

/// The ghost refresh: fills the ghost slots of the store at the two halo points of a rate evaluation,
/// the MPI halo first (with several ranks), then the periodic images, then the mirror ghosts.
template <int D>
class GhostRefresh {
   public:
    /// `comm` holds the ranks sharing the Particles; MPI_COMM_SELF (one rank, no MPI call) by default.
    explicit GhostRefresh(const std::vector<MirrorPlane<D>>& mirror_planes, MPI_Comm comm = MPI_COMM_SELF)
        : GhostRefresh(mirror_planes, {}, comm) {}

    /// With periodic axes too. Throws std::invalid_argument for a bad axis or for a mirror plane whose
    /// normal has a component along a periodic axis.
    GhostRefresh(const std::vector<MirrorPlane<D>>& mirror_planes, const std::vector<PeriodicAxis>& periodic,
                 MPI_Comm comm = MPI_COMM_SELF)
        : comm_(comm), mpi_(comm), periodic_(periodic), mirror_(mirror_planes) {
        for (std::size_t k = 0; k < mirror_planes.size(); ++k)
            for (const PeriodicAxis& a : periodic)
                if (std::abs(mirror_planes[k].normal[a.axis]) > 1e-12)
                    throw std::invalid_argument("mirror plane " + std::to_string(k) + " crosses the periodic axis " +
                                                std::to_string(a.axis));
    }

    /// Halo point 1: wraps the Owned positions into the periodic ranges, then rebuilds every ghost from
    /// scratch, carrying m, part_id, global id, x, v, ρ, u, h, p, c (+ s, history). Call after the EOS
    /// on Owned Particles, before the tree is built. Collective over the communicator.
    void haloPointOne(Particles<D>& particles, Real kappa) {
        const ProfilingRegion region("sphiros::GhostRefresh::haloPointOne");
        particles.setCounts(particles.n_owned(), 0);
        if (!periodic_.active()) {
            mpi_.build(particles, kappa);
            mirror_.build(particles, kappa);
            return;
        }
        periodic_.wrap(particles);
        const Real reach = kappa * detail::globalMaxH(particles, comm_);  // the same on every rank: the range check agrees
        mpi_.build(particles, kappa, periodic_.box(), reach);
        periodic_.build(particles, reach);
        mirror_.build(particles, kappa);
    }

    /// Halo point 2: updates Ω (and ∇v) in place on the ghosts of halo point 1, in the same order.
    void haloPointTwo(Particles<D>& particles) {
        const ProfilingRegion region("sphiros::GhostRefresh::haloPointTwo");
        mpi_.update(particles);  // first: periodic and mirror ghosts may copy from MPI ghosts
        periodic_.update(particles);
        mirror_.update(particles);
    }

    /// The number of MPI ghosts of the last halo point 1; they fill the first ghost slots.
    std::size_t mpiGhostCount() const { return mpi_.ghostCount(); }

    /// The source index of each mirror ghost, in mirror-ghost order.
    Kokkos::View<const int*> mirrorSources() const { return mirror_.sources(); }

   private:
    MPI_Comm comm_;                ///< the ranks sharing the Particles
    MPIHalo<D> mpi_;               ///< the MPI halo provider (idle on one rank)
    PeriodicGhosts<D> periodic_;   ///< the periodic provider (idle without periodic axes)
    MirrorGhosts<D> mirror_;       ///< the mirror-plane provider
};

}  // namespace sphiros
