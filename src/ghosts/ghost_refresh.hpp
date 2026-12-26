/// \file
/// The ghost-refresh seam (spec §6.3 stages 3 and 6, §8): one entry point per halo point, with the
/// providers run in a fixed order. Ghost slots hold MPI ghosts first, then mirror ghosts, so a mirror
/// ghost's source may be an MPI ghost (ADR 0009). On one rank there are only mirror ghosts.
#pragma once

#include <utility>
#include <vector>

#include <mpi.h>

#include "ghosts/mirror_ghosts.hpp"
#include "ghosts/mpi_halo.hpp"
#include "particles/particles.hpp"

namespace sphiros {

/// The ghost refresh: fills the ghost slots of the store at the two halo points of a rate evaluation,
/// the MPI halo first (with several ranks), then the mirror ghosts, whose sources may be MPI ghosts.
template <int D>
class GhostRefresh {
   public:
    /// `comm` holds the ranks sharing the Particles; MPI_COMM_SELF (one rank, no MPI call) by default.
    explicit GhostRefresh(const std::vector<MirrorPlane<D>>& mirror_planes, MPI_Comm comm = MPI_COMM_SELF)
        : mpi_(comm), mirror_(mirror_planes) {}

    /// Halo point 1: rebuilds every ghost from scratch, carrying m, part_id, global id, x, v, ρ, u, h,
    /// p, c (+ s, history). Call after the EOS on Owned Particles, before the tree is built. Collective
    /// over the communicator.
    void haloPointOne(Particles<D>& particles, Real kappa) {
        particles.setCounts(particles.n_owned(), 0);
        mpi_.build(particles, kappa);
        mirror_.build(particles, kappa);
    }

    /// Halo point 2: updates Ω (and ∇v) in place on the ghosts of halo point 1, in the same order.
    void haloPointTwo(Particles<D>& particles) {
        mpi_.update(particles);  // first: mirror ghosts may copy from MPI ghosts
        mirror_.update(particles);
    }

    /// The source index of each mirror ghost, in mirror-ghost order.
    Kokkos::View<const int*> mirrorSources() const { return mirror_.sources(); }

   private:
    MPIHalo<D> mpi_;          ///< the MPI halo provider (idle on one rank)
    MirrorGhosts<D> mirror_;  ///< the mirror-plane provider
};

}  // namespace sphiros
