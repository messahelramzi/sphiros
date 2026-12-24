// The ghost-refresh seam (spec §6.3 stages 3 and 6, §8): one entry point per halo point, with the
// providers run in a fixed order. Ghost slots hold MPI ghosts first, then mirror ghosts, so a mirror
// ghost's source may be an MPI ghost. The MPI halo provider arrives with build ticket 12; until then a
// single rank has only mirror ghosts (ADR 0009).
#pragma once

#include <utility>
#include <vector>

#include "ghosts/mirror_ghosts.hpp"
#include "particles/particles.hpp"

namespace sphiros {

template <int D>
class GhostRefresh {
   public:
    explicit GhostRefresh(const std::vector<MirrorPlane<D>>& mirror_planes) : mirror_(mirror_planes) {}

    /// Halo point 1: rebuilds every ghost from scratch, carrying m, part_id, global id, x, v, ρ, u, h,
    /// p, c (+ s, history). Call after the EOS on Owned Particles, before the tree is built.
    void haloPointOne(Particles<D>& particles, Real kappa) {
        particles.setCounts(particles.n_owned(), 0);
        // MPI halo provider: ticket 12.
        mirror_.build(particles, kappa);
    }

    /// Halo point 2: updates Ω (and ∇v) in place on the ghosts of halo point 1, in the same order.
    void haloPointTwo(Particles<D>& particles) const {
        // MPI halo provider: ticket 12, before the mirror ghosts that may copy from MPI ghosts.
        mirror_.update(particles);
    }

    /// The source index of each mirror ghost, in mirror-ghost order.
    Kokkos::View<const int*> mirrorSources() const { return mirror_.sources(); }

   private:
    MirrorGhosts<D> mirror_;
};

}  // namespace sphiros
