/// \file
/// Periodic boundary ghosts (ticket 19), the provider that runs after the MPI halo and before the
/// mirror ghosts in the ghost refresh:
///
///  - Sources are every Particle already in the store (Owned, then MPI Ghosts). A source within reach
///    of a periodic face gets an image shifted by ±L along that axis, and the corner images where it is
///    near faces of several axes (common/periodic.hpp).
///  - An image is its source with x shifted: velocity, stress, ∇v and every other field travel
///    unchanged. Each image keeps its source index; halo point 2 copies Ω and ∇v from it.
///  - The mirror provider runs after this one, so walls on the other axes reflect the images too.
#pragma once

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "common/periodic.hpp"
#include "common/profiling.hpp"
#include "common/real.hpp"
#include "common/tensors.hpp"
#include "ghosts/mirror_ghosts.hpp"
#include "particles/particles.hpp"

namespace sphiros {

/// The periodic provider: builds periodic images after the Particles already in the store and
/// refreshes them at halo point 2.
template <int D>
class PeriodicGhosts {
   public:
    /// Throws std::invalid_argument for a bad axis (see detail::periodicBox).
    explicit PeriodicGhosts(const std::vector<PeriodicAxis>& axes) : box_(detail::periodicBox<D>(axes)) {}

    /// Whether there is any periodic axis.
    bool active() const { return box_.count > 0; }
    /// The periodic axes, as device data.
    const detail::PeriodicBox& box() const { return box_; }

    /// Wraps the Owned positions into their ranges along every periodic axis.
    void wrap(Particles<D>& particles) const {
        const ProfilingRegion region("sphiros::PeriodicGhosts::wrap");
        if (!active()) return;
        const auto box                 = box_;
        const Kokkos::View<Real* [D]> x = particles.x;
        Kokkos::parallel_for(
            "sphiros::PeriodicGhosts::wrap", particles.n_owned(), KOKKOS_LAMBDA(const std::size_t i) {
                Vec<D> xi;
                for (int a = 0; a < D; ++a) xi[a] = x(i, a);
                xi = detail::wrap<D>(box, xi);
                for (int a = 0; a < D; ++a) x(i, a) = xi[a];
            });
    }

    /// Halo point 1: appends the images of every Particle in [0, size()) within `reach` of a periodic
    /// face, carrying the halo-point-1 fields. Throws std::runtime_error if a range is shorter than
    /// 2·reach (a Particle would see both a neighbour and its image).
    void build(Particles<D>& particles, Real reach) {
        const ProfilingRegion region("sphiros::PeriodicGhosts::build");
        first_ = particles.size();
        if (!active()) return;
        for (int k = 0; k < box_.count; ++k)
            if (box_.length[k] < 2 * reach)
                throw std::runtime_error("periodic: the range of axis " + std::to_string(box_.axis[k]) + " is " +
                                         std::to_string(box_.length[k]) + ", shorter than 2κh_max = " +
                                         std::to_string(2 * reach));
        const std::size_t n_src = first_;
        Kokkos::realloc(Kokkos::view_alloc(Kokkos::WithoutInitializing), offset_, n_src);
        const auto box                            = box_;
        const auto offset                         = offset_;
        const Kokkos::View<const Real* [D]> x_src = particles.x;
        std::size_t total                         = 0;
        Kokkos::parallel_scan(
            "sphiros::PeriodicGhosts::count", n_src,
            KOKKOS_LAMBDA(const std::size_t i, std::size_t& running, const bool final) {
                if (final) offset(i) = static_cast<int>(running);
                Vec<D> xi;
                for (int a = 0; a < D; ++a) xi[a] = x_src(i, a);
                running += static_cast<std::size_t>(
                    detail::imageCount(detail::nearMask(box, detail::nearFaces<D>(box, xi, reach))));
            },
            total);

        particles.ensureCapacity(n_src + total);
        particles.setCounts(particles.n_owned(), particles.n_ghost() + total);
        Kokkos::realloc(Kokkos::view_alloc(Kokkos::WithoutInitializing), source_, total);
        const auto source             = source_;
        const std::size_t first       = first_;
        const Kokkos::View<Real* [D]> x = particles.x;  // after any regrowth
        Kokkos::parallel_for(
            "sphiros::PeriodicGhosts::images", n_src, KOKKOS_LAMBDA(const std::size_t i) {
                Vec<D> xi;
                for (int a = 0; a < D; ++a) xi[a] = x(i, a);
                const Kokkos::Array<int, 3> side = detail::nearFaces<D>(box, xi, reach);
                const std::uint32_t mask         = detail::nearMask(box, side);
                int slot                         = offset(i);
                for (std::uint32_t set = 1; set < 8u; ++set) {
                    if ((set & mask) != set) continue;  // the one data-dependent write
                    const Vec<D> shift = detail::imageShift<D>(box, side, set);
                    for (int a = 0; a < D; ++a) x(first + slot, a) = xi[a] + shift[a];
                    source(slot) = static_cast<int>(i);
                    ++slot;
                }
            });
        copyHaloFields(particles, HaloPoint::One);
    }

    /// Halo point 2: Ω (and ∇v) of every image from its source, unchanged.
    void update(Particles<D>& particles) const {
        const ProfilingRegion region("sphiros::PeriodicGhosts::update");
        if (first_ + source_.extent(0) > particles.size())
            throw std::logic_error("PeriodicGhosts::update: the store changed since halo point 1");
        copyHaloFields(particles, HaloPoint::Two);
    }

   private:
    /// Copies the fields of halo point `point` from each image's source into the image, all but x
    /// (shifted by build).
    void copyHaloFields(Particles<D>& particles, HaloPoint point) const {
        const std::size_t n = source_.extent(0);
        if (n == 0) return;
        particles.forEachField([&](const FieldDescriptor& field, auto& view) {
            if (field.halo != point || !particles.allocated(field.group) || field.id == FieldId::x) return;
            using V = std::remove_reference_t<decltype(view)>;
            Kokkos::parallel_for("sphiros::PeriodicGhosts::copy", n, detail::CopyFromSource<V>{view, source_, first_});
        });
    }

    detail::PeriodicBox box_;                          ///< the periodic axes
    Kokkos::View<int*> offset_{"periodic_offset", 0};  ///< per source Particle, its first image (an exclusive scan)
    Kokkos::View<int*> source_{"periodic_source", 0};  ///< per image, its source Particle
    std::size_t first_ = 0;                            ///< the store slot of the first image
};

}  // namespace sphiros
