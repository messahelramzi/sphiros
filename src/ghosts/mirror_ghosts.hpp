/// \file
/// Mirror-plane boundary ghosts, the provider that runs after the MPI halo in the
/// ghost refresh:
///
///  - Sources are every Particle already in the store (Owned, then MPI Ghosts). A source within κh_max
///    of a plane gets one image per *image set*: a non-empty set of mutually orthogonal planes it is
///    within reach of. One plane is a face image; two are a 2D corner or a 3D edge; three a 3D vertex.
///  - An image is the successive reflections in its planes (orthogonal reflections commute). For two
///    orthogonal planes in 2D this is the point reflection through their intersection, and the
///    velocity is the two plane rules in turn: stick ∘ stick = +v and slip ∘ slip = −v, and a slip/stick
///    corner is well defined.
///  - Planes must be pairwise orthogonal or parallel; parallel planes never share an image set. A
///    moving wall shares an image set only with slip planes whose normal is orthogonal to v_w, the
///    one case where its rule commutes with the other planes'.
///  - Per plane, with R = I − 2nnᵀ: x' = p + R(x − p); slip v' = Rv, stick v' = 2v_w − v (v_w the
///    wall's tangential velocity, 0 by default: a moving no-slip wall). s' = RsR for both
///    rules (a reflected stress field). ∇v follows the velocity rule: R∇vR for slip, −∇vR for stick.
///    history is copied. Other carried fields are copied unchanged.
///  - Each mirror ghost keeps its source index; halo point 2 copies Ω (and reflects ∇v) from it.
///
/// The plane loops run over every plane with a 0/1 factor per plane, so the kernels are branch-free
/// (G-02) apart from the one data-dependent write of an image's slot.
#pragma once

#include <Kokkos_Core.hpp>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/choices.hpp"
#include "common/plane_pair.hpp"
#include "common/profiling.hpp"
#include "common/real.hpp"
#include "common/tensors.hpp"
#include "particles/particles.hpp"

namespace sphiros {

/// A mirror plane: a point on it, its unit normal, its velocity rule and, for a stick plane, the
/// wall's velocity.
template <int D>
struct MirrorPlane {
    Vec<D> point;                        ///< a point on the plane
    Vec<D> normal;                       ///< the unit normal, pointing out of the domain
    MirrorType type = MirrorType::slip;  ///< how a ghost's velocity is set
    Vec<D> velocity{};                   ///< a stick wall's tangential velocity v_w (0: a fixed wall)
};

namespace detail {

/// Plane k as device data: point, normal and slip flag (1 slip, 0 stick). Holds Views, so it is not
/// trivially copyable; DEV-08 allows Views in captured structs.
template <int D>
struct PlaneSet {
    Kokkos::View<const Real* [D]> point;     ///< per plane, a point on it
    Kokkos::View<const Real* [D]> normal;    ///< per plane, its outward unit normal
    Kokkos::View<const Real*> slip;          ///< per plane, 1 for slip, 0 for stick
    Kokkos::View<const Real* [D]> velocity;  ///< per plane, the wall velocity v_w (0 for slip)
    int count = 0;                           ///< the number of planes
};

/// row(dst + g) = row(source(g)) for every mirror ghost g, any field shape.
template <class V>
struct CopyFromSource {
    V view;                           ///< the field copied
    Kokkos::View<const int*> source;  ///< per mirror ghost, its source Particle
    std::size_t first;                ///< the store slot of the first mirror ghost
    /// Copies the row of ghost g's source into ghost g.
    KOKKOS_FUNCTION void operator()(const std::size_t g) const {
        const std::size_t to = first + g;
        const int from       = source(g);
        if constexpr (V::rank == 1) {
            view(to) = view(from);
        } else if constexpr (V::rank == 2) {
            for (std::size_t k = 0; k < view.extent(1); ++k) view(to, k) = view(from, k);
        } else {
            for (std::size_t a = 0; a < view.extent(1); ++a)
                for (std::size_t b = 0; b < view.extent(2); ++b) view(to, a, b) = view(from, a, b);
        }
    }
};

/// Whether source i lies within reach of each plane, as a bit mask (bit k for plane k).
template <int D>
KOKKOS_INLINE_FUNCTION std::uint32_t nearMask(const PlaneSet<D>& planes, const Kokkos::View<const Real* [D]>& x, int i,
                                              Real reach) {
    std::uint32_t mask = 0;
    for (int k = 0; k < planes.count; ++k) {
        Real d = 0;
        for (int a = 0; a < D; ++a) d += (x(i, a) - planes.point(k, a)) * planes.normal(k, a);
        mask |= static_cast<std::uint32_t>(Kokkos::abs(d) < reach) << k;
    }
    return mask;
}

/// Number of image sets whose planes are all within reach.
KOKKOS_INLINE_FUNCTION int imageCount(const Kokkos::View<const std::uint32_t*>& sets, std::uint32_t mask) {
    int n = 0;
    for (std::size_t c = 0; c < sets.extent(0); ++c) n += static_cast<int>((mask & sets(c)) == sets(c));
    return n;
}

/// M ← R M with R = I − 2·in_set·nnᵀ (in_set = 0 leaves M unchanged); M is D×D row-major.
template <int D>
KOKKOS_INLINE_FUNCTION void reflectRows(Tensor<D>& m, const Vec<D>& n, Real in_set) {
    for (int c = 0; c < D; ++c) {
        Real nm = 0;
        for (int a = 0; a < D; ++a) nm += n[a] * m[a * D + c];
        for (int a = 0; a < D; ++a) m[a * D + c] -= 2 * in_set * n[a] * nm;
    }
}
/// M ← M R.
template <int D>
KOKKOS_INLINE_FUNCTION void reflectColumns(Tensor<D>& m, const Vec<D>& n, Real in_set) {
    for (int a = 0; a < D; ++a) {
        Real mn = 0;
        for (int c = 0; c < D; ++c) mn += m[a * D + c] * n[c];
        for (int c = 0; c < D; ++c) m[a * D + c] -= 2 * in_set * mn * n[c];
    }
}

/// Voigt-like index of the symmetric component (a, b), in the order of tensors.hpp.
template <int D>
KOKKOS_INLINE_FUNCTION int symIndex(int a, int b) {
    if constexpr (D == 1) {
        return 0;
    } else if constexpr (D == 2) {
        return a == b ? a : 2;
    } else {
        constexpr int off[3][3] = {{0, 3, 4}, {3, 1, 5}, {4, 5, 2}};
        return off[a][b];
    }
}

/// x, v (and s) of every mirror ghost from its source and image set (halo point 1).
template <int D>
struct ReflectState {
    PlaneSet<D> planes;                            ///< the planes
    Kokkos::View<Real* [D]> x;                     ///< positions, sources read and ghosts written
    Kokkos::View<Real* [D]> v;                     ///< velocities, likewise
    Kokkos::View<const int*> source;               ///< per mirror ghost, its source Particle
    Kokkos::View<const std::uint32_t*> image_set;  ///< per mirror ghost, the planes it reflects in (bit mask)
    std::size_t first;                             ///< the store slot of the first mirror ghost
    /// Writes mirror ghost g from its source.
    KOKKOS_FUNCTION void operator()(const std::size_t g) const {
        const std::size_t to = first + g;
        const int from       = source(g);
        Vec<D> xg, vg;
        for (int a = 0; a < D; ++a) {
            xg[a] = x(from, a);
            vg[a] = v(from, a);
        }
        for (int k = 0; k < planes.count; ++k) {
            const Real in_set = static_cast<Real>((image_set(g) >> k) & 1u);
            const Real slip   = planes.slip(k);
            Real dx = 0, vn = 0;
            for (int a = 0; a < D; ++a) {
                dx += (xg[a] - planes.point(k, a)) * planes.normal(k, a);
                vn += vg[a] * planes.normal(k, a);
            }
            for (int a = 0; a < D; ++a) {
                xg[a] -= 2 * in_set * dx * planes.normal(k, a);
                vg[a] -= 2 * in_set * (slip * vn * planes.normal(k, a) + (1 - slip) * (vg[a] - planes.velocity(k, a)));
            }
        }
        for (int a = 0; a < D; ++a) {
            x(to, a) = xg[a];
            v(to, a) = vg[a];
        }
    }
};

/// s' = R s R per plane of the image set, for both rules (halo point 1, evolved-stress group).
template <int D>
struct ReflectStress {
    PlaneSet<D> planes;                            ///< the planes
    Kokkos::View<Real * [NSym(D)]> s;              ///< deviatoric stress, sources read and ghosts written
    Kokkos::View<const int*> source;               ///< per mirror ghost, its source Particle
    Kokkos::View<const std::uint32_t*> image_set;  ///< per mirror ghost, the planes it reflects in (bit mask)
    std::size_t first;                             ///< the store slot of the first mirror ghost
    /// Writes mirror ghost g from its source.
    KOKKOS_FUNCTION void operator()(const std::size_t g) const {
        Tensor<D> m;
        for (int a = 0; a < D; ++a)
            for (int b = 0; b < D; ++b) m[a * D + b] = s(source(g), symIndex<D>(a, b));
        for (int k = 0; k < planes.count; ++k) {
            const Real in_set = static_cast<Real>((image_set(g) >> k) & 1u);
            Vec<D> n;
            for (int a = 0; a < D; ++a) n[a] = planes.normal(k, a);
            reflectRows<D>(m, n, in_set);
            reflectColumns<D>(m, n, in_set);
        }
        for (int a = 0; a < D; ++a)
            for (int b = a; b < D; ++b) s(first + g, symIndex<D>(a, b)) = m[a * D + b];
    }
};

/// ∇v' = R∇vR (slip) or −∇vR (stick) per plane of the image set (halo point 2, gradient group).
template <int D>
struct ReflectVelocityGradient {
    PlaneSet<D> planes;                            ///< the planes
    Kokkos::View<Real* [D][D]> grad_v;             ///< velocity gradient, sources read and ghosts written
    Kokkos::View<const int*> source;               ///< per mirror ghost, its source Particle
    Kokkos::View<const std::uint32_t*> image_set;  ///< per mirror ghost, the planes it reflects in (bit mask)
    std::size_t first;                             ///< the store slot of the first mirror ghost
    /// Writes mirror ghost g from its source.
    KOKKOS_FUNCTION void operator()(const std::size_t g) const {
        Tensor<D> m;
        for (int a = 0; a < D; ++a)
            for (int b = 0; b < D; ++b) m[a * D + b] = grad_v(source(g), a, b);
        for (int k = 0; k < planes.count; ++k) {
            const Real in_set = static_cast<Real>((image_set(g) >> k) & 1u);
            const Real slip   = planes.slip(k);
            Vec<D> n;
            for (int a = 0; a < D; ++a) n[a] = planes.normal(k, a);
            // Left factor: R_b for slip, (1 − 2b) I for stick; right factor R_b for both.
            Tensor<D> left = m;
            reflectRows<D>(left, n, in_set);
            const Real stick_scale = 1 - 2 * in_set;
            for (int e = 0; e < D * D; ++e) m[e] = slip * left[e] + (1 - slip) * stick_scale * m[e];
            reflectColumns<D>(m, n, in_set);
        }
        for (int a = 0; a < D; ++a)
            for (int b = 0; b < D; ++b) grad_v(first + g, a, b) = m[a * D + b];
    }
};

}  // namespace detail

/// The mirror provider: builds mirror ghosts after the Particles already in the store and refreshes
/// them at halo point 2.
template <int D>
class MirrorGhosts {
   public:
    /// Throws std::invalid_argument if a normal is not unit length, if two planes are neither
    /// orthogonal nor parallel, if there are more than 16 planes, or if a wall velocity is set on a slip
    /// plane, is not tangential, or meets an orthogonal plane it does not commute with (a stick plane,
    /// or a slip plane whose normal is not orthogonal to v_w).
    explicit MirrorGhosts(const std::vector<MirrorPlane<D>>& planes) {
        constexpr Real tol = 1e-9;
        if (planes.size() > 16) throw std::invalid_argument("MirrorGhosts: at most 16 mirror planes");
        const int n = static_cast<int>(planes.size());
        for (int k = 0; k < n; ++k)
            if (!(std::abs(dot(planes[k].normal, planes[k].normal) - 1) < tol))
                throw std::invalid_argument("MirrorGhosts: plane " + std::to_string(k) + " normal is not unit length");
        const auto moving = [&](int k) { return dot(planes[k].velocity, planes[k].velocity) > 0; };
        for (int k = 0; k < n; ++k) {
            if (moving(k) && planes[k].type == MirrorType::slip)
                throw std::invalid_argument("MirrorGhosts: plane " + std::to_string(k) +
                                            " is slip: only a stick plane takes a velocity");
            if (!(std::abs(dot(planes[k].velocity, planes[k].normal)) < tol))
                throw std::invalid_argument("MirrorGhosts: plane " + std::to_string(k) +
                                            " velocity is not tangential to the plane");
        }
        std::vector<std::uint32_t> orthogonal(n, 0);  // bit j of orthogonal[k]: planes j and k are orthogonal
        for (int j = 0; j < n; ++j)
            for (int k = j + 1; k < n; ++k) {
                const PlanePair pair = planePair(dot(planes[j].normal, planes[k].normal));
                if (pair == PlanePair::orthogonal) {
                    orthogonal[j] |= 1u << k;
                    orthogonal[k] |= 1u << j;
                    for (const auto [w, o] : {std::pair{j, k}, std::pair{k, j}})
                        if (moving(w) && (planes[o].type == MirrorType::stick ||
                                          !(std::abs(dot(planes[w].velocity, planes[o].normal)) < tol)))
                            throw std::invalid_argument(
                                "MirrorGhosts: the moving wall " + std::to_string(w) + " meets plane " +
                                std::to_string(o) +
                                ": a moving wall may meet only slip planes whose normal is orthogonal to its velocity");
                } else if (pair == PlanePair::oblique) {
                    throw std::invalid_argument("MirrorGhosts: planes " + std::to_string(j) + " and " +
                                                std::to_string(k) + " are neither orthogonal nor parallel");
                }
            }
        // Image sets: non-empty sets of mutually orthogonal planes (at most D of them).
        std::vector<std::uint32_t> sets;
        for (std::uint64_t set = 1; set < (std::uint64_t{1} << n); ++set) {
            bool ok = std::popcount(set) <= D;  // at most D mutually orthogonal planes
            for (int k = 0; k < n && ok; ++k)
                if ((set >> k) & 1u) ok = ((set & ~(std::uint64_t{1} << k)) & ~std::uint64_t{orthogonal[k]}) == 0;
            if (ok) sets.push_back(static_cast<std::uint32_t>(set));
        }

        Kokkos::View<Real* [D]> point("mirror_point", n), normal("mirror_normal", n);
        Kokkos::View<Real*> slip("mirror_slip", n);
        Kokkos::View<Real* [D]> velocity("mirror_velocity", n);
        Kokkos::View<std::uint32_t*> image_sets("mirror_image_sets", sets.size());
        auto host_point    = Kokkos::create_mirror_view(point);
        auto host_normal   = Kokkos::create_mirror_view(normal);
        auto host_slip     = Kokkos::create_mirror_view(slip);
        auto host_velocity = Kokkos::create_mirror_view(velocity);
        auto host_sets     = Kokkos::create_mirror_view(image_sets);
        for (int k = 0; k < n; ++k) {
            for (int a = 0; a < D; ++a) {
                host_point(k, a)    = planes[k].point[a];
                host_normal(k, a)   = planes[k].normal[a];
                host_velocity(k, a) = planes[k].velocity[a];
            }
            host_slip(k) = planes[k].type == MirrorType::slip ? 1 : 0;
        }
        for (std::size_t c = 0; c < sets.size(); ++c) host_sets(c) = sets[c];
        Kokkos::deep_copy(point, host_point);
        Kokkos::deep_copy(normal, host_normal);
        Kokkos::deep_copy(slip, host_slip);
        Kokkos::deep_copy(velocity, host_velocity);
        Kokkos::deep_copy(image_sets, host_sets);
        planes_     = {point, normal, slip, velocity, n};
        image_sets_ = image_sets;
    }

    /// Halo point 1: appends mirror ghosts of every Particle in [0, size()) within κh_max of a plane,
    /// carrying the halo-point-1 fields. Grows the store as needed.
    void build(Particles<D>& particles, Real kappa) {
        const ProfilingRegion region("sphiros::MirrorGhosts::build");
        const std::size_t n_src           = particles.size();
        first_                            = n_src;
        Real h_max                        = 0;
        const Kokkos::View<const Real*> h = particles.h;
        Kokkos::parallel_reduce(
            "sphiros::MirrorGhosts::h_max", n_src,
            KOKKOS_LAMBDA(const std::size_t i, Real& m) { m = Kokkos::max(m, h(i)); }, Kokkos::Max<Real>(h_max));
        const Real reach = kappa * h_max;

        Kokkos::realloc(Kokkos::view_alloc(Kokkos::WithoutInitializing), offset_, n_src);
        const auto planes                         = planes_;
        const auto sets                           = image_sets_;
        const auto offset                         = offset_;
        const Kokkos::View<const Real* [D]> x_src = particles.x;
        std::size_t total                         = 0;
        Kokkos::parallel_scan(
            "sphiros::MirrorGhosts::count", n_src,
            KOKKOS_LAMBDA(const std::size_t i, std::size_t& running, const bool final) {
                if (final) offset(i) = static_cast<int>(running);
                running += static_cast<std::size_t>(
                    detail::imageCount(sets, detail::nearMask<D>(planes, x_src, static_cast<int>(i), reach)));
            },
            total);

        particles.ensureCapacity(n_src + total);
        particles.setCounts(particles.n_owned(), particles.n_ghost() + total);
        Kokkos::realloc(Kokkos::view_alloc(Kokkos::WithoutInitializing), source_, total);
        Kokkos::realloc(Kokkos::view_alloc(Kokkos::WithoutInitializing), image_set_, total);
        const auto source                     = source_;
        const auto image_set                  = image_set_;
        const Kokkos::View<const Real* [D]> x = particles.x;  // after any regrowth
        Kokkos::parallel_for(
            "sphiros::MirrorGhosts::sources", n_src, KOKKOS_LAMBDA(const std::size_t i) {
                const std::uint32_t mask = detail::nearMask<D>(planes, x, static_cast<int>(i), reach);
                int slot                 = offset(i);
                for (std::size_t c = 0; c < sets.extent(0); ++c) {
                    if ((mask & sets(c)) != sets(c)) continue;  // the one data-dependent write
                    source(slot)    = static_cast<int>(i);
                    image_set(slot) = sets(c);
                    ++slot;
                }
            });

        copyHaloFields(particles, HaloPoint::One);
        if (total == 0) return;
        Kokkos::parallel_for("sphiros::MirrorGhosts::reflect_state", total,
                             detail::ReflectState<D>{planes_, particles.x, particles.v, source_, image_set_, first_});
        if (particles.allocated(FieldGroup::EvolvedStress))
            Kokkos::parallel_for("sphiros::MirrorGhosts::reflect_stress", total,
                                 detail::ReflectStress<D>{planes_, particles.s, source_, image_set_, first_});
    }

    /// Halo point 2: Ω (and ∇v, reflected) of every mirror ghost from its source, after the sources
    /// (Owned and MPI Ghost Particles) are up to date.
    void update(Particles<D>& particles) const {
        const ProfilingRegion region("sphiros::MirrorGhosts::update");
        if (first_ + source_.extent(0) != particles.size())
            throw std::logic_error("MirrorGhosts::update: the store changed since halo point 1");
        copyHaloFields(particles, HaloPoint::Two);
        if (source_.extent(0) == 0 || !particles.allocated(FieldGroup::Gradient)) return;
        Kokkos::parallel_for(
            "sphiros::MirrorGhosts::reflect_grad_v", source_.extent(0),
            detail::ReflectVelocityGradient<D>{planes_, particles.grad_v, source_, image_set_, first_});
    }

    /// The source index of each mirror ghost, in ghost order (the ghost in slot first + g has source(g)).
    Kokkos::View<const int*> sources() const { return source_; }

   private:
    /// a · b.
    static Real dot(const Vec<D>& a, const Vec<D>& b) {
        Real s = 0;
        for (int k = 0; k < D; ++k) s += a[k] * b[k];
        return s;
    }

    /// Copies the fields of halo point `point` from each mirror ghost's source into the ghost.
    void copyHaloFields(Particles<D>& particles, HaloPoint point) const {
        const std::size_t n = source_.extent(0);
        if (n == 0) return;
        particles.forEachField([&](const FieldDescriptor& field, auto& view) {
            if (field.halo != point || !particles.allocated(field.group)) return;
            using V = std::remove_reference_t<decltype(view)>;
            Kokkos::parallel_for("sphiros::MirrorGhosts::copy", n, detail::CopyFromSource<V>{view, source_, first_});
        });
    }

    detail::PlaneSet<D> planes_;                     ///< the planes, on the device
    Kokkos::View<std::uint32_t*> image_sets_;        ///< every image set, as a bit mask of planes
    Kokkos::View<int*> offset_{"mirror_offset", 0};  ///< per source Particle, its first ghost (an exclusive scan)
    Kokkos::View<int*> source_{"mirror_source", 0};  ///< per mirror ghost, its source Particle
    Kokkos::View<std::uint32_t*> image_set_{"mirror_set", 0};  ///< per mirror ghost, the image set it reflects in
    std::size_t first_ = 0;                                    ///< the store slot of the first mirror ghost
};

}  // namespace sphiros
