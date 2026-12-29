/// \file
/// The density initialiser: optional, at start-up after the partition, default `none`.
///
///  1. For each Owned Particle, a Newton solve for h of η^D m_i / h^D = Σ_j m_* W(r_ij, h), starting from
///     h = η (m_i/ρ_i)^{1/D}; then ρ_i = m_i (η/h_i)^D. The ghosts and the BVH are rebuilt every
///     iteration, because the reach κh changes. The loop stops when the largest relative change of h
///     (over every rank) is below the tolerance; not converging in max_iterations is a start-up error.
///  2. An optional Shepard filter: ρ_i ← ρ_i / Σ_j V_j W(r_ij, h_i), V_j = m_j/ρ_j.
///  3. The initial pressure p = EOS(ρ⁰, eint⁰) is kept: eint_i = energyFromPressure(ρ_i, p_i, eint⁰_i), which
///     keeps eint⁰_i where p does not depend on the energy (a barotropic EOS).
/// The sums run over every neighbour (any Part, ghosts included), the self term included. m_* is the
/// discretisation's mass factor, as in Ω: m_i for number_density (the sum is then m_i times
/// the number density), m_j for mass and volume.
#pragma once

#include <Kokkos_Core.hpp>

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/profiling.hpp"
#include "common/real.hpp"
#include "common/tensors.hpp"
#include "common/type_table.hpp"
#include "eos/eos_types.hpp"
#include "ghosts/ghost_refresh.hpp"
#include "kernels/kernel_base.hpp"
#include "neighbour_search/bvh_search.hpp"
#include "particles/particles.hpp"
#include "spatial_solvers/spatial_solver.hpp"

namespace sphiros {

/// The initialiser's options (input `solver.initial_density` with method summation).
struct DensitySummation {
    bool shepard         = true;     ///< apply the Shepard filter after the Newton solve
    Real tolerance       = 1.0e-10;  ///< the relative tolerance of the Newton solve for h
    int max_iterations   = 50;       ///< the Newton solve's iteration limit
};

namespace detail {

/// Σ_j m_* W(r_ij, h_i) and Σ_j m_* ∂W/∂h(r_ij, h_i), gathered into i: m_* = m_i for number_density,
/// m_j otherwise.
template <int D, class K, Discretisation Disc>
struct SummationPass {
    K kernel;                          ///< the kernel
    Kokkos::View<const Real*> mass;    ///< masses
    Kokkos::View<const Real*> h;       ///< smoothing lengths
    Kokkos::View<Real*> w_sum;         ///< Σ_j m_* W, accumulated
    Kokkos::View<Real*> dwdh_sum;      ///< Σ_j m_* ∂W/∂h, accumulated
    /// Adds neighbour j's terms to i.
    KOKKOS_FUNCTION void operator()(const int i, const int j, const Vec<D>&, const Real r2) const {
        const Real r = Kokkos::sqrt(r2);
        Real m = mass(j);  // m_*
        if constexpr (Disc == Discretisation::number_density) m = mass(i);
        w_sum(i) += m * kernel.template W<D>(r, h(i));
        dwdh_sum(i) += m * kernel.template dWdh<D>(r, h(i));
    }
};

/// One Newton step on g(h) = η^D m/h^D − Σ m_j W(h), g'(h) = −D η^D m/h^{D+1} − Σ m_j ∂W/∂h, bounded to
/// [h/2, 2h]; writes |Δh|/h into `change`, +∞ if the step is not finite (so the loop cannot converge
/// on a NaN: Kokkos::max ignores NaN).
template <int D>
struct NewtonStep {
    Kokkos::View<const Real*> mass;      ///< masses
    Kokkos::View<const Real*> w_sum;     ///< Σ_j m_j W at the current h
    Kokkos::View<const Real*> dwdh_sum;  ///< Σ_j m_j ∂W/∂h at the current h
    Kokkos::View<Real*> h;               ///< smoothing lengths, updated
    Kokkos::View<Real*> change;          ///< |Δh|/h of this step
    Real eta_d;                          ///< η^D
    /// One step for Particle i.
    KOKKOS_FUNCTION void operator()(const int i) const {
        const Real hi   = h(i);
        const Real lhs  = eta_d * mass(i) / Kokkos::pow(hi, Real(D));
        const Real g    = lhs - w_sum(i);
        const Real dg   = -D * lhs / hi - dwdh_sum(i);
        const Real next = Kokkos::clamp(hi - g / dg, Real(0.5) * hi, Real(2) * hi);
        const Real step = Kokkos::abs(next - hi) / hi;
        change(i)       = Kokkos::isfinite(step) ? step : Kokkos::Experimental::infinity_v<Real>;
        h(i)            = next;
    }
};

/// Σ_j (m_j/ρ_j) W(r_ij, h_i), gathered into i.
template <int D, class K>
struct ShepardPass {
    K kernel;                         ///< the kernel
    Kokkos::View<const Real*> mass;   ///< masses
    Kokkos::View<const Real*> rho;    ///< densities
    Kokkos::View<const Real*> h;      ///< smoothing lengths
    Kokkos::View<Real*> sum;          ///< Σ_j (m_j/ρ_j) W, accumulated
    /// Adds neighbour j's term to i.
    KOKKOS_FUNCTION void operator()(const int i, const int j, const Vec<D>&, const Real r2) const {
        sum(i) += mass(j) / rho(j) * kernel.template W<D>(Kokkos::sqrt(r2), h(i));
    }
};

}  // namespace detail

namespace detail {
/// The maximum over the ranks of a single-rank run: the local maximum itself. A named function, not a
/// lambda default argument, because Sphinx's C++ parser cannot read a lambda in the API reference.
inline Real singleRankMax(Real local) { return local; }
}  // namespace detail

/// Runs the initialiser on the Owned Particles, with the mass factor of discretisation Disc; returns the
/// Newton iterations taken. `global_max` reduces a local maximum over ranks (identity on one rank):
/// every rank takes the same iterations.
template <int D, class Kernel, Discretisation Disc, template <int> class Search = BVHSearch>
int initialiseDensity(Particles<D>& particles, const SpatialSolverConfig<D>& config, const DensitySummation& options,
                      const std::function<Real(Real)>& global_max = detail::singleRankMax) {
    const ProfilingRegion region("sphiros::initialiseDensity");
    const int n = static_cast<int>(particles.n_owned());
    // Agreed over ranks before any collective, so a bad rank does not leave the others waiting.
    if (global_max(detail::countBadPartIds(particles.part_id, particles.n_owned(), config.part_eos.size())) > 0)
        throw std::out_of_range("initial_density: Particles have a part_id outside [0, " +
                                std::to_string(config.part_eos.size()) + ") on some rank");
    const Kokkos::View<const TypeRef*> part_eos = detail::toDevice(config.part_eos, "sphiros::initialiseDensity::part_eos");
    const EOSTable eos  = config.eos;
    const Kernel kernel = makeKernel<Kernel>(config.kernel_params);
    const Real eta      = config.eta;
    const Real eta_d    = std::pow(eta, D);

    // h⁰ = η (m/ρ⁰)^{1/D} and p⁰ = EOS(ρ⁰, eint⁰) (stages 1 and 2); p⁰ is kept.
    Kokkos::parallel_for("sphiros::initialiseDensity::start", n,
                         detail::SmoothingLengthAndEOS<D>{particles.mass, particles.rho, particles.eint,
                                                          particles.part_id, particles.h, particles.p, particles.c,
                                                          part_eos, eos, eta});
    Kokkos::View<Real*> p0(Kokkos::view_alloc(Kokkos::WithoutInitializing, "sphiros::initialiseDensity::p0"), n);
    Kokkos::deep_copy(p0, Kokkos::subview(particles.p, std::make_pair(0, n)));

    GhostRefresh<D> ghosts(config.mirror_planes, config.periodic, config.comm);
    Search<D> search;
    Kokkos::View<Real*> w_sum("sphiros::initialiseDensity::w_sum", n), dwdh_sum("sphiros::initialiseDensity::dwdh", n),
        change("sphiros::initialiseDensity::change", n);
    int iterations = 0;
    for (;;) {
        if (iterations == options.max_iterations)
            throw std::runtime_error("initial_density: summation did not converge in " +
                                     std::to_string(options.max_iterations) + " iterations");
        ghosts.haloPointOne(particles, Kernel::kappa);
        search.build(particles, Kernel::kappa);
        Kokkos::deep_copy(w_sum, 0);
        Kokkos::deep_copy(dwdh_sum, 0);
        search.forEachPair(detail::SummationPass<D, Kernel, Disc>{kernel, particles.mass, particles.h, w_sum, dwdh_sum});
        Kokkos::parallel_for("sphiros::initialiseDensity::newton", n,
                             detail::NewtonStep<D>{particles.mass, w_sum, dwdh_sum, particles.h, change, eta_d});
        ++iterations;
        Real local = 0;
        Kokkos::parallel_reduce(
            "sphiros::initialiseDensity::largest_change", n,
            KOKKOS_LAMBDA(const int i, Real& m) { m = Kokkos::max(m, change(i)); }, Kokkos::Max<Real>(local));
        if (global_max(local) < options.tolerance) break;
    }

    {
        auto mass = particles.mass, rho = particles.rho, h = particles.h;
        Kokkos::parallel_for(
            "sphiros::initialiseDensity::density", n,
            KOKKOS_LAMBDA(const int i) { rho(i) = mass(i) * Kokkos::pow(eta / h(i), Real(D)); });
    }
    if (options.shepard) {
        ghosts.haloPointOne(particles, Kernel::kappa);  // the ghosts carry the new ρ
        search.build(particles, Kernel::kappa);
        Kokkos::deep_copy(w_sum, 0);
        search.forEachPair(detail::ShepardPass<D, Kernel>{kernel, particles.mass, particles.rho, particles.h, w_sum});
        auto rho = particles.rho;
        Kokkos::parallel_for(
            "sphiros::initialiseDensity::shepard", n, KOKKOS_LAMBDA(const int i) { rho(i) = rho(i) / w_sum(i); });
    }
    {
        auto rho = particles.rho, eint = particles.eint;
        auto part = particles.part_id;
        Kokkos::parallel_for(
            "sphiros::initialiseDensity::energy", n,
            KOKKOS_LAMBDA(const int i) {
                eint(i) = energyFromPressure(eos, part_eos(part(i)), rho(i), p0(i), eint(i));
            });
    }
    particles.setCounts(particles.n_owned(), 0);  // the ghosts were for the sums only
    return iterations;
}

}  // namespace sphiros
