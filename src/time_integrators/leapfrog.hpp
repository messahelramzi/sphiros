/// \file
/// Liu's leapfrog (Liu and Liu 2003), generalised to a variable dt. f stands for ρ, eint and v:
///
///   predict   fⁿ = f^{n−½} + (dt_{n−1}/2)·f'^{n−1},  then project(predict)
///   evaluate  f'ⁿ at (xⁿ, fⁿ)                        (the rate evaluation; observers run after it)
///   update    f^{n+½} = f^{n−½} + ((dt_{n−1} + dt_n)/2)·f'ⁿ, then project(update)
///   drift     x^{n+1} = xⁿ + dt_n·v^{n+½}
///
/// The cold start sets f^{−½} = f⁰ and dt_{−1} = 0, so the first update is the half step
/// f^{½} = f⁰ + (dt₀/2)·f'⁰. After the update the state fields hold f^{n+½}.
///
/// The integrator sees only `particles` and the rate-evaluation seam: computeRates and project. It
/// knows nothing about SPH or plasticity.
#pragma once

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

#include "common/choices.hpp"
#include "common/profiling.hpp"
#include "common/real.hpp"
#include "particles/particles.hpp"

namespace sphiros {

/// The run's clock: time tⁿ, the step count n, dt_{n−1} and the time-step bounds from the rate
/// evaluation at tⁿ (the global minima of h/v_sig and of C_ν h²/ν, from which dt_n is chosen). Owned and moved on by
/// the Driver (checkpoints save it, so a restart chooses the same dt_n with no extra evaluation); the integrator reads
/// and records only dt_previous. Defined here because time_integrators cannot depend on driver.
struct Clock {
    Real time            = 0;                                      ///< tⁿ
    std::int64_t step    = 0;                                      ///< n
    Real dt_previous     = 0;                                      ///< dt_{n−1} (0 before the first step)
    Real min_h_over_vsig = std::numeric_limits<Real>::infinity();  ///< the CFL bound min h/v_sig at tⁿ
    Real viscous_dt      = std::numeric_limits<Real>::infinity();  ///< the viscous bound min C_ν h²/ν at tⁿ
};

/// What Leapfrog needs from a Spatial solver.
template <class S, int D>
concept RateEvaluation = requires(S solver, Particles<D>& particles, ProjectionMode mode) {
    solver.computeRates(particles);
    solver.project(particles, mode);
};

namespace detail {

/// target = base + factor·rate for ρ, eint and v of the Owned Particles.
template <int D>
struct Kick {
    Kokkos::View<Real*> rho;               ///< ρ, written
    Kokkos::View<Real*> eint;              ///< eint, written
    Kokkos::View<Real* [D]> v;             ///< v, written
    Kokkos::View<const Real*> rho_base;    ///< the ρ stepped from
    Kokkos::View<const Real*> eint_base;   ///< the eint stepped from
    Kokkos::View<const Real*> drhodt;      ///< dρ/dt
    Kokkos::View<const Real*> deintdt;     ///< deint/dt
    Kokkos::View<const Real* [D]> v_base;  ///< the v stepped from
    Kokkos::View<const Real* [D]> dvdt;    ///< dv/dt
    Real factor;                           ///< the step: dt_{n−1}/2 (predict) or (dt_{n−1} + dt_n)/2 (update)
    /// Steps Particle i.
    KOKKOS_FUNCTION void operator()(const int i) const {
        rho(i)  = rho_base(i) + factor * drhodt(i);
        eint(i) = eint_base(i) + factor * deintdt(i);
        for (int k = 0; k < D; ++k) v(i, k) = v_base(i, k) + factor * dvdt(i, k);
    }
};

/// Copies the state (f^{n+½}, after project(update)) back into the half fields (after project(update)), then drifts x
/// by dt·v^{n+½}.
template <int D>
struct KeepProjectedAndDrift {
    Kokkos::View<const Real*> rho;    ///< ρ^{n+½}
    Kokkos::View<const Real*> eint;   ///< eint^{n+½}
    Kokkos::View<const Real* [D]> v;  ///< v^{n+½}
    Kokkos::View<Real*> rho_half;     ///< the half-step ρ, written
    Kokkos::View<Real*> eint_half;    ///< the half-step eint, written
    Kokkos::View<Real* [D]> v_half;   ///< the half-step v, written
    Kokkos::View<Real* [D]> x;        ///< positions, drifted
    Real dt;                          ///< dt_n
    /// Keeps and drifts Particle i.
    KOKKOS_FUNCTION void operator()(const int i) const {
        rho_half(i)  = rho(i);
        eint_half(i) = eint(i);
        for (int k = 0; k < D; ++k) {
            v_half(i, k) = v(i, k);
            x(i, k)      = x(i, k) + dt * v(i, k);
        }
    }
};

}  // namespace detail

/// Liu's leapfrog with a variable dt: start() makes the cold-start evaluation, then each step evaluate()
/// predicts fⁿ and computes the rates at tⁿ, and advance() makes the update and the drift.
template <int D>
class Leapfrog {
   public:
    /// Cold start at t⁰: f^{−½} = f⁰, dt_{−1} = 0, and one rate evaluation for f'⁰ and the first CFL
    /// estimate. Returns that evaluation's stats.
    template <RateEvaluation<D> Solver>
    auto start(Particles<D>& particles, Solver& solver, Clock& clock) {
        const ProfilingRegion region("sphiros::Leapfrog::start");
        if (particles.allocated(FieldGroup::EvolvedStress))
            throw std::logic_error("Leapfrog: evolved stress is not integrated yet (solids, after Sod)");
        const auto n = std::make_pair(std::size_t(0), particles.n_owned());
        Kokkos::deep_copy(Kokkos::subview(particles.rho_half, n), Kokkos::subview(particles.rho, n));
        Kokkos::deep_copy(Kokkos::subview(particles.eint_half, n), Kokkos::subview(particles.eint, n));
        Kokkos::deep_copy(Kokkos::subview(particles.v_half, n, Kokkos::ALL),
                          Kokkos::subview(particles.v, n, Kokkos::ALL));
        clock.dt_previous = 0;
        return solver.computeRates(particles);
    }

    /// Predict fⁿ from f^{n−½} and the previous rates, project(predict), and evaluate the rates at tⁿ.
    template <RateEvaluation<D> Solver>
    auto evaluate(Particles<D>& particles, Solver& solver, const Clock& clock) {
        const ProfilingRegion region("sphiros::Leapfrog::evaluate");
        Kokkos::parallel_for("sphiros::Leapfrog::predict", static_cast<int>(particles.n_owned()),
                             detail::Kick<D>{particles.rho, particles.eint, particles.v, particles.rho_half,
                                             particles.eint_half, particles.drhodt, particles.deintdt, particles.v_half,
                                             particles.dvdt, Real(0.5) * clock.dt_previous});
        solver.project(particles, ProjectionMode::predict);
        return solver.computeRates(particles);
    }

    /// Update to f^{n+½} with dt_n, project(update), drift x to x^{n+1}, and record dt_n as the clock's
    /// dt_previous. The Driver moves time and step on.
    template <RateEvaluation<D> Solver>
    void advance(Particles<D>& particles, Solver& solver, Clock& clock, Real dt) {
        const ProfilingRegion region("sphiros::Leapfrog::advance");
        const int n = static_cast<int>(particles.n_owned());
        Kokkos::parallel_for("sphiros::Leapfrog::update", n,
                             detail::Kick<D>{particles.rho, particles.eint, particles.v, particles.rho_half,
                                             particles.eint_half, particles.drhodt, particles.deintdt, particles.v_half,
                                             particles.dvdt, Real(0.5) * (clock.dt_previous + dt)});
        solver.project(particles, ProjectionMode::update);
        Kokkos::parallel_for(
            "sphiros::Leapfrog::drift", n,
            detail::KeepProjectedAndDrift<D>{particles.rho, particles.eint, particles.v, particles.rho_half,
                                             particles.eint_half, particles.v_half, particles.x, dt});
        clock.dt_previous = dt;
    }
};

}  // namespace sphiros
