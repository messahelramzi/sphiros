// The Driver's time loop (spec §6.1): cold start, then predict → evaluate → observe → update → drift
// until end_time or max_steps.
//
//  - dt_n is the fixed `dt`, or `cfl` × the global minimum (MPI_Allreduce) of h/v_sig from the rate
//    evaluation at tⁿ, the latest one before the update. The cold-start evaluation gives dt₀.
//  - The last dt is clamped so the run lands exactly on end_time; the final state is evaluated and
//    observed there, so a run of N steps makes N + 1 rate evaluations and observations.
//  - Observers run after each evaluation: x = xⁿ, ρ, u, v are fⁿ, and h, p, c and the rates were just
//    computed from them.
#pragma once

#include <mpi.h>

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "common/real.hpp"
#include "input/simulation_input.hpp"
#include "particles/particles.hpp"
#include "time_integrators/leapfrog.hpp"

namespace sphiros {

/// Called at every tⁿ with the store and the clock (output, checkpoints, diagnostics).
template <int D>
using Observer = std::function<void(const Particles<D>&, const Clock&)>;

namespace detail {

/// The fixed dt, or cfl × the global minimum of the latest local estimate.
inline Real chooseDt(const input::TimeIntegration& time, Real local_min_h_over_vsig, MPI_Comm comm) {
    if (time.dt) return *time.dt;
    Real global = 0;
    MPI_Allreduce(&local_min_h_over_vsig, &global, 1, MPI_DOUBLE, MPI_MIN, comm);
    const Real dt = *time.cfl * global;
    if (!(dt > 0) || !std::isfinite(dt))
        throw std::runtime_error("time loop: the CFL estimate gives dt = " + std::to_string(dt));
    return dt;
}

}  // namespace detail

/// Runs the Simulation from t⁰ = 0 and returns the final clock. `time` must hold exactly one of dt and
/// cfl (input checks it).
template <int D, class Solver>
Clock runTimeLoop(Particles<D>& particles, Solver& solver, const input::TimeIntegration& time,
                  const std::vector<Observer<D>>& observers, MPI_Comm comm) {
    static_assert(std::is_same_v<Real, double>, "chooseDt reduces with MPI_DOUBLE");
    Leapfrog<D> leapfrog;
    Clock clock;
    auto stats = leapfrog.start(particles, solver, clock);
    for (;;) {
        for (const auto& observe : observers) observe(particles, clock);
        const Real remaining = time.end_time - clock.time;
        if ((time.max_steps && clock.step >= *time.max_steps) || remaining <= 1e-12 * time.end_time) break;
        Real dt = detail::chooseDt(time, stats.min_h_over_vsig, comm);
        if (dt * (1 + 1e-9) >= remaining) dt = remaining;  // land on end_time, no sliver step
        if (!(clock.time + dt > clock.time))
            throw std::runtime_error("time loop: dt = " + std::to_string(dt) + " no longer advances t = " +
                                     std::to_string(clock.time));
        leapfrog.advance(particles, solver, clock, dt);
        clock.time += dt;
        clock.step += 1;
        stats = leapfrog.evaluate(particles, solver, clock);
    }
    return clock;
}

}  // namespace sphiros
