// The Driver's time loop (spec §6.1): cold start, then predict → evaluate → observe → update → drift
// until end_time or max_steps.
//
//  - dt_n is the fixed `dt`, or `cfl` × the global minimum (MPI_Allreduce) of h/v_sig from the rate
//    evaluation at tⁿ, the latest one before the update. The cold-start evaluation gives dt₀.
//  - dt is clamped so the run lands exactly on end_time and on every time an observer asks for (the
//    output times, user 2026-12-24); t is then set to that time, not accumulated. The final state is
//    evaluated and observed at end_time, so a run of N steps makes N + 1 evaluations and observations.
//  - Observers run after each evaluation: x = xⁿ, ρ, u, v are fⁿ, and h, p, c and the rates were just
//    computed from them.
#pragma once

#include <mpi.h>

#include <cmath>
#include <algorithm>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "common/real.hpp"
#include "input/simulation_input.hpp"
#include "particles/particles.hpp"
#include "time_integrators/leapfrog.hpp"

namespace sphiros {

/// Called at every tⁿ with the store and the clock (output, checkpoints, diagnostics). `next_time`, when
/// set, gives the next time after clock.time it must observe at exactly, and the loop shortens dt to
/// land there; empty, or a time not after clock.time, asks for nothing.
template <int D>
struct Observer {
    std::function<void(const Particles<D>&, const Clock&)> observe;
    std::function<std::optional<Real>(const Clock&)> next_time;

    template <class F>
        requires std::is_invocable_v<F&, const Particles<D>&, const Clock&>
    Observer(F f) : observe(std::move(f)) {}  // NOLINT: an observe-only observer from a callable
    Observer(std::function<void(const Particles<D>&, const Clock&)> f,
             std::function<std::optional<Real>(const Clock&)> next)
        : observe(std::move(f)), next_time(std::move(next)) {}
};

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
        for (const auto& o : observers) o.observe(particles, clock);
        if ((time.max_steps && clock.step >= *time.max_steps) || time.end_time - clock.time <= 1e-12 * time.end_time)
            break;
        Real target = time.end_time;
        for (const auto& o : observers)
            if (o.next_time)
                if (const std::optional<Real> t = o.next_time(clock); t && *t > clock.time) target = std::min(target, *t);
        const Real remaining = target - clock.time;
        Real dt              = detail::chooseDt(time, stats.min_h_over_vsig, comm);
        const bool lands     = remaining <= dt * (1 + 1e-6);  // land on the target; never leave a sliver step
        if (lands) dt = remaining;
        if (!(clock.time + dt > clock.time))
            throw std::runtime_error("time loop: dt = " + std::to_string(dt) + " no longer advances t = " +
                                     std::to_string(clock.time));
        leapfrog.advance(particles, solver, clock, dt);
        clock.time = lands ? target : clock.time + dt;
        clock.step += 1;
        stats = leapfrog.evaluate(particles, solver, clock);
    }
    return clock;
}

}  // namespace sphiros
