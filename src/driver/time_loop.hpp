/// \file
/// The Driver's time loop (spec §6.1): cold start, then predict → evaluate → observe → update → drift
/// until end_time or max_steps.
///
///  - dt_n is the fixed `dt`, or `cfl` × the global minimum (MPI_Allreduce) of h/v_sig from the rate
///    evaluation at tⁿ, the latest one before the update; the clock carries that minimum, so a restart
///    chooses the same dt_n. The cold-start evaluation gives dt₀. A dt_n below dt_min (or NaN) stops
///    the run (DtBelowMinimum), and so does an infinite one (no Particle moves or has a sound speed).
///  - dt is clamped so the run lands exactly on end_time and on every time an observer asks for (the
///    output times, user 2026-12-24); t is then set to that time, not accumulated. The final state is
///    evaluated and observed at end_time, so a run of N steps makes N + 1 evaluations and observations.
///  - Observers run after each evaluation: x = xⁿ, ρ, u, v are fⁿ, and h, p, c and the rates were just
///    computed from them.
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

#include "common/profiling.hpp"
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
    std::function<void(const Particles<D>&, const Clock&)> observe;  ///< called at every tⁿ
    std::function<std::optional<Real>(const Clock&)> next_time;      ///< the next time to land on, or empty

    /// An observer that only observes, from any callable taking the store and the clock.
    template <class F>
        requires std::is_invocable_v<F&, const Particles<D>&, const Clock&>
    Observer(F f) : observe(std::move(f)) {}  // NOLINT: an observe-only observer from a callable
    /// An observer that also asks the time loop to land on the times `next` gives.
    Observer(std::function<void(const Particles<D>&, const Clock&)> f,
             std::function<std::optional<Real>(const Clock&)> next)
        : observe(std::move(f)), next_time(std::move(next)) {}
};

/// Thrown on every rank when dt_n falls below time_integration.dt_min or is not finite (user, 2026-12-25). It
/// is thrown after the observers at tⁿ, before the update, so the store still holds the state at
/// `clock`: the Driver writes a checkpoint of it to debug from, and stops.
struct DtBelowMinimum : std::runtime_error {
    /// The error for dt_n at clock c, below dt_min (or not finite).
    DtBelowMinimum(const Clock& c, Real dt_n, Real dt_min)
        : std::runtime_error("time loop: dt = " + std::to_string(dt_n) +
                             (std::isfinite(dt_n) ? " is below dt_min = " + std::to_string(dt_min) : std::string(" is not finite")) +
                             " at step " + std::to_string(c.step) + ", t = " + std::to_string(c.time)),
          clock(c),
          dt(dt_n) {}
    Clock clock;  ///< the clock at tⁿ, the state the store still holds
    Real dt;      ///< the offending dt_n
};

namespace detail {

/// The global minimum of a local h/v_sig bound.
inline Real globalMin(Real local, MPI_Comm comm) {
    static_assert(std::is_same_v<Real, double>, "the reduction sends MPI_DOUBLE");
    Real global = 0;
    MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MIN, comm);
    return global;
}

/// The fixed dt, or the smaller of cfl × the CFL bound and the viscous bound of the latest evaluation
/// (already global, in the clock; the viscous bound is +∞ without viscous Parts).
inline Real chooseDt(const input::TimeIntegration& time, const Clock& clock) {
    const Real dt = time.dt ? *time.dt : std::min(*time.cfl * clock.min_h_over_vsig, clock.viscous_dt);
    if (!(dt >= time.dt_min) || !std::isfinite(dt)) throw DtBelowMinimum(clock, dt, time.dt_min);
    return dt;
}

/// Records the global time-step bounds of an evaluation's stats in the clock. A solver whose stats
/// have no viscous bound leaves it +∞.
template <class Stats>
void recordBounds(Clock& clock, const Stats& stats, MPI_Comm comm) {
    clock.min_h_over_vsig = globalMin(stats.min_h_over_vsig, comm);
    if constexpr (requires { stats.viscous_dt; }) clock.viscous_dt = globalMin(stats.viscous_dt, comm);
}

}  // namespace detail

/// Runs the Simulation from t⁰ = 0, or from `resume` (a restart, spec §6.1): the clock a checkpoint
/// saved at the observe point of step n, with the store holding that checkpoint's fields. A resumed
/// run makes no extra rate evaluation and does not observe tⁿ again: it chooses dt_n from the saved
/// CFL bound and goes on with step n's update. Returns the final clock. `time` must hold exactly one
/// of dt and cfl (input checks it). Throws DtBelowMinimum (see there). The update reads no Derived
/// field (only the half steps, the rates, v and x), so a store restored without them is complete.
template <int D, class Solver>
Clock runTimeLoop(Particles<D>& particles, Solver& solver, const input::TimeIntegration& time,
                  const std::vector<Observer<D>>& observers, MPI_Comm comm, std::optional<Clock> resume = std::nullopt) {
    const ProfilingRegion region("sphiros::runTimeLoop");
    Leapfrog<D> leapfrog;
    Clock clock;
    if (resume) {
        clock = *resume;
    } else {
        detail::recordBounds(clock, leapfrog.start(particles, solver, clock), comm);
    }
    for (bool observe = !resume;; observe = true) {
        if (observe) {
            const ProfilingRegion observing("sphiros::runTimeLoop::observe");
            for (const auto& o : observers) o.observe(particles, clock);
        }
        if ((time.max_steps && clock.step >= *time.max_steps) || time.end_time - clock.time <= 1e-12 * time.end_time)
            break;
        Real target = time.end_time;
        for (const auto& o : observers)
            if (o.next_time)
                if (const std::optional<Real> t = o.next_time(clock); t && *t > clock.time) target = std::min(target, *t);
        const Real remaining = target - clock.time;
        Real dt              = detail::chooseDt(time, clock);
        const bool lands     = remaining <= dt * (1 + 1e-6);  // land on the target; never leave a sliver step
        if (lands) dt = remaining;
        if (!(clock.time + dt > clock.time))
            throw std::runtime_error("time loop: dt = " + std::to_string(dt) + " no longer advances t = " +
                                     std::to_string(clock.time));
        const ProfilingRegion step("sphiros::runTimeLoop::step");
        leapfrog.advance(particles, solver, clock, dt);
        clock.time = lands ? target : clock.time + dt;
        clock.step += 1;
        detail::recordBounds(clock, leapfrog.evaluate(particles, solver, clock), comm);
    }
    return clock;
}

}  // namespace sphiros
