// The Driver's time loop with hand-made rate evaluations: fixed dt and CFL
// (dt_n from the evaluation at tⁿ, reduced over ranks), the end_time clamp, max_steps, and observers
// that see every field at the same tⁿ.
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "driver/time_loop.hpp"
#include "particles/particles.hpp"

namespace {

using sphiros::Clock;
using sphiros::Particles;
using sphiros::ProjectionMode;
using sphiros::Real;
using sphiros::input::TimeIntegration;

struct Stats {
    Real min_h_over_vsig;
};

/// Constant rates a (ρ), b (eint), g (v); h is set to ρ at each evaluation, standing in for the derived
/// fields. The k-th evaluation reports min h/v_sig = 0.1 (k + 1).
struct ConstantRates {
    static constexpr Real a = 0.7, b = -1.3, g = 2.5;
    int evaluations = 0;
    Stats computeRates(Particles<1>& p) {
        Kokkos::deep_copy(p.drhodt, a);
        Kokkos::deep_copy(p.deintdt, b);
        Kokkos::deep_copy(p.dvdt, g);
        Kokkos::deep_copy(p.h, p.rho);
        return {0.1 * (++evaluations)};
    }
    void project(Particles<1>&, ProjectionMode) {}
};

constexpr Real kX0 = 0.2, kV0 = -0.4, kRho0 = 1.5, kU0 = 2.0;

Particles<1> oneParticle() {
    Particles<1> p(1, {});
    p.setCounts(1, 0);
    Kokkos::deep_copy(p.x, kX0);
    Kokkos::deep_copy(p.v, kV0);
    Kokkos::deep_copy(p.rho, kRho0);
    Kokkos::deep_copy(p.eint, kU0);
    return p;
}

TimeIntegration fixedDt(Real dt, Real end, std::optional<std::int64_t> max_steps = std::nullopt) {
    TimeIntegration t;
    t.dt        = dt;
    t.end_time  = end;
    t.max_steps = max_steps;
    return t;
}

/// The times at which observers ran.
std::vector<Real> observedTimes(const TimeIntegration& time, Clock* final_clock = nullptr) {
    Particles<1> p = oneParticle();
    ConstantRates solver;
    std::vector<Real> times;
    const std::vector<sphiros::Observer<1>> observers = {
        [&](const Particles<1>&, const Clock& c) { times.push_back(c.time); }};
    const Clock clock = sphiros::runTimeLoop<1>(p, solver, time, observers, MPI_COMM_WORLD);
    EXPECT_EQ(solver.evaluations, static_cast<int>(times.size())) << "one evaluation per observation";
    if (final_clock) *final_clock = clock;
    return times;
}

void expectTimes(const std::vector<Real>& got, const std::vector<Real>& expected) {
    ASSERT_EQ(got.size(), expected.size());
    for (std::size_t n = 0; n < got.size(); ++n) EXPECT_NEAR(got[n], expected[n], 1e-14) << n;
}

TEST(TimeLoop, AFixedDtRunsToEndTimeAndObservesEveryStep) {
    Clock clock;
    expectTimes(observedTimes(fixedDt(0.25, 1.0), &clock), {0.0, 0.25, 0.5, 0.75, 1.0});
    EXPECT_EQ(clock.step, 4);
    EXPECT_EQ(clock.time, 1.0);
}

TEST(TimeLoop, TheLastStepIsClampedToLandOnEndTime) {
    Clock clock;
    expectTimes(observedTimes(fixedDt(0.3, 1.0), &clock), {0.0, 0.3, 0.6, 0.9, 1.0});
    EXPECT_NEAR(clock.dt_previous, 0.1, 1e-14);
}

TEST(TimeLoop, MaxStepsStopsTheRunEarly) { expectTimes(observedTimes(fixedDt(0.1, 1.0, 3)), {0.0, 0.1, 0.2, 0.3}); }

// An observer asking for t = 0.25 k: each such time is landed on exactly, the step after it resumes the
// fixed dt from there.
TEST(TimeLoop, DtIsShortenedToLandOnTheTimesAnObserverAsksFor) {
    Particles<1> p = oneParticle();
    ConstantRates solver;
    std::vector<Real> times;
    const sphiros::Observer<1> output(
        [&](const Particles<1>&, const Clock& c) { times.push_back(c.time); },
        [](const Clock& c) -> std::optional<Real> { return 0.25 * (std::floor(c.time / 0.25 + 1e-9) + 1); });
    sphiros::runTimeLoop<1>(p, solver, fixedDt(0.1, 0.6), {output}, MPI_COMM_WORLD);
    expectTimes(times, {0.0, 0.1, 0.2, 0.25, 0.35, 0.45, 0.5, 0.6});
    EXPECT_EQ(times[3], 0.25);
    EXPECT_EQ(times[6], 0.5);
    EXPECT_EQ(times.back(), 0.6);
}

// cfl = 0.5 and the k-th evaluation (k = 1 at t⁰) reports 0.1 k, so dt_n = 0.05 (n + 1).
TEST(TimeLoop, WithCflEachDtFollowsTheLatestEstimate) {
    TimeIntegration t;
    t.cfl      = 0.5;
    t.end_time = 0.5;
    expectTimes(observedTimes(t), {0.0, 0.05, 0.15, 0.3, 0.5});
}

// Constant rates: at every tⁿ the observers see x = x₀ + v₀t + gt²/2, v = v₀ + gt, ρ = ρ₀ + at,
// eint = eint₀ + bt, the rates of that evaluation and h computed from that ρ.
TEST(TimeLoop, ObserversSeeEveryFieldAtTheSameTime) {
    Particles<1> p = oneParticle();
    ConstantRates solver;
    int seen                                          = 0;
    const std::vector<sphiros::Observer<1>> observers = {[&](const Particles<1>& q, const Clock& c) {
        const Real t    = c.time;
        const auto x    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, q.x);
        const auto v    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, q.v);
        const auto r    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, q.rho);
        const auto eint = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, q.eint);
        const auto h    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, q.h);
        const auto a    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, q.dvdt);
        EXPECT_NEAR(x(0, 0), kX0 + kV0 * t + 0.5 * ConstantRates::g * t * t, 1e-14) << t;
        EXPECT_NEAR(v(0, 0), kV0 + ConstantRates::g * t, 1e-14) << t;
        EXPECT_NEAR(r(0), kRho0 + ConstantRates::a * t, 1e-14) << t;
        EXPECT_NEAR(eint(0), kU0 + ConstantRates::b * t, 1e-14) << t;
        EXPECT_EQ(h(0), r(0)) << t;
        EXPECT_EQ(a(0, 0), ConstantRates::g);
        ++seen;
    }};
    TimeIntegration t;
    t.cfl      = 0.3;
    t.end_time = 0.4;
    sphiros::runTimeLoop<1>(p, solver, t, observers, MPI_COMM_WORLD);
    EXPECT_GT(seen, 3);
}

// ---- Restart ---------------------------------------------------------------------

/// Rates that depend on the state (ρ' = −ρ, eint' = ρ, v' = −x), and a CFL bound that does too, so a
/// resume that evaluated again or chose dt from anything but the saved bound would drift.
struct StateRates {
    int evaluations = 0;
    Stats computeRates(Particles<1>& p) {
        ++evaluations;
        const auto rho = p.rho, drhodt = p.drhodt, deintdt = p.deintdt;
        const auto x = p.x, dvdt = p.dvdt;
        Kokkos::parallel_for(
            "test::StateRates", p.n_owned(), KOKKOS_LAMBDA(const int i) {
                drhodt(i)  = -rho(i);
                deintdt(i) = rho(i);
                dvdt(i, 0) = -x(i, 0);
            });
        auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.rho);
        return {0.01 + 0.005 * h(0)};
    }
    void project(Particles<1>&, ProjectionMode) {}
};

TimeIntegration cfl(Real cfl, Real end, std::optional<std::int64_t> max_steps = std::nullopt) {
    TimeIntegration t;
    t.cfl       = cfl;
    t.end_time  = end;
    t.max_steps = max_steps;
    return t;
}

struct Observed {
    std::vector<Clock> clocks;
    std::vector<Real> rho;
};

sphiros::Observer<1> recorder(Observed& o) {
    return [&o](const Particles<1>& p, const Clock& c) {
        o.clocks.push_back(c);
        o.rho.push_back(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.rho)(0));
    };
}

TEST(TimeLoop, AResumedRunContinuesBitForBitWithNoExtraEvaluationOrObservation) {
    Observed whole, first, second;
    Particles<1> p = oneParticle();
    StateRates uninterrupted;
    sphiros::runTimeLoop<1>(p, uninterrupted, cfl(0.5, 0.3), {recorder(whole)}, MPI_COMM_WORLD);
    const auto x_whole = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.x)(0, 0);
    ASSERT_GT(whole.clocks.size(), 8u);

    Particles<1> q = oneParticle();
    StateRates before, after;
    const Clock stop = sphiros::runTimeLoop<1>(q, before, cfl(0.5, 0.3, 5), {recorder(first)}, MPI_COMM_WORLD);
    EXPECT_EQ(stop.step, 5);
    const Clock end = sphiros::runTimeLoop<1>(q, after, cfl(0.5, 0.3), {recorder(second)}, MPI_COMM_WORLD, stop);

    EXPECT_EQ(before.evaluations + after.evaluations, uninterrupted.evaluations);
    ASSERT_EQ(first.clocks.size() + second.clocks.size(), whole.clocks.size());
    for (std::size_t n = 0; n < whole.clocks.size(); ++n) {
        const bool early   = n < first.clocks.size();
        const Clock& got   = early ? first.clocks[n] : second.clocks[n - first.clocks.size()];
        const Real got_rho = early ? first.rho[n] : second.rho[n - first.clocks.size()];
        EXPECT_EQ(got.step, whole.clocks[n].step) << n;
        EXPECT_EQ(got.time, whole.clocks[n].time) << n;
        EXPECT_EQ(got.dt_previous, whole.clocks[n].dt_previous) << n;
        EXPECT_EQ(got.min_h_over_vsig, whole.clocks[n].min_h_over_vsig) << n;
        EXPECT_EQ(got_rho, whole.rho[n]) << n;
    }
    EXPECT_EQ(end.time, 0.3);
    EXPECT_EQ(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, q.x)(0, 0), x_whole);
}

TEST(TimeLoop, TheClockCarriesTheGlobalCflBoundOfTheLatestEvaluation) {
    Observed o;
    Particles<1> p = oneParticle();
    StateRates solver;
    sphiros::runTimeLoop<1>(p, solver, fixedDt(0.01, 0.03), {recorder(o)}, MPI_COMM_WORLD);
    ASSERT_EQ(o.clocks.size(), 4u);
    for (std::size_t n = 0; n < o.clocks.size(); ++n)
        EXPECT_EQ(o.clocks[n].min_h_over_vsig, 0.01 + 0.005 * o.rho[n]) << n;
}

TEST(TimeLoop, ADtBelowDtMinStopsTheRunAfterTheObserversWithTheStateAtThatTime) {
    // The bound falls with ρ: ρ' = −ρ. dt_min is met at the first evaluation where cfl·bound < dt_min.
    TimeIntegration t = cfl(0.5, 10.0);
    t.dt_min          = 0.5 * (0.01 + 0.005 * std::exp(-0.25) * kRho0);
    Observed o;
    Particles<1> p = oneParticle();
    StateRates solver;
    try {
        sphiros::runTimeLoop<1>(p, solver, t, {recorder(o)}, MPI_COMM_WORLD);
        FAIL() << "the run did not stop";
    } catch (const sphiros::DtBelowMinimum& e) {
        ASSERT_FALSE(o.clocks.empty());
        EXPECT_EQ(e.clock.step, o.clocks.back().step) << "the stop follows that step's observers";
        EXPECT_EQ(e.clock.time, o.clocks.back().time);
        EXPECT_LT(e.dt, t.dt_min);
        EXPECT_GE(o.clocks.back().time, 0.25 - 0.01);
        EXPECT_EQ(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.rho)(0), o.rho.back())
            << "the store is left at the stop time, ready to checkpoint";
    }
}

TEST(TimeLoop, AnInfiniteDtStopsTheRunToo) {
    struct InfiniteBound : ConstantRates {
        Stats computeRates(Particles<1>& p) {
            ConstantRates::computeRates(p);
            return {INFINITY};
        }
    } solver;
    Particles<1> p = oneParticle();
    EXPECT_THROW(sphiros::runTimeLoop<1>(p, solver, cfl(0.3, 1.0), {}, MPI_COMM_WORLD), sphiros::DtBelowMinimum);
}

TEST(TimeLoop, ANaNDtStopsTheRunToo) {
    struct NaNRates : ConstantRates {
        Stats computeRates(Particles<1>& p) {
            ConstantRates::computeRates(p);
            return {std::nan("")};
        }
    } solver;
    Particles<1> p = oneParticle();
    EXPECT_THROW(sphiros::runTimeLoop<1>(p, solver, cfl(0.3, 1.0), {}, MPI_COMM_WORLD), sphiros::DtBelowMinimum);
}

}  // namespace
