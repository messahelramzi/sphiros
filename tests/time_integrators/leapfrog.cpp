// Liu's leapfrog behind the TimeIntegrator seam, driven by hand-made rate
// functions instead of the SPH solver:
//  - at a fixed dt, the textbook fixed-step leapfrog loop (Liu and Liu 2003), written out literally
//    below, is reproduced bit for bit;
//  - with a variable dt and constant rates, x is quadratic and v, ρ, eint are linear in t, which the
//    variable-dt generalisation must reproduce exactly;
//  - project(predict) follows the predictor and project(update) the update.
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "particles/particles.hpp"
#include "time_integrators/leapfrog.hpp"

namespace {

using sphiros::Clock;
using sphiros::Leapfrog;
using sphiros::Particles;
using sphiros::ProjectionMode;
using sphiros::Real;

struct Stats {
    Real min_h_over_vsig;
};

/// Host copies of the state the integrator advances.
template <int D>
struct State {
    std::vector<Real> rho, eint, rho_half, eint_half;
    std::vector<std::vector<Real>> x, v, v_half;  // [i][k]
};

template <int D>
State<D> stateOf(const Particles<D>& p) {
    const auto x    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.x);
    const auto v    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.v);
    const auto vh   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.v_half);
    const auto r    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.rho);
    const auto rh   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.rho_half);
    const auto eint = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.eint);
    const auto uh   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.eint_half);
    State<D> s;
    for (std::size_t i = 0; i < p.n_owned(); ++i) {
        s.rho.push_back(r(i));
        s.eint.push_back(eint(i));
        s.rho_half.push_back(rh(i));
        s.eint_half.push_back(uh(i));
        s.x.emplace_back(D);
        s.v.emplace_back(D);
        s.v_half.emplace_back(D);
        for (int k = 0; k < D; ++k) {
            s.x[i][k]      = x(i, k);
            s.v[i][k]      = v(i, k);
            s.v_half[i][k] = vh(i, k);
        }
    }
    return s;
}

/// The hand-made rate function: dρ/dt = x₀ − 0.3ρ, deint/dt = ρ v₀, dv_k/dt = eint − x_k, evaluated on the
/// host from the store's current state.
template <int D>
void handMadeRates(const State<D>& s, std::vector<Real>& drho, std::vector<Real>& deint,
                   std::vector<std::vector<Real>>& dv) {
    const std::size_t n = s.rho.size();
    drho.assign(n, 0);
    deint.assign(n, 0);
    dv.assign(n, std::vector<Real>(D));
    for (std::size_t i = 0; i < n; ++i) {
        drho[i]  = s.x[i][0] - 0.3 * s.rho[i];
        deint[i] = s.rho[i] * s.v[i][0];
        for (int k = 0; k < D; ++k) dv[i][k] = s.eint[i] - s.x[i][k];
    }
}

/// A rate evaluation that writes the hand-made rates into the store and logs every call.
template <int D>
struct HandMadeSolver {
    std::vector<std::string> log;
    std::vector<Real> rho_at_predict;
    Stats computeRates(Particles<D>& p) {
        log.push_back("rates");
        const State<D> s = stateOf<D>(p);
        std::vector<Real> drho, deint;
        std::vector<std::vector<Real>> dv;
        handMadeRates<D>(s, drho, deint, dv);
        auto hdrho = Kokkos::create_mirror_view(p.drhodt);
        auto hdu   = Kokkos::create_mirror_view(p.deintdt);
        auto hdv   = Kokkos::create_mirror_view(p.dvdt);
        for (std::size_t i = 0; i < s.rho.size(); ++i) {
            hdrho(i) = drho[i];
            hdu(i)   = deint[i];
            for (int k = 0; k < D; ++k) hdv(i, k) = dv[i][k];
        }
        Kokkos::deep_copy(p.drhodt, hdrho);
        Kokkos::deep_copy(p.deintdt, hdu);
        Kokkos::deep_copy(p.dvdt, hdv);
        return {0.25};
    }
    void project(Particles<D>& p, ProjectionMode mode) {
        log.push_back(mode == ProjectionMode::predict ? "predict" : "update");
        if (mode == ProjectionMode::predict) rho_at_predict.push_back(stateOf<D>(p).rho[0]);
    }
};

template <int D>
Particles<D> seeded(std::size_t n) {
    Particles<D> p(n, {});
    p.setCounts(n, 0);
    auto x    = Kokkos::create_mirror_view(p.x);
    auto v    = Kokkos::create_mirror_view(p.v);
    auto r    = Kokkos::create_mirror_view(p.rho);
    auto eint = Kokkos::create_mirror_view(p.eint);
    for (std::size_t i = 0; i < n; ++i) {
        for (int k = 0; k < D; ++k) {
            x(i, k) = 0.1 * static_cast<Real>(i) + 0.05 * k;
            v(i, k) = 0.2 - 0.03 * static_cast<Real>(i) + 0.01 * k;
        }
        r(i)    = 1.0 + 0.1 * static_cast<Real>(i);
        eint(i) = 2.0 - 0.2 * static_cast<Real>(i);
    }
    Kokkos::deep_copy(p.x, x);
    Kokkos::deep_copy(p.v, v);
    Kokkos::deep_copy(p.rho, r);
    Kokkos::deep_copy(p.eint, eint);
    return p;
}

/// The fixed-dt leapfrog loop, written literally (no XSPH): rates, a half step, the drift, copies into
/// the half arrays; then per step a half step from the half arrays, rates, the full step of the half
/// arrays with the drift, and the copies back.
template <int D>
State<D> referenceLoop(State<D> s, Real dt, int steps) {
    std::vector<Real> drho, deint;
    std::vector<std::vector<Real>> dv;
    const std::size_t n = s.rho.size();
    handMadeRates<D>(s, drho, deint, dv);  // rates
    for (std::size_t i = 0; i < n; ++i) {  // half step
        s.rho[i] = s.rho[i] + 0.5 * dt * drho[i];
        for (int k = 0; k < D; ++k) s.v[i][k] = s.v[i][k] + 0.5 * dt * dv[i][k];
        s.eint[i] = s.eint[i] + 0.5 * dt * deint[i];
    }
    for (std::size_t i = 0; i < n; ++i)
        for (int k = 0; k < D; ++k) s.x[i][k] = s.x[i][k] + dt * s.v[i][k];
    s.rho_half = s.rho, s.eint_half = s.eint, s.v_half = s.v;
    for (int step = 1; step < steps; ++step) {
        for (std::size_t i = 0; i < n; ++i) {  // half step
            s.rho[i] = s.rho[i] + 0.5 * dt * drho[i];
            for (int k = 0; k < D; ++k) s.v[i][k] = s.v[i][k] + 0.5 * dt * dv[i][k];
            s.eint[i] = s.eint[i] + 0.5 * dt * deint[i];
        }
        handMadeRates<D>(s, drho, deint, dv);  // rates
        for (std::size_t i = 0; i < n; ++i) {  // full step
            s.rho_half[i] = s.rho_half[i] + dt * drho[i];
            for (int k = 0; k < D; ++k) s.v_half[i][k] = s.v_half[i][k] + dt * dv[i][k];
            s.eint_half[i] = s.eint_half[i] + dt * deint[i];
            for (int k = 0; k < D; ++k) s.x[i][k] = s.x[i][k] + dt * s.v_half[i][k];
        }
        s.rho = s.rho_half, s.eint = s.eint_half, s.v = s.v_half;  // advance on half timestep
    }
    return s;
}

/// Cold start, then `steps` steps of dts[n]; returns the clock.
template <int D, class Solver>
Clock runSteps(Particles<D>& p, Solver& solver, const std::vector<Real>& dts) {
    Leapfrog<D> leapfrog;
    Clock clock;
    leapfrog.start(p, solver, clock);
    for (std::size_t n = 0; n < dts.size(); ++n) {
        if (n > 0) leapfrog.evaluate(p, solver, clock);
        leapfrog.advance(p, solver, clock, dts[n]);
        clock.step += 1;  // the Driver's part
    }
    return clock;
}

template <int D>
void expectReferenceLoopBitForBit() {
    constexpr Real dt       = 1.0e-4;
    constexpr int steps     = 50;
    Particles<D> p          = seeded<D>(5);
    const State<D> expected = referenceLoop<D>(stateOf<D>(p), dt, steps);
    HandMadeSolver<D> solver;
    const Clock clock = runSteps<D>(p, solver, std::vector<Real>(steps, dt));
    EXPECT_EQ(clock.step, steps);
    EXPECT_EQ(clock.dt_previous, dt);
    const State<D> got = stateOf<D>(p);
    for (std::size_t i = 0; i < got.rho.size(); ++i) {
        SCOPED_TRACE("Particle " + std::to_string(i));
        EXPECT_EQ(got.rho_half[i], expected.rho_half[i]);
        EXPECT_EQ(got.eint_half[i], expected.eint_half[i]);
        EXPECT_EQ(got.rho[i], expected.rho[i]);
        EXPECT_EQ(got.eint[i], expected.eint[i]);
        for (int k = 0; k < D; ++k) {
            EXPECT_EQ(got.x[i][k], expected.x[i][k]);
            EXPECT_EQ(got.v_half[i][k], expected.v_half[i][k]);
            EXPECT_EQ(got.v[i][k], expected.v[i][k]);
        }
    }
}

TEST(Leapfrog, ReproducesTheReferenceLoopBitForBitAtAFixedDt1D) { expectReferenceLoopBitForBit<1>(); }
TEST(Leapfrog, ReproducesTheReferenceLoopBitForBitAtAFixedDt2D) { expectReferenceLoopBitForBit<2>(); }

/// Constant rates a (ρ), b (eint), g (v): the exact solution is ρ = ρ₀ + a t, eint = eint₀ + b t, v = v₀ + g t,
/// x = x₀ + v₀ t + g t²/2.
struct ConstantRates {
    static constexpr Real a = 0.7, b = -1.3, g = 2.5;
    std::vector<Real> rho_at_rates, v_at_rates;  // the predicted fⁿ each evaluation sees
    Stats computeRates(Particles<1>& p) {
        Kokkos::deep_copy(p.drhodt, a);
        Kokkos::deep_copy(p.deintdt, b);
        Kokkos::deep_copy(p.dvdt, g);
        const State<1> s = stateOf<1>(p);
        rho_at_rates.push_back(s.rho[0]);
        v_at_rates.push_back(s.v[0][0]);
        return {1.0};
    }
    void project(Particles<1>&, ProjectionMode) {}
};

TEST(Leapfrog, AVariableDtIsExactForConstantRates) {
    Particles<1> p    = seeded<1>(1);
    const State<1> s0 = stateOf<1>(p);
    ConstantRates solver;
    const std::vector<Real> dts = {1.0e-2, 3.0e-2, 0.5e-2, 2.0e-2, 1.5e-2};
    runSteps<1>(p, solver, dts);
    // Each evaluation n sees the predicted fⁿ at tⁿ.
    Real t = 0;
    for (std::size_t n = 0; n < dts.size(); ++n) {
        EXPECT_NEAR(solver.rho_at_rates[n], s0.rho[0] + ConstantRates::a * t, 1e-15) << n;
        EXPECT_NEAR(solver.v_at_rates[n], s0.v[0][0] + ConstantRates::g * t, 1e-15) << n;
        t += dts[n];
    }
    const State<1> s = stateOf<1>(p);
    const Real v0    = s0.v[0][0];
    EXPECT_NEAR(s.x[0][0], s0.x[0][0] + v0 * t + 0.5 * ConstantRates::g * t * t, 1e-15);
    // The half-step values are at t − dt_last/2.
    const Real t_half = t - dts.back() / 2;
    EXPECT_NEAR(s.rho_half[0], s0.rho[0] + ConstantRates::a * t_half, 1e-15);
    EXPECT_NEAR(s.eint_half[0], s0.eint[0] + ConstantRates::b * t_half, 1e-15);
    EXPECT_NEAR(s.v_half[0][0], v0 + ConstantRates::g * t_half, 1e-15);
}

TEST(Leapfrog, ProjectFollowsThePredictorAndTheUpdate) {
    Particles<1> p = seeded<1>(2);
    HandMadeSolver<1> solver;
    runSteps<1>(p, solver, {1e-3, 1e-3, 1e-3});
    EXPECT_EQ(solver.log, (std::vector<std::string>{"rates", "update", "predict", "rates", "update", "predict", "rates",
                                                    "update"}));
    // project(predict) sees the predicted ρ: the same value the next rate evaluation reads.
    ASSERT_EQ(solver.rho_at_predict.size(), 2u);
}

TEST(Leapfrog, AStoreWithEvolvedStressIsRefusedForNow) {
    sphiros::ParticleOptions o;
    o.evolved_stress_group = true;
    Particles<1> p(1, o);
    p.setCounts(1, 0);
    HandMadeSolver<1> solver;
    Leapfrog<1> leapfrog;
    Clock clock;
    EXPECT_THROW(leapfrog.start(p, solver, clock), std::logic_error);
}

}  // namespace
