// The density initialiser against a host oracle that solves the same
// equations another way: every Particle and every mirror image summed by brute force, and h found by
// bisection instead of Newton. The sum's mass factor follows the discretisation: m_i for
// number_density, m_j for mass and volume. Also: p is kept, the Shepard filter, and non-convergence is
// an error.
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <functional>
#include <stdexcept>
#include <limits>
#include <vector>

#include "eos/eos_types.hpp"
#include "kernels/gaussian.hpp"
#include "material_models/material_model_types.hpp"
#include "particles/particles.hpp"
#include "spatial_solvers/density_initialiser.hpp"

namespace {

using sphiros::DensitySummation;
using sphiros::Discretisation;
using sphiros::Gaussian;
using sphiros::IdealGas;
using sphiros::Inviscid;
using sphiros::MirrorPlane;
using sphiros::Particles;
using sphiros::Real;
using sphiros::SpatialSolverConfig;
using sphiros::Vec;

constexpr Real kGamma        = 1.4;
constexpr Discretisation kND = Discretisation::number_density;

struct Seed {
    std::vector<Real> x;
    Real m, rho, eint;
    int part;
};

template <int D>
SpatialSolverConfig<D> gas(std::vector<MirrorPlane<D>> planes) {
    SpatialSolverConfig<D> cfg;
    const auto inviscid     = cfg.material_models.add(Inviscid{});
    const auto eos          = cfg.eos.add(IdealGas({kGamma, 0.0}));
    cfg.part_eos            = {eos, eos};
    cfg.part_material_model = {inviscid, inviscid};
    cfg.eta                 = 1.2;
    cfg.mirror_planes       = std::move(planes);
    return cfg;
}

template <int D>
Particles<D> makeParticles(const std::vector<Seed>& seeds) {
    Particles<D> p(seeds.size(), {});
    p.setCounts(seeds.size(), 0);
    auto x    = Kokkos::create_mirror_view(p.x);
    auto m    = Kokkos::create_mirror_view(p.mass);
    auto r    = Kokkos::create_mirror_view(p.rho);
    auto eint = Kokkos::create_mirror_view(p.eint);
    auto q    = Kokkos::create_mirror_view(p.part_id);
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        for (int k = 0; k < D; ++k) x(i, k) = seeds[i].x[k];
        m(i)    = seeds[i].m;
        r(i)    = seeds[i].rho;
        eint(i) = seeds[i].eint;
        q(i)    = seeds[i].part;
    }
    Kokkos::deep_copy(p.x, x);
    Kokkos::deep_copy(p.mass, m);
    Kokkos::deep_copy(p.rho, r);
    Kokkos::deep_copy(p.eint, eint);
    Kokkos::deep_copy(p.part_id, q);
    return p;
}

/// The host oracle: the points each Particle sums over (every seed and its image in each plane, a
/// plane given as (point, normal)), h by bisection, ρ = m (η/h)^D, then the optional Shepard filter.
/// own_mass: the sum is Σ_j m_i W (number_density), else Σ_j m_j W.
template <int D>
std::vector<Real> oracle(const std::vector<Seed>& seeds, const std::vector<std::pair<Real, int>>& planes, bool shepard,
                         bool own_mass, std::vector<Real>* h_out = nullptr) {
    struct Point {
        std::vector<Real> x;
        Real m;
        std::size_t source;
    };
    std::vector<Point> points;
    for (std::size_t j = 0; j < seeds.size(); ++j) {
        points.push_back({seeds[j].x, seeds[j].m, j});
        for (const auto& [at, axis] : planes) {
            std::vector<Real> image = seeds[j].x;
            image[axis]             = 2 * at - image[axis];
            points.push_back({image, seeds[j].m, j});
        }
    }
    const Gaussian kernel;
    const Real eta = 1.2;
    auto distance  = [](const std::vector<Real>& a, const std::vector<Real>& b) {
        Real s = 0;
        for (int k = 0; k < D; ++k) s += (a[k] - b[k]) * (a[k] - b[k]);
        return std::sqrt(s);
    };
    std::vector<Real> h(seeds.size()), rho(seeds.size());
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        auto g = [&](Real hh) {
            Real sum = 0;
            for (const Point& q : points)
                sum += (own_mass ? seeds[i].m : q.m) * kernel.template W<D>(distance(seeds[i].x, q.x), hh);
            return std::pow(eta, D) * seeds[i].m / std::pow(hh, D) - sum;
        };
        const Real h0 = eta * std::pow(seeds[i].m / seeds[i].rho, Real(1) / D);
        Real lo = 0.5 * h0, hi = 2 * h0;
        EXPECT_GT(g(lo), 0);
        EXPECT_LT(g(hi), 0);
        for (int it = 0; it < 200; ++it) {
            const Real mid         = 0.5 * (lo + hi);
            (g(mid) > 0 ? lo : hi) = mid;
        }
        h[i]   = 0.5 * (lo + hi);
        rho[i] = seeds[i].m * std::pow(eta / h[i], D);
    }
    if (h_out) *h_out = h;
    if (!shepard) return rho;
    std::vector<Real> filtered(seeds.size());
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        Real sum = 0;
        for (const Point& q : points)
            sum += q.m / rho[q.source] * kernel.template W<D>(distance(seeds[i].x, q.x), h[i]);
        filtered[i] = rho[i] / sum;
    }
    return filtered;
}

/// A 1D tube on [0, 1] with slip mirrors at both ends: 20 Particles at ρ = 1 and 20 at ρ = 0.125, all
/// at spacing 0.025 (the case 01 layout, coarser).
std::vector<Seed> tube() {
    std::vector<Seed> s;
    for (int i = 0; i < 40; ++i) {
        const bool left = i < 20;
        const Real rho  = left ? 1.0 : 0.125;
        s.push_back({{0.0125 + 0.025 * i}, rho * 0.025, rho, left ? 2.5 : 2.0, left ? 0 : 1});
    }
    return s;
}

std::vector<MirrorPlane<1>> tubePlanes() { return {{Vec<1>{0.0}, Vec<1>{-1.0}}, {Vec<1>{1.0}, Vec<1>{1.0}}}; }

template <class V>
std::vector<Real> host(const V& view, std::size_t n) {
    const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, view);
    return std::vector<Real>(h.data(), h.data() + n);
}

void expectRelative(const std::vector<Real>& got, const std::vector<Real>& expected, Real tolerance) {
    ASSERT_EQ(got.size(), expected.size());
    for (std::size_t i = 0; i < got.size(); ++i)
        EXPECT_NEAR(got[i], expected[i], tolerance * std::abs(expected[i])) << "Particle " << i;
}

template <Discretisation Disc>
void expectTheOracleIn1D() {
    const std::vector<Seed> seeds = tube();
    Particles<1> p                = makeParticles<1>(seeds);
    DensitySummation options;
    options.shepard      = false;
    const int iterations = sphiros::initialiseDensity<1, Gaussian, Disc>(p, gas<1>(tubePlanes()), options);
    EXPECT_GE(iterations, 2);
    EXPECT_EQ(p.n_ghost(), 0u) << "the ghosts are for the sums only";
    std::vector<Real> h_expected;
    expectRelative(host(p.rho, 40), oracle<1>(seeds, {{0.0, 0}, {1.0, 0}}, false, Disc == kND, &h_expected), 1e-9);
    expectRelative(host(p.h, 40), h_expected, 1e-9);
    // Away from the interface and the walls the lattice is uniform: ρ stays close to its input value.
    EXPECT_NEAR(host(p.rho, 40)[5], 1.0, 2e-3);
}

TEST(DensityInitialiser, MatchesTheSummationDensityOfABruteForceOracleIn1D) { expectTheOracleIn1D<kND>(); }
TEST(DensityInitialiser, MatchesTheOracleWithTheMassDiscretisationIn1D) { expectTheOracleIn1D<Discretisation::mass>(); }

// The tube's mass jump makes the two mass factors differ at the interface.
TEST(DensityInitialiser, TheMassFactorFollowsTheDiscretisation) {
    Particles<1> a = makeParticles<1>(tube()), b = makeParticles<1>(tube());
    DensitySummation options;
    options.shepard = false;
    sphiros::initialiseDensity<1, Gaussian, kND>(a, gas<1>(tubePlanes()), options);
    sphiros::initialiseDensity<1, Gaussian, Discretisation::volume>(b, gas<1>(tubePlanes()), options);
    const std::vector<Real> ra = host(a.rho, 40), rb = host(b.rho, 40);
    EXPECT_GT(std::abs(ra[19] - rb[19]), 1e-2 * ra[19]) << "the last left Particle";
    EXPECT_NEAR(ra[5], rb[5], 1e-12) << "away from the jump both see one mass";
}

TEST(DensityInitialiser, TheShepardFilterFollowsTheSummation) {
    const std::vector<Seed> seeds = tube();
    Particles<1> p                = makeParticles<1>(seeds);
    sphiros::initialiseDensity<1, Gaussian, kND>(p, gas<1>(tubePlanes()), DensitySummation{});
    expectRelative(host(p.rho, 40), oracle<1>(seeds, {{0.0, 0}, {1.0, 0}}, true, true), 1e-9);
}

TEST(DensityInitialiser, ThePressureIsKeptAndTheEnergyRecomputed) {
    const std::vector<Seed> seeds = tube();
    Particles<1> p                = makeParticles<1>(seeds);
    sphiros::initialiseDensity<1, Gaussian, kND>(p, gas<1>(tubePlanes()), DensitySummation{});
    const std::vector<Real> rho = host(p.rho, 40), eint = host(p.eint, 40);
    bool changed = false;
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        const Real p0 = (kGamma - 1) * seeds[i].rho * seeds[i].eint;
        EXPECT_NEAR((kGamma - 1) * rho[i] * eint[i], p0, 1e-13 * p0) << i;
        changed |= std::abs(eint[i] - seeds[i].eint) > 1e-6;
    }
    EXPECT_TRUE(changed) << "the interface Particles' ρ, hence eint, must change";
}

TEST(DensityInitialiser, ABarotropicPartKeepsItsEnergyAndAnIdealGasPartItsPressure) {
    // Part 0 is Tait water, whose p does not depend on eint: its eint stays as given while ρ changes. Part 1
    // is still the ideal gas, whose p is kept.
    const std::vector<Seed> seeds = tube();
    Particles<1> p                = makeParticles<1>(seeds);
    auto cfg                      = gas<1>(tubePlanes());
    cfg.part_eos[0]               = cfg.eos.add(sphiros::Tait({1.0, 3.31e9, 7.15, 1.0e6, 0.0}));
    sphiros::initialiseDensity<1, Gaussian, kND>(p, cfg, DensitySummation{});
    const std::vector<Real> rho = host(p.rho, 40), eint = host(p.eint, 40);
    bool rho_changed = false;
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        if (seeds[i].part == 0) {
            EXPECT_EQ(eint[i], seeds[i].eint) << i;
            rho_changed |= std::abs(rho[i] - seeds[i].rho) > 1e-6 * seeds[i].rho;
        } else {
            const Real p0 = (kGamma - 1) * seeds[i].rho * seeds[i].eint;
            EXPECT_NEAR((kGamma - 1) * rho[i] * eint[i], p0, 1e-13 * p0) << i;
        }
    }
    EXPECT_TRUE(rho_changed) << "the Tait Part's ρ must change, or the test shows nothing";
}

// A free 2D block (no planes) with a mass jump: the boundary and the jump both change ρ.
template <Discretisation Disc>
void expectTheOracleIn2D() {
    std::vector<Seed> seeds;
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 6; ++j) {
            const Real rho = i < 4 ? 1.0 : 0.5;
            seeds.push_back({{0.1 * i, 0.1 * j}, rho * 0.01, rho, 2.0, i < 4 ? 0 : 1});
        }
    Particles<2> p = makeParticles<2>(seeds);
    DensitySummation options;
    options.shepard = false;
    sphiros::initialiseDensity<2, Gaussian, Disc>(p, gas<2>({}), options);
    expectRelative(host(p.rho, seeds.size()), oracle<2>(seeds, {}, false, Disc == kND), 1e-9);
}

TEST(DensityInitialiser, MatchesTheBruteForceOracleIn2D) { expectTheOracleIn2D<kND>(); }
TEST(DensityInitialiser, MatchesTheOracleWithTheVolumeDiscretisationIn2D) {
    expectTheOracleIn2D<Discretisation::volume>();
}

TEST(DensityInitialiser, NotConvergingIsAStartUpError) {
    Particles<1> p = makeParticles<1>(tube());
    DensitySummation options;
    options.max_iterations = 1;
    EXPECT_THROW((sphiros::initialiseDensity<1, Gaussian, kND>(p, gas<1>(tubePlanes()), options)), std::runtime_error);
}

TEST(DensityInitialiser, TheConvergenceTestUsesTheGlobalMaximum) {
    // A reduction that reports a large change from "another rank" forces every iteration to run.
    Particles<1> p = makeParticles<1>(tube());
    DensitySummation options;
    options.max_iterations = 7;
    // The first reduction is the part_id check; it is passed through.
    int calls = 0;
    EXPECT_THROW((sphiros::initialiseDensity<1, Gaussian, kND>(
                     p, gas<1>(tubePlanes()), options, [&calls](Real local) { return calls++ == 0 ? local : 1.0; })),
                 std::runtime_error);
}

}  // namespace

TEST(DensityInitialiser, ANonFiniteSmoothingLengthNeverCountsAsConverged) {
    // A NaN density makes that Particle's h NaN; a max reduction would skip it and report convergence.
    std::vector<Seed> seeds = tube();
    seeds[7].rho            = std::numeric_limits<Real>::quiet_NaN();
    Particles<1> p          = makeParticles<1>(seeds);
    EXPECT_THROW((sphiros::initialiseDensity<1, Gaussian, kND>(p, gas<1>(tubePlanes()), DensitySummation{})),
                 std::runtime_error);
}

TEST(DensityInitialiser, ABadPartIdOnAnyRankStopsEveryRank) {
    // This rank's Particles are fine; the reduction reports a bad Particle on another rank.
    Particles<1> p = makeParticles<1>(tube());
    EXPECT_THROW((sphiros::initialiseDensity<1, Gaussian, kND>(p, gas<1>(tubePlanes()), DensitySummation{},
                                                               [](Real local) { return Kokkos::max(local, Real(1)); })),
                 std::out_of_range);
}
