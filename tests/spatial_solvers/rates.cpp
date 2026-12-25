// The rate-evaluation seam (spec §6.3, §7, build ticket 08): SpatialSolver::computeRates for Inviscid
// Parts and the number_density discretisation, through the BVH and the brute-force neighbour backend.
//  - Two Particles against values from an independent transcription of the Fortran formulas.
//  - A uniform lattice in a box of slip mirror planes stays at rest.
//  - Pair terms are antisymmetric: total momentum (and, where the Fortran form allows, energy) rates
//    sum to zero on a cloud with no ghosts.
//  - The BVH and brute-force backends agree.
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "eos/eos_types.hpp"
#include "kernels/kernel_types.hpp"
#include "material_models/material_model_types.hpp"
#include "neighbour_search/brute_force_search.hpp"
#include "neighbour_search/bvh_search.hpp"
#include "particles/particles.hpp"
#include "spatial_solvers/spatial_solver.hpp"

namespace {

using sphiros::BruteForceSearch;
using sphiros::BVHSearch;
using sphiros::CubicSpline;
using sphiros::Discretisation;
using sphiros::Gaussian;
using sphiros::IdealGas;
using sphiros::Inviscid;
using sphiros::MirrorPlane;
using sphiros::MirrorType;
using sphiros::Particles;
using sphiros::ProjectionMode;
using sphiros::RateStats;
using sphiros::Real;
using sphiros::SpatialSolver;
using sphiros::SpatialSolverConfig;
using sphiros::StiffenedGas;
using sphiros::Vec;
using sphiros::Viscosity;

constexpr Discretisation kND = Discretisation::number_density;

/// Part 0: IdealGas γ = 1.4. Part 1: StiffenedGas γ = 2, p∞ = 0.2. Both Inviscid.
template <int D>
SpatialSolverConfig<D> twoGases() {
    SpatialSolverConfig<D> cfg;
    const auto inviscid = cfg.material_models.add(Inviscid{});
    cfg.part_eos        = {cfg.eos.add(IdealGas({1.4, 0.0})), cfg.eos.add(StiffenedGas({2.0, 0.2, 0.0}))};
    cfg.part_material_model = {inviscid, inviscid};
    return cfg;
}

template <int D>
struct Seed {
    Vec<D> x, v;
    Real m, rho, u;
    int part = 0;
};

template <int D>
Particles<D> makeParticles(const std::vector<Seed<D>>& seeds) {
    const std::size_t n = seeds.size();
    Particles<D> p(n, {});
    p.setCounts(n, 0);
    auto x   = Kokkos::create_mirror_view(p.x);
    auto v   = Kokkos::create_mirror_view(p.v);
    auto m   = Kokkos::create_mirror_view(p.mass);
    auto rho = Kokkos::create_mirror_view(p.rho);
    auto u   = Kokkos::create_mirror_view(p.u);
    auto pid = Kokkos::create_mirror_view(p.part_id);
    for (std::size_t i = 0; i < n; ++i) {
        for (int k = 0; k < D; ++k) {
            x(i, k) = seeds[i].x[k];
            v(i, k) = seeds[i].v[k];
        }
        m(i)   = seeds[i].m;
        rho(i) = seeds[i].rho;
        u(i)   = seeds[i].u;
        pid(i) = seeds[i].part;
    }
    Kokkos::deep_copy(p.x, x);
    Kokkos::deep_copy(p.v, v);
    Kokkos::deep_copy(p.mass, m);
    Kokkos::deep_copy(p.rho, rho);
    Kokkos::deep_copy(p.u, u);
    Kokkos::deep_copy(p.part_id, pid);
    return p;
}

/// The Owned Particles' rates on the host.
template <int D>
struct Rates {
    std::vector<Real> drhodt, dudt, h, omega;
    std::vector<Vec<D>> dvdt;
};

template <int D>
Rates<D> ratesOf(const Particles<D>& p) {
    const auto drho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.drhodt);
    const auto du   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.dudt);
    const auto dv   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.dvdt);
    const auto h    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.h);
    const auto om   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.omega);
    Rates<D> r;
    for (std::size_t i = 0; i < p.n_owned(); ++i) {
        r.drhodt.push_back(drho(i));
        r.dudt.push_back(du(i));
        r.h.push_back(h(i));
        r.omega.push_back(om(i));
        Vec<D> a;
        for (int k = 0; k < D; ++k) a[k] = dv(i, k);
        r.dvdt.push_back(a);
    }
    return r;
}

// ---- Two Particles: values from tests/spatial_solvers/two_particles.py --------------------------------
// Cubic spline, η = 1.2, IdealGas γ = 1.4, default dissipation; m = 1, 0.8; ρ = 1, 1.25; u = 2.5, 2.4
// (p = 1, 1.2); an approaching pair. The 2D pair's v_ij is oblique to x_ij, which tells the default
// radial momentum dissipation (along x_ij) from the Fortran's full v_ij.
template <int D>
struct Expected {
    Real h, omega, drhodt;
    Vec<D> dvdt;
    Real dudt;
};

template <int D, template <int> class Search>
void expectTwoParticles(const SpatialSolverConfig<D>& cfg, const std::vector<Seed<D>>& seeds,
                        const std::array<Expected<D>, 2>& expected, Real min_h_over_vsig) {
    Particles<D> p = makeParticles<D>(seeds);
    SpatialSolver<D, CubicSpline, kND, Search> solver(cfg);
    const RateStats stats = solver.computeRates(p);
    const Rates<D> r      = ratesOf<D>(p);
    constexpr Real tol    = 1e-13;
    for (int i = 0; i < 2; ++i) {
        SCOPED_TRACE("Particle " + std::to_string(i));
        EXPECT_NEAR(r.h[i], expected[i].h, tol);
        EXPECT_NEAR(r.omega[i], expected[i].omega, tol);
        EXPECT_NEAR(r.drhodt[i], expected[i].drhodt, tol);
        for (int k = 0; k < D; ++k) EXPECT_NEAR(r.dvdt[i][k], expected[i].dvdt[k], tol);
        EXPECT_NEAR(r.dudt[i], expected[i].dudt, tol);
    }
    EXPECT_NEAR(stats.min_h_over_vsig, min_h_over_vsig, tol);
}

const std::vector<Seed<1>> kPair1D = {{{0.0}, {1.0}, 1.0, 1.0, 2.5}, {{1.0}, {-1.0}, 0.8, 1.25, 2.4}};
const std::array<Expected<1>, 2> kPair1DRates = {{
    {1.2, 0.6604938271604939, 1.3187905510020077, {-5.855989516906771}, 6.106395784797504},
    {0.768, 0.661491613819766, 0.9930624016106893, {7.3199868961334635}, 7.006979061270049}}};

template <template <int> class Search>
void expectTwoParticles1D() {
    expectTwoParticles<1, Search>(twoGases<1>(), kPair1D, kPair1DRates, 0.09454940353504626);
}

TEST(Rates, TwoParticlesMatchTheReferenceWithTheBVH) { expectTwoParticles1D<BVHSearch>(); }
TEST(Rates, TwoParticlesMatchTheReferenceWithBruteForce) { expectTwoParticles1D<BruteForceSearch>(); }

// Particle 1 in Part 1 (also IdealGas γ = 1.4): without conductivity across Parts only du/dt changes.
TEST(Rates, TwoParticlesWithoutConductivityAcrossParts) {
    SpatialSolverConfig<1> cfg = twoGases<1>();
    cfg.part_eos[1]            = cfg.part_eos[0];
    cfg.dissipation.conductivity_across_parts = false;
    std::vector<Seed<1>> seeds = kPair1D;
    seeds[1].part              = 1;
    std::array<Expected<1>, 2> expected = kPair1DRates;
    expected[0].dudt                    = 6.206304240967757;
    expected[1].dudt                    = 6.882093491057232;
    expectTwoParticles<1, BVHSearch>(cfg, seeds, expected, 0.09454940353504626);
}

// A receding pair: no dissipation at all, only continuity, pressure and PdV.
TEST(Rates, TwoParticlesRecedingHaveNoDissipation) {
    expectTwoParticles<1, BVHSearch>(
        twoGases<1>(), {{{0.0}, {-1.0}, 1.0, 1.0, 2.5}, {{1.0}, {1.0}, 0.8, 1.25, 2.4}},
        {{{1.2, 0.6604938271604939, -1.3142523364485978, {-0.9639376123876118}, -1.3142523364485976},
          {0.768, 0.661491613819766, -0.9987351698024517, {1.2049220154845146}, -0.7670286104082827}}},
        0.18628398529358864);
}

const std::vector<Seed<2>> kPair2D = {{{0.0, 0.0}, {0.5, 0.2}, 1.0, 1.0, 2.5}, {{0.6, 0.3}, {-0.4, 0.7}, 0.8, 1.25, 2.4}};

TEST(Rates, TwoParticlesIn2DWithAnObliqueVelocity) {
    expectTwoParticles<2, BVHSearch>(
        twoGases<2>(), kPair2D,
        {{{1.2, 0.5610452922706813, 0.27413384663599194, {-1.2566271152138118, -0.6283135576069059}, 0.38100613989307874},
          {0.96, 0.6289856923222923, 0.3684803958214022, {1.5707838940172645, 0.7853919470086322}, 0.5447518562448737}}},
        0.27878791554570853);
}

TEST(Rates, TwoParticlesIn2DWithTheFortranViscosity) {
    SpatialSolverConfig<2> cfg      = twoGases<2>();
    cfg.dissipation.viscosity       = Viscosity::fortran;
    expectTwoParticles<2, BVHSearch>(
        cfg, kPair2D,
        {{{1.2, 0.5610452922706813, 0.27413384663599194, {-1.6144387194930925, 0.08730965095165588}, 0.38100613989307874},
          {0.96, 0.6289856923222923, 0.3684803958214022, {2.018048399366365, -0.10913706368956977}, 0.5447518562448737}}},
        0.27878791554570853);
}

// ---- A uniform lattice in a box of slip mirror planes ----------------------------------------------

template <class K, int Dim>
struct Case {
    using Kernel           = K;
    static constexpr int d = Dim;
};
using Cases = testing::Types<Case<Gaussian, 1>, Case<Gaussian, 2>, Case<Gaussian, 3>, Case<CubicSpline, 1>,
                             Case<CubicSpline, 2>, Case<CubicSpline, 3>>;
struct CaseName {
    template <class C>
    static std::string GetName(int) {
        return std::string(std::is_same_v<typename C::Kernel, Gaussian> ? "Gaussian" : "CubicSpline") + "_D" +
               std::to_string(C::d);
    }
};

template <class C>
class UniformLattice : public testing::Test {};
TYPED_TEST_SUITE(UniformLattice, Cases, CaseName);

/// n^D cells of the unit box, Particles at the cell centres.
template <int D>
std::vector<Seed<D>> lattice(int n, Real rho, Real u) {
    const Real dx = 1.0 / n;
    std::vector<Seed<D>> seeds;
    int total = 1;
    for (int k = 0; k < D; ++k) total *= n;
    for (int c = 0; c < total; ++c) {
        Seed<D> s{};
        int rest = c;
        for (int k = 0; k < D; ++k, rest /= n) s.x[k] = (rest % n + 0.5) * dx;
        s.m   = rho * std::pow(dx, D);
        s.rho = rho;
        s.u   = u;
        seeds.push_back(s);
    }
    return seeds;
}

template <int D>
std::vector<MirrorPlane<D>> unitBox(MirrorType type) {
    std::vector<MirrorPlane<D>> planes;
    for (int k = 0; k < D; ++k) {
        MirrorPlane<D> lo{}, hi{};
        lo.normal[k] = -1;
        hi.point[k]  = 1;
        hi.normal[k] = 1;
        lo.type = hi.type = type;
        planes.push_back(lo);
        planes.push_back(hi);
    }
    return planes;
}

TYPED_TEST(UniformLattice, StaysAtRestInABoxOfSlipMirrorPlanes) {
    constexpr int D   = TypeParam::d;
    const int n       = D == 1 ? 32 : D == 2 ? 16 : 10;
    const Real rho    = 1.0, u = 2.5;  // p = 1, c = √1.4
    SpatialSolverConfig<D> cfg = twoGases<D>();
    cfg.mirror_planes          = unitBox<D>(MirrorType::slip);
    Particles<D> p             = makeParticles<D>(lattice<D>(n, rho, u));
    SpatialSolver<D, typename TypeParam::Kernel, kND> solver(cfg);
    const RateStats stats = solver.computeRates(p);
    const Rates<D> r      = ratesOf<D>(p);

    const Real dx    = 1.0 / n;
    const Real h     = 1.2 * dx;
    const Real scale = 1.0 / (rho * h);  // p/(ρh), the size of one pressure-gradient term
    for (std::size_t i = 0; i < p.n_owned(); ++i) {
        EXPECT_NEAR(r.h[i], h, 1e-15) << i;
        for (int k = 0; k < D; ++k) EXPECT_NEAR(r.dvdt[i][k], 0.0, 1e-11 * scale) << "i = " << i << ", k = " << k;
        EXPECT_EQ(r.drhodt[i], 0.0) << i;
        EXPECT_EQ(r.dudt[i], 0.0) << i;
    }
    // At rest every pair has v_sig = 2c.
    EXPECT_NEAR(stats.min_h_over_vsig, h / (2 * std::sqrt(1.4)), 1e-15);
}

// ---- Antisymmetric pair terms on a cloud with no ghosts --------------------------------------------

/// A jittered lattice of two Parts with random ρ, u and v: real compressions, a 1.5× spread in h.
template <int D>
std::vector<Seed<D>> cloud(int n, unsigned seed) {
    std::vector<Seed<D>> seeds = lattice<D>(n, 1.0, 2.0);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<Real> jitter(-0.2, 0.2), rho(0.8, 1.2), u(1.0, 3.0), v(-0.5, 0.5);
    const Real dx = 1.0 / n;
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        for (int k = 0; k < D; ++k) {
            seeds[i].x[k] += jitter(gen) * dx;
            seeds[i].v[k] = v(gen);
        }
        seeds[i].rho  = rho(gen);
        seeds[i].u    = u(gen);
        seeds[i].part = seeds[i].x[0] < 0.5 ? 0 : 1;
    }
    return seeds;
}

template <int D>
int cloudSize() {
    return D == 1 ? 60 : D == 2 ? 16 : 8;
}

template <class T>
class Conservation : public testing::Test {};
using Dims = testing::Types<std::integral_constant<int, 1>, std::integral_constant<int, 2>, std::integral_constant<int, 3>>;
struct DimName {
    template <class T>
    static std::string GetName(int) {
        return "D" + std::to_string(T::value);
    }
};
TYPED_TEST_SUITE(Conservation, Dims, DimName);

/// Σ m_i dv_i and Σ m_i (du_i + v_i·dv_i), each against the sum of the magnitudes of its terms.
/// Returns the energy rate relative to that sum.
template <int D>
Real expectConserved(const SpatialSolverConfig<D>& cfg, bool energy) {
    const std::vector<Seed<D>> seeds = cloud<D>(cloudSize<D>(), 2024u + D);
    Particles<D> p                   = makeParticles<D>(seeds);
    SpatialSolver<D, Gaussian, kND> solver(cfg);
    solver.computeRates(p);
    const Rates<D> r = ratesOf<D>(p);
    Vec<D> mom{}, mom_abs{};
    Real e = 0, e_abs = 0;
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        Real kin = 0;
        for (int k = 0; k < D; ++k) {
            mom[k] += seeds[i].m * r.dvdt[i][k];
            mom_abs[k] += std::abs(seeds[i].m * r.dvdt[i][k]);
            kin += seeds[i].v[k] * r.dvdt[i][k];
        }
        e += seeds[i].m * (r.dudt[i] + kin);
        e_abs += std::abs(seeds[i].m * r.dudt[i]) + std::abs(seeds[i].m * kin);
    }
    for (int k = 0; k < D; ++k) {
        EXPECT_GT(mom_abs[k], 0);
        EXPECT_LT(std::abs(mom[k]), 1e-13 * mom_abs[k]) << "momentum, axis " << k;
    }
    if (energy) {
        EXPECT_LT(std::abs(e), 1e-13 * e_abs) << "energy";
    }
    return e / e_abs;
}

TYPED_TEST(Conservation, MomentumAndEnergyWithFullDissipationAndAcrossParts) {
    constexpr int D            = TypeParam::value;
    SpatialSolverConfig<D> cfg = twoGases<D>();
    expectConserved<D>(cfg, true);
    cfg.dissipation.conductivity_across_parts = false;
    expectConserved<D>(cfg, true);
}

// The Fortran momentum dissipation uses the full v_ij while the energy term returns only ½ v_r²
// (spec §7.4), so in 2D and 3D shear loses kinetic energy without heating: energy is exact in 1D only,
// where v_ij = v_r r̂, or with α_v = 0.
TYPED_TEST(Conservation, TheFortranViscosityConservesEnergyIn1DOnly) {
    constexpr int D            = TypeParam::value;
    SpatialSolverConfig<D> cfg = twoGases<D>();
    cfg.dissipation.viscosity  = Viscosity::fortran;
    const Real energy_rate = expectConserved<D>(cfg, D == 1);
    if constexpr (D > 1) {
        EXPECT_LT(energy_rate, -1e-6) << "the Fortran viscosity loses energy in 2D and 3D";
    }
    cfg.dissipation.alpha_v = 0;
    expectConserved<D>(cfg, true);
}

// ---- Backends agree --------------------------------------------------------------------------------

template <int D>
void expectBackendsAgree() {
    SpatialSolverConfig<D> cfg = twoGases<D>();
    cfg.mirror_planes          = unitBox<D>(MirrorType::stick);
    cfg.mirror_planes[0].type  = MirrorType::slip;
    const auto seeds           = cloud<D>(cloudSize<D>(), 77u);
    Particles<D> a = makeParticles<D>(seeds), b = makeParticles<D>(seeds);
    SpatialSolver<D, Gaussian, kND, BVHSearch> bvh(cfg);
    SpatialSolver<D, Gaussian, kND, BruteForceSearch> brute(cfg);
    const RateStats sa = bvh.computeRates(a), sb = brute.computeRates(b);
    EXPECT_GT(a.n_ghost(), 0u);
    EXPECT_EQ(a.n_ghost(), b.n_ghost());
    EXPECT_NEAR(sa.min_h_over_vsig, sb.min_h_over_vsig, 1e-15);
    const Rates<D> ra = ratesOf<D>(a), rb = ratesOf<D>(b);
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        EXPECT_NEAR(ra.omega[i], rb.omega[i], 1e-12 * std::abs(rb.omega[i])) << i;
        EXPECT_NEAR(ra.drhodt[i], rb.drhodt[i], 1e-11 * (1 + std::abs(rb.drhodt[i]))) << i;
        EXPECT_NEAR(ra.dudt[i], rb.dudt[i], 1e-11 * (1 + std::abs(rb.dudt[i]))) << i;
        for (int k = 0; k < D; ++k) EXPECT_NEAR(ra.dvdt[i][k], rb.dvdt[i][k], 1e-11 * (1 + std::abs(rb.dvdt[i][k]))) << i;
    }
}

TYPED_TEST(Conservation, BVHAndBruteForceAgreeWithMirrorGhosts) { expectBackendsAgree<TypeParam::value>(); }

// ---- The Euler-only scope -----------------------------------------------------------------------

TEST(Rates, ProjectLeavesAnInviscidStoreUnchanged) {
    SpatialSolverConfig<1> cfg = twoGases<1>();
    Particles<1> p = makeParticles<1>(kPair1D);
    SpatialSolver<1, CubicSpline, kND> solver(cfg);
    solver.project(p, ProjectionMode::predict);
    solver.project(p, ProjectionMode::update);
    const auto rho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.rho);
    const auto u   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.u);
    EXPECT_EQ(rho(1), 1.25);
    EXPECT_EQ(u(1), 2.4);
}

TEST(Rates, APartIdOutsideThePartTablesIsAnError) {
    std::vector<Seed<1>> seeds = kPair1D;
    seeds[1].part              = 2;
    Particles<1> p             = makeParticles<1>(seeds);
    SpatialSolver<1, CubicSpline, kND> solver(twoGases<1>());
    EXPECT_THROW(solver.computeRates(p), std::out_of_range);
}

TEST(Rates, AStoreWithTheGradientGroupIsRefusedForNow) {
    sphiros::ParticleOptions o;
    o.gradient_group = true;
    Particles<1> p(2, o);
    p.setCounts(2, 0);
    SpatialSolver<1, CubicSpline, kND> solver(twoGases<1>());
    EXPECT_THROW(solver.computeRates(p), std::logic_error);
}

}  // namespace
