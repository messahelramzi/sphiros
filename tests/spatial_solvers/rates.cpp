// The rate-evaluation seam: SpatialSolver::computeRates for
// Inviscid Parts and the three discretisations, through the BVH and the brute-force neighbour backend.
//  - Two Particles against values from an independent transcription of the formulas.
//  - A uniform lattice in a box of slip mirror planes stays at rest.
//  - Pair terms are antisymmetric: total momentum (and, where the viscosity form allows, energy) rates
//    sum to zero on a cloud with no ghosts.
//  - With equal masses the mass discretisation matches number_density.
//  - The BVH and brute-force backends agree.
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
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
    const auto inviscid     = cfg.material_models.add(Inviscid{});
    cfg.part_eos            = {cfg.eos.add(IdealGas({1.4, 0.0})), cfg.eos.add(StiffenedGas({2.0, 0.2, 0.0}))};
    cfg.part_material_model = {inviscid, inviscid};
    return cfg;
}

template <int D>
struct Seed {
    Vec<D> x, v;
    Real m, rho, eint;
    int part = 0;
};

template <int D>
Particles<D> makeParticles(const std::vector<Seed<D>>& seeds, const sphiros::ParticleOptions& options = {}) {
    const std::size_t n = seeds.size();
    Particles<D> p(n, options);
    p.setCounts(n, 0);
    auto x    = Kokkos::create_mirror_view(p.x);
    auto v    = Kokkos::create_mirror_view(p.v);
    auto m    = Kokkos::create_mirror_view(p.mass);
    auto rho  = Kokkos::create_mirror_view(p.rho);
    auto eint = Kokkos::create_mirror_view(p.eint);
    auto pid  = Kokkos::create_mirror_view(p.part_id);
    for (std::size_t i = 0; i < n; ++i) {
        for (int k = 0; k < D; ++k) {
            x(i, k) = seeds[i].x[k];
            v(i, k) = seeds[i].v[k];
        }
        m(i)    = seeds[i].m;
        rho(i)  = seeds[i].rho;
        eint(i) = seeds[i].eint;
        pid(i)  = seeds[i].part;
    }
    Kokkos::deep_copy(p.x, x);
    Kokkos::deep_copy(p.v, v);
    Kokkos::deep_copy(p.mass, m);
    Kokkos::deep_copy(p.rho, rho);
    Kokkos::deep_copy(p.eint, eint);
    Kokkos::deep_copy(p.part_id, pid);
    return p;
}

/// The Owned Particles' rates on the host.
template <int D>
struct Rates {
    std::vector<Real> drhodt, deintdt, h, omega;
    std::vector<Vec<D>> dvdt;
};

template <int D>
Rates<D> ratesOf(const Particles<D>& p) {
    const auto drho  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.drhodt);
    const auto deint = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.deintdt);
    const auto dv    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.dvdt);
    const auto h     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.h);
    const auto om    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.omega);
    Rates<D> r;
    for (std::size_t i = 0; i < p.n_owned(); ++i) {
        r.drhodt.push_back(drho(i));
        r.deintdt.push_back(deint(i));
        r.h.push_back(h(i));
        r.omega.push_back(om(i));
        Vec<D> a;
        for (int k = 0; k < D; ++k) a[k] = dv(i, k);
        r.dvdt.push_back(a);
    }
    return r;
}

// ---- Two Particles: values from tests/spatial_solvers/two_particles.py --------------------------------
// Cubic spline, η = 1.2, IdealGas γ = 1.4, default dissipation; m = 1, 0.8; ρ = 1, 1.25; eint = 2.5, 2.4
// (p = 1, 1.2); an approaching pair. The 2D pair's v_ij is oblique to x_ij, which tells the default
// radial momentum dissipation (along x_ij) from the full v_ij.
template <int D>
struct Expected {
    Real h, omega, drhodt;
    Vec<D> dvdt;
    Real deintdt;
};

template <int D, template <int> class Search, Discretisation Disc = kND>
void expectTwoParticles(const SpatialSolverConfig<D>& cfg, const std::vector<Seed<D>>& seeds,
                        const std::array<Expected<D>, 2>& expected, Real min_h_over_vsig) {
    Particles<D> p = makeParticles<D>(seeds);
    SpatialSolver<D, CubicSpline, Disc, Search> solver(cfg);
    const RateStats stats = solver.computeRates(p);
    const Rates<D> r      = ratesOf<D>(p);
    constexpr Real tol    = 1e-13;
    for (int i = 0; i < 2; ++i) {
        SCOPED_TRACE("Particle " + std::to_string(i));
        EXPECT_NEAR(r.h[i], expected[i].h, tol);
        EXPECT_NEAR(r.omega[i], expected[i].omega, tol);
        EXPECT_NEAR(r.drhodt[i], expected[i].drhodt, tol);
        for (int k = 0; k < D; ++k) EXPECT_NEAR(r.dvdt[i][k], expected[i].dvdt[k], tol);
        EXPECT_NEAR(r.deintdt[i], expected[i].deintdt, tol);
    }
    EXPECT_NEAR(stats.min_h_over_vsig, min_h_over_vsig, tol);
}

const std::vector<Seed<1>> kPair1D            = {{{0.0}, {1.0}, 1.0, 1.0, 2.5}, {{1.0}, {-1.0}, 0.8, 1.25, 2.4}};
const std::array<Expected<1>, 2> kPair1DRates = {
    {{1.2, 0.6604938271604939, 1.3187905510020077, {-5.855989516906771}, 6.106395784797504},
     {0.768, 0.661491613819766, 0.9930624016106893, {7.3199868961334635}, 7.006979061270049}}};

template <template <int> class Search>
void expectTwoParticles1D() {
    expectTwoParticles<1, Search>(twoGases<1>(), kPair1D, kPair1DRates, 0.09454940353504626);
}

TEST(Rates, TwoParticlesMatchTheReferenceWithTheBVH) { expectTwoParticles1D<BVHSearch>(); }

// ---- Profiling regions: what a Kokkos Tool sees of one rate evaluation --------------------------------
std::vector<std::string> g_regions;  // the open regions' names, pushed and popped
std::vector<std::string> g_entered;  // every region pushed, "<depth> <name>", in order

void pushRegion(const char* name) {
    g_entered.push_back(std::to_string(g_regions.size()) + " " + name);
    g_regions.emplace_back(name);
}
void popRegion() {
    ASSERT_FALSE(g_regions.empty()) << "a region popped that was never pushed";
    g_regions.pop_back();
}

TEST(Rates, AToolSeesEachStageAsANestedRegion) {
    Particles<1> p = makeParticles<1>(kPair1D);
    SpatialSolver<1, CubicSpline, kND, BVHSearch> solver(twoGases<1>());
    g_regions.clear();
    g_entered.clear();
    Kokkos::Tools::Experimental::set_push_region_callback(pushRegion);
    Kokkos::Tools::Experimental::set_pop_region_callback(popRegion);
    solver.computeRates(p);
    Kokkos::Tools::Experimental::set_push_region_callback(nullptr);
    Kokkos::Tools::Experimental::set_pop_region_callback(nullptr);
    EXPECT_TRUE(g_regions.empty()) << "unpopped: " << (g_regions.empty() ? "" : g_regions.back());
    // SPHIROS's stages, in order and nested; ArborX's own regions (its version's) sit inside the search's.
    std::vector<std::string> ours;
    for (const std::string& e : g_entered) {
        if (e.find(" sphiros::") != std::string::npos) ours.push_back(e);
        if (e.find(" ArborX::") != std::string::npos) EXPECT_GE(std::stoi(e), 2) << e;
    }
    const std::vector<std::string> expected = {"0 sphiros::SpatialSolver::computeRates",
                                               "1 sphiros::GhostRefresh::haloPointOne",
                                               "2 sphiros::MPIHalo::build",  // one rank: no send lists, no exchange
                                               "2 sphiros::MirrorGhosts::build",
                                               "3 sphiros::Particles::ensureCapacity",
                                               "1 sphiros::BVHSearch::build",
                                               "1 sphiros::SpatialSolver::computeRates::pass_a",
                                               "2 sphiros::BVHSearch::forEachPair",
                                               "1 sphiros::GhostRefresh::haloPointTwo",
                                               "2 sphiros::MPIHalo::update",
                                               "2 sphiros::PeriodicGhosts::update",
                                               "2 sphiros::MirrorGhosts::update",
                                               "1 sphiros::SpatialSolver::computeRates::pass_b",
                                               "2 sphiros::BVHSearch::forEachPair",
                                               "1 sphiros::SpatialSolver::computeRates::dt_bounds"};
    EXPECT_EQ(ours, expected);
}
TEST(Rates, TwoParticlesMatchTheReferenceWithBruteForce) { expectTwoParticles1D<BruteForceSearch>(); }

// Particle 1 in Part 1 (also IdealGas γ = 1.4): without conductivity across Parts only deint/dt changes.
TEST(Rates, TwoParticlesWithoutConductivityAcrossParts) {
    SpatialSolverConfig<1> cfg                = twoGases<1>();
    cfg.part_eos[1]                           = cfg.part_eos[0];
    cfg.dissipation.conductivity_across_parts = false;
    std::vector<Seed<1>> seeds                = kPair1D;
    seeds[1].part                             = 1;
    std::array<Expected<1>, 2> expected       = kPair1DRates;
    expected[0].deintdt                       = 6.206304240967757;
    expected[1].deintdt                       = 6.882093491057232;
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

const std::vector<Seed<2>> kPair2D = {{{0.0, 0.0}, {0.5, 0.2}, 1.0, 1.0, 2.5},
                                      {{0.6, 0.3}, {-0.4, 0.7}, 0.8, 1.25, 2.4}};

TEST(Rates, TwoParticlesIn2DWithAnObliqueVelocity) {
    expectTwoParticles<2, BVHSearch>(twoGases<2>(), kPair2D,
                                     {{{1.2,
                                        0.5610452922706813,
                                        0.27413384663599194,
                                        {-1.2566271152138118, -0.6283135576069059},
                                        0.38100613989307874},
                                       {0.96,
                                        0.6289856923222923,
                                        0.3684803958214022,
                                        {1.5707838940172645, 0.7853919470086322},
                                        0.5447518562448737}}},
                                     0.27878791554570853);
}

TEST(Rates, TwoParticlesIn2DWithTheFullViscosity) {
    SpatialSolverConfig<2> cfg = twoGases<2>();
    cfg.dissipation.viscosity  = Viscosity::full;
    expectTwoParticles<2, BVHSearch>(cfg, kPair2D,
                                     {{{1.2,
                                        0.5610452922706813,
                                        0.27413384663599194,
                                        {-1.6144387194930925, 0.08730965095165588},
                                        0.38100613989307874},
                                       {0.96,
                                        0.6289856923222923,
                                        0.3684803958214022,
                                        {2.018048399366365, -0.10913706368956977},
                                        0.5447518562448737}}},
                                     0.27878791554570853);
}

// The matched forms of the other discretisations: Ω with m_j, continuity and momentum
// weighted by m_j (mass) or V_j (volume). The pair's masses differ (1 and 0.8), so each form differs.
constexpr Discretisation kMass   = Discretisation::mass;
constexpr Discretisation kVolume = Discretisation::volume;

TEST(Rates, TwoParticlesWithTheMassDiscretisation) {
    expectTwoParticles<1, BVHSearch, kMass>(
        twoGases<1>(), kPair1D,
        {{{1.2, 0.617283950617284, 1.1295382145534094, {-5.808991708071375}, 5.917143448348906},
          {0.768, 0.7157534061635963, 1.1481026339964373, {7.2612396350892165}, 7.1260499597423035}}},
        0.09454940353504626);
    expectTwoParticles<2, BruteForceSearch, kMass>(
        twoGases<2>(), kPair2D,
        {{{1.2, 0.5856795103673803, 0.2120815067424846, {-1.2608190532068806, -0.6304095266034403}, 0.3189537999995714},
          {0.96,
           0.6151780197143215,
           0.47391187301704385,
           {1.5760238165086007, 0.7880119082543003},
           0.6257232307311265}}},
        0.27878791554570853);
    SpatialSolverConfig<2> full = twoGases<2>();
    full.dissipation.viscosity  = Viscosity::full;
    expectTwoParticles<2, BVHSearch, kMass>(
        full, kPair2D,
        {{{1.2, 0.5856795103673803, 0.2120815067424846, {-1.6186306574861613, 0.08521368195512141}, 0.3189537999995714},
          {0.96,
           0.6151780197143215,
           0.47391187301704385,
           {2.0232883218577014, -0.10651710244390167},
           0.6257232307311265}}},
        0.27878791554570853);
}

TEST(Rates, TwoParticlesWithTheVolumeDiscretisation) {
    expectTwoParticles<1, BruteForceSearch, kVolume>(
        twoGases<1>(), kPair1D,
        {{{1.2, 0.617283950617284, 0.9045382145534097, {-5.7851016589594275}, 5.692143448348906},
          {0.768, 0.7157534061635963, 1.4365464845434872, {7.231377073699284}, 7.347574836962437}}},
        0.09454940353504626);
    expectTwoParticles<2, BVHSearch, kVolume>(
        twoGases<2>(), kPair2D,
        {{{1.2,
           0.5856795103673803,
           0.17137605267955203,
           {-1.3127110886324609, -0.6563555443162304},
           0.27824834593663883},
          {0.96, 0.6151780197143215, 0.595063040154999, {1.640888860790576, 0.820444430395288}, 0.718767327093076}}},
        0.27878791554570853);
    SpatialSolverConfig<2> full = twoGases<2>();
    full.dissipation.viscosity  = Viscosity::full;
    expectTwoParticles<2, BruteForceSearch, kVolume>(
        full, kPair2D,
        {{{1.2,
           0.5856795103673803,
           0.17137605267955203,
           {-1.6705226929117416, 0.059267664242331264},
           0.27824834593663883},
          {0.96, 0.6151780197143215, 0.595063040154999, {2.088153366139677, -0.07408458030291398}, 0.718767327093076}}},
        0.27878791554570853);
}

// ---- A uniform lattice in a box of slip mirror planes ----------------------------------------------

template <class K, int Dim>
struct Case {
    using Kernel           = K;
    static constexpr int d = Dim;
};
// The reference Fortran code's two kernels in every D, and every other kernel in 2D (the kernel tests
// cover each one in every D; here they meet the solver).
using Cases = testing::Types<Case<Gaussian, 1>, Case<Gaussian, 2>, Case<Gaussian, 3>, Case<CubicSpline, 1>,
                             Case<CubicSpline, 2>, Case<CubicSpline, 3>, Case<sphiros::QuarticSpline, 2>,
                             Case<sphiros::QuinticSpline, 2>, Case<sphiros::WendlandC2, 2>,
                             Case<sphiros::WendlandC4, 2>, Case<sphiros::WendlandC6, 2>, Case<sphiros::Sinc, 2>>;
struct CaseName {
    template <class C>
    static std::string GetName(int) {
        return std::string(C::Kernel::name) + "_D" + std::to_string(C::d);
    }
};

template <class C>
class UniformLattice : public testing::Test {};
TYPED_TEST_SUITE(UniformLattice, Cases, CaseName);

/// n^D cells of the unit box, Particles at the cell centres.
template <int D>
std::vector<Seed<D>> lattice(int n, Real rho, Real eint) {
    const Real dx = 1.0 / n;
    std::vector<Seed<D>> seeds;
    int total = 1;
    for (int k = 0; k < D; ++k) total *= n;
    for (int c = 0; c < total; ++c) {
        Seed<D> s{};
        int rest = c;
        for (int k = 0; k < D; ++k, rest /= n) s.x[k] = (rest % n + 0.5) * dx;
        s.m    = rho * std::pow(dx, D);
        s.rho  = rho;
        s.eint = eint;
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
    constexpr int D = TypeParam::d;
    const int n     = D == 1 ? 32 : D == 2 ? 16 : 10;
    const Real rho = 1.0, eint = 2.5;  // p = 1, c = √1.4
    SpatialSolverConfig<D> cfg = twoGases<D>();
    cfg.mirror_planes          = unitBox<D>(MirrorType::slip);
    Particles<D> p             = makeParticles<D>(lattice<D>(n, rho, eint));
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
        EXPECT_EQ(r.deintdt[i], 0.0) << i;
    }
    // At rest every pair has v_sig = 2c.
    EXPECT_NEAR(stats.min_h_over_vsig, h / (2 * std::sqrt(1.4)), 1e-15);
    EXPECT_EQ(stats.viscous_dt, std::numeric_limits<Real>::infinity()) << "Inviscid has no viscous bound";
}

// ---- Antisymmetric pair terms on a cloud with no ghosts --------------------------------------------

/// A jittered lattice of two Parts with random ρ, eint and v: real compressions, a 1.5× spread in h.
/// Part 1's mass is `mass_ratio` times Part 0's (masses are constant per Part).
template <int D>
std::vector<Seed<D>> cloud(int n, unsigned seed, Real mass_ratio = 1) {
    std::vector<Seed<D>> seeds = lattice<D>(n, 1.0, 2.0);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<Real> jitter(-0.2, 0.2), rho(0.8, 1.2), eint(1.0, 3.0), v(-0.5, 0.5);
    const Real dx = 1.0 / n;
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        for (int k = 0; k < D; ++k) {
            seeds[i].x[k] += jitter(gen) * dx;
            seeds[i].v[k] = v(gen);
        }
        seeds[i].rho  = rho(gen);
        seeds[i].eint = eint(gen);
        seeds[i].part = seeds[i].x[0] < 0.5 ? 0 : 1;
        if (seeds[i].part == 1) seeds[i].m *= mass_ratio;
    }
    return seeds;
}

template <int D>
int cloudSize() {
    return D == 1 ? 60 : D == 2 ? 16 : 8;
}

template <class T>
class Conservation : public testing::Test {};
using Dims =
    testing::Types<std::integral_constant<int, 1>, std::integral_constant<int, 2>, std::integral_constant<int, 3>>;
struct DimName {
    template <class T>
    static std::string GetName(int) {
        return "D" + std::to_string(T::value);
    }
};
TYPED_TEST_SUITE(Conservation, Dims, DimName);

/// Σ m_i dv_i and Σ m_i (du_i + v_i·dv_i), each against the sum of the magnitudes of its terms.
/// Returns the energy rate relative to that sum. The cloud's Parts differ in mass by 0.6, so every
/// discretisation's mass weights are exercised.
template <int D, Discretisation Disc = kND, class Kernel = Gaussian>
Real expectConserved(const SpatialSolverConfig<D>& cfg, bool energy) {
    const std::vector<Seed<D>> seeds = cloud<D>(cloudSize<D>(), 2024u + D, 0.6);
    Particles<D> p                   = makeParticles<D>(seeds);
    SpatialSolver<D, Kernel, Disc> solver(cfg);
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
        e += seeds[i].m * (r.deintdt[i] + kin);
        e_abs += std::abs(seeds[i].m * r.deintdt[i]) + std::abs(seeds[i].m * kin);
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

/// Conservation with the default dissipation, without conductivity across Parts, and with the pressure
/// terms alone (every α = 0).
template <int D, Discretisation Disc>
void expectConservedForEachDissipation() {
    SpatialSolverConfig<D> cfg = twoGases<D>();
    expectConserved<D, Disc>(cfg, true);
    cfg.dissipation.conductivity_across_parts = false;
    expectConserved<D, Disc>(cfg, true);
    cfg.dissipation.alpha_rho = cfg.dissipation.alpha_v = cfg.dissipation.alpha_eint = 0;  // pressure terms alone
    expectConserved<D, Disc>(cfg, true);
}

// Every kernel's pair terms are antisymmetric, negative lobes included: momentum and energy hold to
// round-off on the jittered two-Part cloud, with the default dissipation.
TYPED_TEST(UniformLattice, ConservesMomentumAndEnergyOnACloud) {
    constexpr int D = TypeParam::d;
    expectConserved<D, kND, typename TypeParam::Kernel>(twoGases<D>(), true);
}

// The kernel's parameters reach the solver: the Sinc exponent n changes the rates.
TEST(KernelParameters, TheSincExponentReachesTheSolver) {
    const std::vector<Seed<1>> seeds = cloud<1>(cloudSize<1>(), 7u, 0.6);
    std::vector<Real> drhodt[2];
    int k = 0;
    for (const Real n : {5.0, 9.0}) {
        SpatialSolverConfig<1> cfg = twoGases<1>();
        cfg.kernel_params          = {n};
        Particles<1> p             = makeParticles<1>(seeds);
        SpatialSolver<1, sphiros::Sinc, kND> solver(cfg);
        solver.computeRates(p);
        drhodt[k++] = ratesOf<1>(p).drhodt;
    }
    Real largest = 0;
    for (std::size_t i = 0; i < seeds.size(); ++i) largest = std::max(largest, std::abs(drhodt[0][i] - drhodt[1][i]));
    EXPECT_GT(largest, 1e-3);
    // The default (no values) is n = 5.
    SpatialSolverConfig<1> cfg = twoGases<1>();
    Particles<1> p             = makeParticles<1>(seeds);
    SpatialSolver<1, sphiros::Sinc, kND> solver(cfg);
    solver.computeRates(p);
    EXPECT_EQ(ratesOf<1>(p).drhodt, drhodt[0]);
}

TYPED_TEST(Conservation, MomentumAndEnergyWithFullDissipationAndAcrossParts) {
    expectConservedForEachDissipation<TypeParam::value, kND>();
}
TYPED_TEST(Conservation, MomentumAndEnergyWithTheMassDiscretisation) {
    expectConservedForEachDissipation<TypeParam::value, Discretisation::mass>();
}
TYPED_TEST(Conservation, MomentumAndEnergyWithTheVolumeDiscretisation) {
    expectConservedForEachDissipation<TypeParam::value, Discretisation::volume>();
}

// With one mass for every Particle the mass and number_density equations are the same: they differ
// only in the order of the arithmetic. (They differ where masses differ: see the two-Particle tests.)
TYPED_TEST(Conservation, MassMatchesNumberDensityWithEqualMasses) {
    constexpr int D            = TypeParam::value;
    SpatialSolverConfig<D> cfg = twoGases<D>();
    const auto seeds           = cloud<D>(cloudSize<D>(), 31u);
    Particles<D> a = makeParticles<D>(seeds), b = makeParticles<D>(seeds);
    SpatialSolver<D, Gaussian, kND> nd(cfg);
    SpatialSolver<D, Gaussian, Discretisation::mass> mass(cfg);
    nd.computeRates(a);
    mass.computeRates(b);
    const Rates<D> ra = ratesOf<D>(a), rb = ratesOf<D>(b);
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        EXPECT_NEAR(ra.omega[i], rb.omega[i], 1e-13 * std::abs(rb.omega[i])) << i;
        EXPECT_NEAR(ra.drhodt[i], rb.drhodt[i], 1e-12 * (1 + std::abs(rb.drhodt[i]))) << i;
        EXPECT_NEAR(ra.deintdt[i], rb.deintdt[i], 1e-12 * (1 + std::abs(rb.deintdt[i]))) << i;
        for (int k = 0; k < D; ++k)
            EXPECT_NEAR(ra.dvdt[i][k], rb.dvdt[i][k], 1e-12 * (1 + std::abs(rb.dvdt[i][k]))) << i;
    }
}

// The full momentum dissipation uses the whole v_ij while the energy term returns only ½ v_r²,
// so in 2D and 3D shear loses kinetic energy without heating: energy is exact in 1D only,
// where v_ij = v_r r̂, or with α_v = 0.
TYPED_TEST(Conservation, TheFullViscosityConservesEnergyIn1DOnly) {
    constexpr int D            = TypeParam::value;
    SpatialSolverConfig<D> cfg = twoGases<D>();
    cfg.dissipation.viscosity  = Viscosity::full;
    const Real energy_rate     = expectConserved<D>(cfg, D == 1);
    if constexpr (D > 1) {
        EXPECT_LT(energy_rate, -1e-6) << "the full viscosity loses energy in 2D and 3D";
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
        EXPECT_NEAR(ra.deintdt[i], rb.deintdt[i], 1e-11 * (1 + std::abs(rb.deintdt[i]))) << i;
        for (int k = 0; k < D; ++k)
            EXPECT_NEAR(ra.dvdt[i][k], rb.dvdt[i][k], 1e-11 * (1 + std::abs(rb.dvdt[i][k]))) << i;
    }
}

TYPED_TEST(Conservation, BVHAndBruteForceAgreeWithMirrorGhosts) { expectBackendsAgree<TypeParam::value>(); }

// The volume discretisation differs from number_density even with equal masses (its weights are V_j,
// and the cloud's densities vary): a guard that the discretisation reaches the passes.
TYPED_TEST(Conservation, VolumeDiffersFromNumberDensity) {
    constexpr int D            = TypeParam::value;
    SpatialSolverConfig<D> cfg = twoGases<D>();
    const auto seeds           = cloud<D>(cloudSize<D>(), 31u);
    Particles<D> a = makeParticles<D>(seeds), b = makeParticles<D>(seeds);
    SpatialSolver<D, Gaussian, kND> nd(cfg);
    SpatialSolver<D, Gaussian, Discretisation::volume> volume(cfg);
    nd.computeRates(a);
    volume.computeRates(b);
    const Rates<D> ra = ratesOf<D>(a), rb = ratesOf<D>(b);
    Real largest = 0;
    for (std::size_t i = 0; i < seeds.size(); ++i)
        largest = std::max(largest, std::abs(ra.drhodt[i] - rb.drhodt[i]) / (1 + std::abs(ra.drhodt[i])));
    EXPECT_GT(largest, 1e-3);
}

// ---- The Euler-only scope -----------------------------------------------------------------------

TEST(Rates, ProjectLeavesAnInviscidStoreUnchanged) {
    SpatialSolverConfig<1> cfg = twoGases<1>();
    Particles<1> p             = makeParticles<1>(kPair1D);
    SpatialSolver<1, CubicSpline, kND> solver(cfg);
    solver.project(p, ProjectionMode::predict);
    solver.project(p, ProjectionMode::update);
    const auto rho  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.rho);
    const auto eint = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.eint);
    EXPECT_EQ(rho(1), 1.25);
    EXPECT_EQ(eint(1), 2.4);
}

TEST(Rates, APartIdOutsideThePartTablesIsAnError) {
    std::vector<Seed<1>> seeds = kPair1D;
    seeds[1].part              = 2;
    Particles<1> p             = makeParticles<1>(seeds);
    SpatialSolver<1, CubicSpline, kND> solver(twoGases<1>());
    EXPECT_THROW(solver.computeRates(p), std::out_of_range);
}

// ---- The Newtonian viscous fluid -------------------------------------------------------

/// Part 0: IdealGas γ = 1.4, Newtonian of viscosity mu. Part 1: StiffenedGas γ = 2, p∞ = 0.2, Newtonian.
template <int D>
SpatialSolverConfig<D> twoViscousGases(Real mu) {
    SpatialSolverConfig<D> cfg;
    const auto newtonian    = cfg.material_models.add(sphiros::Newtonian({mu}));
    cfg.part_eos            = {cfg.eos.add(IdealGas({1.4, 0.0})), cfg.eos.add(StiffenedGas({2.0, 0.2, 0.0}))};
    cfg.part_material_model = {newtonian, newtonian};
    return cfg;
}

sphiros::ParticleOptions withGradients() {
    sphiros::ParticleOptions o;
    o.gradient_group = true;
    return o;
}

/// The Owned Particles' ∇v on the host, row-major per Particle.
template <int D>
std::vector<sphiros::Tensor<D>> gradientsOf(const Particles<D>& p) {
    const auto g = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.grad_v);
    std::vector<sphiros::Tensor<D>> out(p.n_owned());
    for (std::size_t i = 0; i < p.n_owned(); ++i)
        for (int a = 0; a < D; ++a)
            for (int b = 0; b < D; ++b) out[i][a * D + b] = g(i, a, b);
    return out;
}

/// A uniform shear v_x = γy on a 2D lattice with no ghosts. Away from the edges (beyond the kernel's
/// reach) ∇v = [[0, γ], [0, 0]] to the lattice's discretisation error, its trace is −(dρ/dt)/ρ exactly
/// (the estimator matches continuity), and the heating is τ:∇v/ρ = μγ²/ρ.
template <Discretisation Disc>
void expectUniformShear() {
    constexpr int D  = 2;
    const int n      = 24;
    const Real gamma = 0.8, mu = 0.05, rho = 1.0, dx = 1.0 / n;
    std::vector<Seed<D>> seeds = lattice<D>(n, rho, 2.5);
    for (auto& s : seeds) s.v[0] = gamma * s.x[1];
    Particles<D> p             = makeParticles<D>(seeds, withGradients());
    SpatialSolverConfig<D> cfg = twoViscousGases<D>(mu);
    cfg.dissipation.alpha_rho = cfg.dissipation.alpha_v = cfg.dissipation.alpha_eint = 0;  // the stress heating alone
    SpatialSolver<D, Gaussian, Disc> solver(cfg);
    const RateStats stats = solver.computeRates(p);
    const Rates<D> r      = ratesOf<D>(p);
    // Uniform ρ and h: the viscous bound C_ν h²/ν with C_ν = 0.125 and ν = μ/ρ.
    EXPECT_NEAR(stats.viscous_dt, 0.125 * r.h[0] * r.h[0] * rho / mu, 1e-15 * rho / mu);
    const std::vector<sphiros::Tensor<D>> g = gradientsOf<D>(p);

    const Real reach = Gaussian::kappa * 1.2 * dx;
    int interior     = 0;
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        const Real trace = g[i][0] + g[i][3];
        EXPECT_NEAR(trace, -r.drhodt[i] / rho, 1e-13) << i;
        const Vec<D>& x = seeds[i].x;
        if (x[0] < reach || x[0] > 1 - reach || x[1] < reach || x[1] > 1 - reach) continue;
        ++interior;
        EXPECT_NEAR(g[i][0], 0.0, 1e-3 * gamma) << i;
        EXPECT_NEAR(g[i][1], gamma, 1e-3 * gamma) << i;
        EXPECT_NEAR(g[i][2], 0.0, 1e-3 * gamma) << i;
        EXPECT_NEAR(g[i][3], 0.0, 1e-3 * gamma) << i;
        EXPECT_NEAR(r.deintdt[i], mu * gamma * gamma / rho, 3e-3 * mu * gamma * gamma / rho) << i;
    }
    EXPECT_GT(interior, 0);
}

TEST(ViscousRates, UniformShearHasItsGradientAndHeatingWithNumberDensity) {
    expectUniformShear<Discretisation::number_density>();
}
TEST(ViscousRates, UniformShearHasItsGradientAndHeatingWithMass) { expectUniformShear<Discretisation::mass>(); }
TEST(ViscousRates, UniformShearHasItsGradientAndHeatingWithVolume) { expectUniformShear<Discretisation::volume>(); }

/// With Newtonian Parts and no dissipation, momentum and total energy are conserved to round-off on the
/// jittered two-Part cloud: the stress work removed by pass B equals the heating τ:∇v/ρ.
template <int D, Discretisation Disc>
void expectViscousConservation() {
    SpatialSolverConfig<D> cfg = twoViscousGases<D>(0.3);
    cfg.dissipation.alpha_rho = cfg.dissipation.alpha_v = cfg.dissipation.alpha_eint = 0;
    const std::vector<Seed<D>> seeds = cloud<D>(cloudSize<D>(), 2024u + D, 0.6);
    Particles<D> p                   = makeParticles<D>(seeds, withGradients());
    Particles<D> euler               = makeParticles<D>(seeds);
    SpatialSolver<D, Gaussian, Disc> solver(cfg);
    solver.computeRates(p);
    SpatialSolverConfig<D> euler_cfg = twoGases<D>();
    euler_cfg.dissipation            = cfg.dissipation;
    SpatialSolver<D, Gaussian, Disc>(euler_cfg).computeRates(euler);
    const Rates<D> r = ratesOf<D>(p), e = ratesOf<D>(euler);
    Vec<D> mom{}, mom_abs{};
    Real energy = 0, energy_abs = 0, viscous_work = 0;
    for (std::size_t i = 0; i < seeds.size(); ++i) {
        Real kin = 0, kin_euler = 0;
        for (int k = 0; k < D; ++k) {
            mom[k] += seeds[i].m * r.dvdt[i][k];
            mom_abs[k] += std::abs(seeds[i].m * r.dvdt[i][k]);
            kin += seeds[i].v[k] * r.dvdt[i][k];
            kin_euler += seeds[i].v[k] * e.dvdt[i][k];
        }
        energy += seeds[i].m * (r.deintdt[i] + kin);
        energy_abs += std::abs(seeds[i].m * r.deintdt[i]) + std::abs(seeds[i].m * kin);
        viscous_work += seeds[i].m * (kin - kin_euler);
    }
    for (int k = 0; k < D; ++k) EXPECT_LT(std::abs(mom[k]), 1e-13 * mom_abs[k]) << "momentum, axis " << k;
    EXPECT_LT(std::abs(energy), 1e-13 * energy_abs) << "energy";
    EXPECT_LT(viscous_work, -1e-3 * energy_abs) << "the viscous stress must remove kinetic energy";
}

TYPED_TEST(Conservation, ViscousMomentumAndEnergyWithNumberDensity) {
    expectViscousConservation<TypeParam::value, kND>();
}
TYPED_TEST(Conservation, ViscousMomentumAndEnergyWithMass) {
    expectViscousConservation<TypeParam::value, Discretisation::mass>();
}
TYPED_TEST(Conservation, ViscousMomentumAndEnergyWithVolume) {
    expectViscousConservation<TypeParam::value, Discretisation::volume>();
}

}  // namespace
