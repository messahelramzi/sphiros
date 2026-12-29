// Periodic boundaries behind the ghost-refresh seam, on one rank. Expected ghosts are
// hand-worked literals:
//  - a Particle within κh_max of a periodic face gets an image shifted by ±L along that axis, and
//    corner images where two periodic axes meet; every field travels unchanged but x;
//  - mirror planes on the other axes reflect the periodic images too (Couette: periodic in x, walls
//    in y);
//  - halo point 2 copies Ω and ∇v unchanged;
//  - halo point 1 wraps Owned positions back into [lo, hi);
//  - bad axes, mirror planes across a periodic axis and ranges shorter than 2κh_max are refused.
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "ghosts/ghost_refresh.hpp"
#include "particles/particles.hpp"

namespace {

using sphiros::GhostRefresh;
using sphiros::MirrorPlane;
using sphiros::MirrorType;
using sphiros::ParticleOptions;
using sphiros::Particles;
using sphiros::PeriodicAxis;
using sphiros::Real;
using sphiros::Vec;

constexpr Real kKappa = 2.0;  // with h = 0.05 the reach κh_max is 0.1
constexpr Real kTol   = 1e-14;

template <int D>
struct Seed {
    Vec<D> x, v;
};

/// Owned Particles from seeds, h = 0.05, capacity exactly n so the refresh must grow the store; every
/// other field identifies its Particle i (global id i, ρ = 1 + i, ...).
template <int D>
Particles<D> makeParticles(const std::vector<Seed<D>>& seeds, ParticleOptions options = {}) {
    const std::size_t n = seeds.size();
    Particles<D> p(n, options);
    p.setCounts(n, 0);
    auto x    = Kokkos::create_mirror_view(p.x), v = Kokkos::create_mirror_view(p.v);
    auto h    = Kokkos::create_mirror_view(p.h), rho = Kokkos::create_mirror_view(p.rho);
    auto eint = Kokkos::create_mirror_view(p.eint), m = Kokkos::create_mirror_view(p.mass);
    auto gid = Kokkos::create_mirror_view(p.global_id);
    for (std::size_t i = 0; i < n; ++i) {
        for (int k = 0; k < D; ++k) {
            x(i, k) = seeds[i].x[k];
            v(i, k) = seeds[i].v[k];
        }
        h(i)    = 0.05;
        rho(i)  = 1.0 + i;
        eint(i) = 2.0 + i;
        m(i)    = 0.01 * (1 + i);
        gid(i)  = static_cast<std::int64_t>(i);
    }
    Kokkos::deep_copy(p.x, x);
    Kokkos::deep_copy(p.v, v);
    Kokkos::deep_copy(p.h, h);
    Kokkos::deep_copy(p.rho, rho);
    Kokkos::deep_copy(p.eint, eint);
    Kokkos::deep_copy(p.mass, m);
    Kokkos::deep_copy(p.global_id, gid);
    return p;
}

/// One expected ghost: its source's global id, position and velocity.
template <int D>
struct Image {
    std::int64_t source;
    Vec<D> x, v;
};

template <int D>
std::string show(const Vec<D>& a) {
    std::ostringstream s;
    s << "(";
    for (int k = 0; k < D; ++k) s << (k ? ", " : "") << a[k];
    return s.str() + ")";
}

/// The ghosts of p are exactly the expected images, in any order, each carrying its source's fields.
template <int D>
void expectGhosts(const Particles<D>& p, const std::vector<Image<D>>& expected) {
    ASSERT_EQ(p.n_ghost(), expected.size());
    const auto x    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.x);
    const auto v    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.v);
    const auto h    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.h);
    const auto rho  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.rho);
    const auto eint = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.eint);
    const auto m    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.mass);
    const auto gid  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
    std::vector<bool> used(expected.size(), false);
    for (std::size_t g = p.n_owned(); g < p.size(); ++g) {
        Vec<D> gx, gv;
        for (int k = 0; k < D; ++k) {
            gx[k] = x(g, k);
            gv[k] = v(g, k);
        }
        bool found = false;
        for (std::size_t e = 0; e < expected.size() && !found; ++e) {
            bool same = !used[e] && expected[e].source == gid(g);
            for (int k = 0; k < D; ++k)
                same = same && std::abs(expected[e].x[k] - gx[k]) < kTol && std::abs(expected[e].v[k] - gv[k]) < kTol;
            if (same) used[e] = found = true;
        }
        EXPECT_TRUE(found) << "unexpected ghost of " << gid(g) << " at " << show<D>(gx) << " with v " << show<D>(gv);
        const std::size_t s = static_cast<std::size_t>(gid(g));
        EXPECT_EQ(h(g), h(s));
        EXPECT_EQ(rho(g), rho(s));
        EXPECT_EQ(eint(g), eint(s));
        EXPECT_EQ(m(g), m(s));
    }
}

const std::vector<MirrorPlane<2>> kNoPlanes{};

TEST(PeriodicGhosts, OneAxisShiftsTheParticlesNearEitherFace) {
    Particles<2> p = makeParticles<2>({{{0.05, 0.5}, {1, 2}}, {{0.97, 0.3}, {3, 4}}, {{0.5, 0.5}, {5, 6}}});
    GhostRefresh<2> refresh(kNoPlanes, {{0, 0.0, 1.0}});
    refresh.haloPointOne(p, kKappa);
    expectGhosts<2>(p, {{0, {1.05, 0.5}, {1, 2}}, {1, {-0.03, 0.3}, {3, 4}}});
}

TEST(PeriodicGhosts, TwoAxesAddTheCornerImage) {
    Particles<2> p = makeParticles<2>({{{0.05, 1.95}, {1, 2}}});
    GhostRefresh<2> refresh(kNoPlanes, {{0, 0.0, 1.0}, {1, 1.0, 2.0}});
    refresh.haloPointOne(p, kKappa);
    expectGhosts<2>(p, {{0, {1.05, 1.95}, {1, 2}}, {0, {0.05, 0.95}, {1, 2}}, {0, {1.05, 0.95}, {1, 2}}});
}

TEST(PeriodicGhosts, ThreeAxesGiveSevenImagesAtAVertex) {
    Particles<3> p = makeParticles<3>({{{0.02, 0.03, 0.96}, {1, 2, 3}}});
    GhostRefresh<3> refresh({}, {{0, 0.0, 1.0}, {1, 0.0, 1.0}, {2, 0.0, 1.0}});
    refresh.haloPointOne(p, kKappa);
    std::vector<Image<3>> expected;
    for (int set = 1; set < 8; ++set)
        expected.push_back({0,
                            {0.02 + ((set & 1) ? 1.0 : 0.0), 0.03 + ((set & 2) ? 1.0 : 0.0), 0.96 - ((set & 4) ? 1.0 : 0.0)},
                            {1, 2, 3}});
    expectGhosts<3>(p, expected);
}

// Periodic in x, a fixed stick wall y = 0: the wall reflects the Particle and its periodic image.
TEST(PeriodicGhosts, AMirrorPlaneReflectsThePeriodicImagesToo) {
    Particles<2> p = makeParticles<2>({{{0.05, 0.05}, {1, 2}}});
    GhostRefresh<2> refresh({{{0, 0}, {0, -1}, MirrorType::stick}}, {{0, 0.0, 1.0}});
    refresh.haloPointOne(p, kKappa);
    expectGhosts<2>(p, {{0, {1.05, 0.05}, {1, 2}}, {0, {0.05, -0.05}, {-1, -2}}, {0, {1.05, -0.05}, {-1, -2}}});
}

TEST(PeriodicGhosts, HaloPointTwoCopiesOmegaAndTheVelocityGradient) {
    ParticleOptions options;
    options.gradient_group = true;
    Particles<2> p         = makeParticles<2>({{{0.05, 0.5}, {1, 2}}, {{0.5, 0.5}, {0, 0}}}, options);
    GhostRefresh<2> refresh(kNoPlanes, {{0, 0.0, 1.0}});
    refresh.haloPointOne(p, kKappa);
    ASSERT_EQ(p.n_ghost(), 1u);
    {
        auto omega = Kokkos::create_mirror_view(p.omega);
        auto grad  = Kokkos::create_mirror_view(p.grad_v);
        for (std::size_t i = 0; i < p.size(); ++i) {
            omega(i) = i < p.n_owned() ? 10.0 + i : -1.0;
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b) grad(i, a, b) = i < p.n_owned() ? 1.0 + 2 * a + b + 10.0 * i : -1.0;
        }
        Kokkos::deep_copy(p.omega, omega);
        Kokkos::deep_copy(p.grad_v, grad);
    }
    refresh.haloPointTwo(p);
    const auto omega = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.omega);
    const auto grad  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.grad_v);
    EXPECT_EQ(omega(2), 10.0);
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) EXPECT_EQ(grad(2, a, b), 1.0 + 2 * a + b) << a << b;
}

TEST(PeriodicGhosts, HaloPointOneWrapsOwnedPositionsIntoTheRange) {
    Particles<2> p = makeParticles<2>({{{1.02, 0.5}, {1, 2}}, {{-0.01, 0.5}, {3, 4}}, {{2.5, 0.5}, {0, 0}}});
    GhostRefresh<2> refresh(kNoPlanes, {{0, 0.0, 1.0}});
    refresh.haloPointOne(p, kKappa);
    const auto x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.x);
    EXPECT_NEAR(x(0, 0), 0.02, kTol);
    EXPECT_NEAR(x(1, 0), 0.99, kTol);
    EXPECT_NEAR(x(2, 0), 0.5, kTol);
    for (std::size_t i = 0; i < p.n_owned(); ++i) {
        EXPECT_GE(x(i, 0), 0.0);
        EXPECT_LT(x(i, 0), 1.0);
        EXPECT_EQ(x(i, 1), 0.5);
    }
}

TEST(PeriodicGhosts, BadAxesAndPlanesAcrossAPeriodicAxisAreRefused) {
    EXPECT_THROW(GhostRefresh<2>(kNoPlanes, {{2, 0.0, 1.0}}), std::invalid_argument);                  // no axis z in 2D
    EXPECT_THROW(GhostRefresh<2>(kNoPlanes, {{0, 1.0, 1.0}}), std::invalid_argument);                  // empty range
    EXPECT_THROW(GhostRefresh<2>(kNoPlanes, {{0, 0.0, 1.0}, {0, 0.0, 2.0}}), std::invalid_argument);  // twice
    EXPECT_THROW(GhostRefresh<2>({{{0, 0}, {-1, 0}, MirrorType::slip}}, {{0, 0.0, 1.0}}), std::invalid_argument);
    EXPECT_NO_THROW(GhostRefresh<2>({{{0, 0}, {0, -1}, MirrorType::slip}}, {{0, 0.0, 1.0}}));
}

TEST(PeriodicGhosts, ARangeShorterThanTwiceTheReachIsRefused) {
    Particles<2> p = makeParticles<2>({{{0.05, 0.5}, {1, 2}}});
    GhostRefresh<2> refresh(kNoPlanes, {{0, 0.0, 0.19}});  // 2κh_max = 0.2
    EXPECT_THROW(refresh.haloPointOne(p, kKappa), std::runtime_error);
}

}  // namespace
