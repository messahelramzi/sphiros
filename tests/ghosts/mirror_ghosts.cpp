// The ghost-refresh seam with the mirror provider on one rank. Expected
// ghosts are hand-worked literals: reflected positions, slip (normal velocity reflected) and stick
// (v_g = −v) velocities, corner/edge/vertex images as successive reflections in orthogonal planes
// (in 2D, the point reflection through the corner), carried fields copied from the source, s and
// ∇v reflected, and halo point 2 copying Ω from each ghost's source.
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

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
using sphiros::Real;
using sphiros::Vec;

constexpr Real kKappa = 2.0;
constexpr Real kTol   = 1e-14;

template <int D>
Vec<D> vec(std::initializer_list<Real> c) {
    Vec<D> v{};
    int k = 0;
    for (const Real x : c) {
        if (k < D) v[k] = x;
        ++k;
    }
    return v;
}

template <int D>
Vec<D> axis(int a, Real s) {
    Vec<D> v{};
    v[a] = s;
    return v;
}

template <int D>
struct Seed {
    Vec<D> x, v;
    Real h;
};

/// Owned Particles from seeds, capacity exactly n so the refresh must grow the store. Every carried
/// field gets a value that identifies its Particle i.
template <int D>
Particles<D> makeParticles(const std::vector<Seed<D>>& seeds, ParticleOptions options = {}) {
    const std::size_t n = seeds.size();
    Particles<D> p(n, options);
    p.setCounts(n, 0);
    auto x    = Kokkos::create_mirror_view(p.x);
    auto v    = Kokkos::create_mirror_view(p.v);
    auto h    = Kokkos::create_mirror_view(p.h);
    auto m    = Kokkos::create_mirror_view(p.mass);
    auto pid  = Kokkos::create_mirror_view(p.part_id);
    auto gid  = Kokkos::create_mirror_view(p.global_id);
    auto rho  = Kokkos::create_mirror_view(p.rho);
    auto eint = Kokkos::create_mirror_view(p.eint);
    auto pr   = Kokkos::create_mirror_view(p.p);
    auto c    = Kokkos::create_mirror_view(p.c);
    auto om   = Kokkos::create_mirror_view(p.omega);
    for (std::size_t i = 0; i < n; ++i) {
        for (int k = 0; k < D; ++k) {
            x(i, k) = seeds[i].x[k];
            v(i, k) = seeds[i].v[k];
        }
        h(i)    = seeds[i].h;
        m(i)    = 0.1 * static_cast<Real>(i + 1);
        pid(i)  = static_cast<int>(i) + 1;
        gid(i)  = 100 + static_cast<std::int64_t>(i);
        rho(i)  = 1.0 + static_cast<Real>(i);
        eint(i) = 10.0 + static_cast<Real>(i);
        pr(i)   = 20.0 + static_cast<Real>(i);
        c(i)    = 30.0 + static_cast<Real>(i);
        om(i)   = 40.0 + static_cast<Real>(i);
    }
    Kokkos::deep_copy(p.x, x);
    Kokkos::deep_copy(p.v, v);
    Kokkos::deep_copy(p.h, h);
    Kokkos::deep_copy(p.mass, m);
    Kokkos::deep_copy(p.part_id, pid);
    Kokkos::deep_copy(p.global_id, gid);
    Kokkos::deep_copy(p.rho, rho);
    Kokkos::deep_copy(p.eint, eint);
    Kokkos::deep_copy(p.p, pr);
    Kokkos::deep_copy(p.c, c);
    Kokkos::deep_copy(p.omega, om);
    return p;
}

/// One expected mirror ghost: its source and its reflected position and velocity.
template <int D>
struct Image {
    int source;
    Vec<D> x, v;
};

template <int D>
std::string show(const Vec<D>& a) {
    std::ostringstream s;
    s << "(";
    for (int k = 0; k < D; ++k) s << (k ? ", " : "") << a[k];
    return s.str() + ")";
}

template <int D>
bool near(const Vec<D>& a, const Vec<D>& b) {
    for (int k = 0; k < D; ++k)
        if (std::abs(a[k] - b[k]) > kTol) return false;
    return true;
}

/// The ghost rows of p are exactly the expected images, in any order; each one's source index, and the
/// fields it carries unchanged, match its source.
template <int D>
void expectGhosts(const Particles<D>& p, const GhostRefresh<D>& refresh, const std::vector<Image<D>>& expected) {
    ASSERT_EQ(p.n_ghost(), expected.size());
    const std::size_t n0 = p.n_owned();
    const auto src       = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, refresh.mirrorSources());
    ASSERT_EQ(src.extent(0), expected.size());
    const auto x    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.x);
    const auto v    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.v);
    const auto h    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.h);
    const auto m    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.mass);
    const auto pid  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.part_id);
    const auto gid  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
    const auto rho  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.rho);
    const auto eint = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.eint);
    const auto pr   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.p);
    const auto c    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.c);

    std::vector<bool> used(expected.size(), false);
    for (std::size_t g = 0; g < expected.size(); ++g) {
        const std::size_t slot = n0 + g;
        const int s            = src(g);
        ASSERT_GE(s, 0);
        ASSERT_LT(static_cast<std::size_t>(s), n0);
        Vec<D> gx, gv;
        for (int k = 0; k < D; ++k) {
            gx[k] = x(slot, k);
            gv[k] = v(slot, k);
        }
        bool found = false;
        for (std::size_t e = 0; e < expected.size() && !found; ++e) {
            if (used[e] || expected[e].source != s || !near<D>(expected[e].x, gx) || !near<D>(expected[e].v, gv))
                continue;
            used[e] = found = true;
        }
        EXPECT_TRUE(found) << "unexpected ghost from source " << s << " at " << show<D>(gx) << " with v "
                           << show<D>(gv);
        EXPECT_EQ(h(slot), h(s));
        EXPECT_EQ(m(slot), m(s));
        EXPECT_EQ(pid(slot), pid(s));
        EXPECT_EQ(gid(slot), gid(s));
        EXPECT_EQ(rho(slot), rho(s));
        EXPECT_EQ(eint(slot), eint(s));
        EXPECT_EQ(pr(slot), pr(s));
        EXPECT_EQ(c(slot), c(s));
    }
}

template <class T>
class MirrorGhosts : public testing::Test {};
using Dims =
    testing::Types<std::integral_constant<int, 1>, std::integral_constant<int, 2>, std::integral_constant<int, 3>>;
struct DimName {
    template <class T>
    static std::string GetName(int) {
        return "D" + std::to_string(T::value);
    }
};
TYPED_TEST_SUITE(MirrorGhosts, Dims, DimName);

// One plane x0 = 0 with outward normal −e0. κh_max = 2 × 0.1 = 0.2: Particle 0 (d = 0.1) and
// Particle 1 (d = 0.15, its own κh only 0.04) are within reach; Particle 2 (d = 0.5) is not.
TYPED_TEST(MirrorGhosts, OnePlaneReflectsPositionAndVelocityBySlipOrStick) {
    constexpr int D = TypeParam::value;
    for (const MirrorType type : {MirrorType::slip, MirrorType::stick}) {
        SCOPED_TRACE(type == MirrorType::slip ? "slip" : "stick");
        Particles<D> p = makeParticles<D>({{vec<D>({0.1, 0.3, 0.7}), vec<D>({1, 2, 3}), 0.1},
                                           {vec<D>({0.15, 0.4, 0.2}), vec<D>({-4, 5, -6}), 0.02},
                                           {vec<D>({0.5, 0.5, 0.5}), vec<D>({7, 8, 9}), 0.1}});
        GhostRefresh<D> refresh({{Vec<D>{}, axis<D>(0, -1), type}});
        refresh.haloPointOne(p, kKappa);
        EXPECT_EQ(p.n_owned(), 3u);
        if (type == MirrorType::slip)
            expectGhosts<D>(p, refresh,
                            {{0, vec<D>({-0.1, 0.3, 0.7}), vec<D>({-1, 2, 3})},
                             {1, vec<D>({-0.15, 0.4, 0.2}), vec<D>({4, 5, -6})}});
        else
            expectGhosts<D>(p, refresh,
                            {{0, vec<D>({-0.1, 0.3, 0.7}), vec<D>({-1, -2, -3})},
                             {1, vec<D>({-0.15, 0.4, 0.2}), vec<D>({4, -5, 6})}});
    }
}

TYPED_TEST(MirrorGhosts, ASecondRefreshReplacesTheGhosts) {
    constexpr int D = TypeParam::value;
    Particles<D> p  = makeParticles<D>({{vec<D>({0.1, 0.3, 0.7}), vec<D>({1, 2, 3}), 0.1}});
    GhostRefresh<D> refresh({{Vec<D>{}, axis<D>(0, -1), MirrorType::slip}});
    refresh.haloPointOne(p, kKappa);
    refresh.haloPointOne(p, kKappa);
    expectGhosts<D>(p, refresh, {{0, vec<D>({-0.1, 0.3, 0.7}), vec<D>({-1, 2, 3})}});

    Kokkos::deep_copy(Kokkos::subview(p.x, 0, 0), 0.9);  // moved away from the plane
    refresh.haloPointOne(p, kKappa);
    EXPECT_EQ(p.n_ghost(), 0u);
    EXPECT_EQ(refresh.mirrorSources().extent(0), 0u);
}

TYPED_TEST(MirrorGhosts, HaloPointTwoCopiesOmegaFromTheSource) {
    constexpr int D = TypeParam::value;
    Particles<D> p  = makeParticles<D>({{vec<D>({0.5, 0.5, 0.5}), vec<D>({0, 0, 0}), 0.1},
                                        {vec<D>({0.05, 0.5, 0.5}), vec<D>({0, 0, 0}), 0.1},
                                        {vec<D>({0.95, 0.5, 0.5}), vec<D>({0, 0, 0}), 0.1}});
    GhostRefresh<D> refresh(
        {{Vec<D>{}, axis<D>(0, -1), MirrorType::slip}, {axis<D>(0, 1), axis<D>(0, 1), MirrorType::stick}});
    refresh.haloPointOne(p, kKappa);
    ASSERT_EQ(p.n_ghost(), 2u);
    // Pass A finishes Ω on the Owned Particles after halo point 1.
    auto om = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.omega);
    om(0) = 0.5, om(1) = 0.75, om(2) = 1.25;
    Kokkos::deep_copy(Kokkos::subview(p.omega, std::make_pair(0, 3)), Kokkos::subview(om, std::make_pair(0, 3)));
    refresh.haloPointTwo(p);
    const auto src   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, refresh.mirrorSources());
    const auto after = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.omega);
    for (std::size_t g = 0; g < 2; ++g) EXPECT_EQ(after(3 + g), src(g) == 1 ? 0.75 : 1.25);
    EXPECT_NE(src(0), src(1));
}

// Two parallel planes 0.3 apart, both within reach of the Particle: one image each, never combined.
TEST(MirrorGhosts, ParallelPlanesAreNeverCombined) {
    Particles<1> p = makeParticles<1>({{{0.15}, {1.0}, 0.1}});
    GhostRefresh<1> refresh({{{0.0}, {-1.0}, MirrorType::slip}, {{0.3}, {1.0}, MirrorType::slip}});
    refresh.haloPointOne(p, kKappa);
    expectGhosts<1>(p, refresh, {{0, {-0.15}, {-1.0}}, {0, {0.45}, {-1.0}}});
}

// The plane x + y = 1 (point (0.5, 0.5), normal (1, 1)/√2): (0.3, 0.1) reflects to (0.9, 0.7) and
// slip turns v = (1, 2) into (−2, −1). κh_max = 0.5 > d = 0.6/√2.
TEST(MirrorGhosts, ObliquePlaneIn2DAnd3D) {
    const Real r = 1 / std::sqrt(2.0);
    {
        Particles<2> p = makeParticles<2>({{{0.3, 0.1}, {1, 2}, 0.25}});
        GhostRefresh<2> refresh({{{0.5, 0.5}, {r, r}, MirrorType::slip}});
        refresh.haloPointOne(p, kKappa);
        expectGhosts<2>(p, refresh, {{0, {0.9, 0.7}, {-2, -1}}});
    }
    {
        Particles<3> p = makeParticles<3>({{{0.3, 0.1, 0.4}, {1, 2, 3}, 0.25}});
        GhostRefresh<3> refresh({{{0.5, 0.5, 0.0}, {r, r, 0.0}, MirrorType::stick}});
        refresh.haloPointOne(p, kKappa);
        expectGhosts<3>(p, refresh, {{0, {0.9, 0.7, 0.4}, {-1, -2, -3}}});
    }
}

// Planes x = 0 (slip) and y = 0 (stick): the corner image is the two reflections in turn, so its
// velocity is stick(slip(v)) = −(−1, 2) = (1, −2). Particle 1 is near x = 0 only.
TEST(MirrorGhosts, Corner2DComposesMixedSlipAndStick) {
    Particles<2> p = makeParticles<2>({{{0.05, 0.1}, {1, 2}, 0.1}, {{0.05, 0.5}, {3, 4}, 0.1}});
    GhostRefresh<2> refresh({{{0, 0}, {-1, 0}, MirrorType::slip}, {{0, 0}, {0, -1}, MirrorType::stick}});
    refresh.haloPointOne(p, kKappa);
    expectGhosts<2>(p, refresh,
                    {{0, {-0.05, 0.1}, {-1, 2}},
                     {0, {0.05, -0.1}, {-1, -2}},
                     {0, {-0.05, -0.1}, {1, -2}},
                     {1, {-0.05, 0.5}, {-3, 4}}});
}

// The 2D corner rule: v_g = −v with slip on both planes, v_g = +v with stick on both.
TEST(MirrorGhosts, Corner2DFollowsThePointReflectionRule) {
    for (const MirrorType type : {MirrorType::slip, MirrorType::stick}) {
        Particles<2> p = makeParticles<2>({{{0.95, 0.9}, {1, 2}, 0.1}});
        GhostRefresh<2> refresh({{{1, 1}, {1, 0}, type}, {{1, 1}, {0, 1}, type}});
        refresh.haloPointOne(p, kKappa);
        const Real s    = type == MirrorType::slip ? -1 : 1;
        const Vec<2> vx = type == MirrorType::slip ? Vec<2>{-1, 2} : Vec<2>{-1, -2};
        const Vec<2> vy = type == MirrorType::slip ? Vec<2>{1, -2} : Vec<2>{-1, -2};
        expectGhosts<2>(p, refresh, {{0, {1.05, 0.9}, vx}, {0, {0.95, 1.1}, vy}, {0, {1.05, 1.1}, {s * 1, s * 2}}});
    }
}

// Three orthogonal planes through the origin: 3 face, 3 edge and 1 vertex image, each flipping the
// coordinates of its planes. Slip flips those velocity components; stick negates v once per plane.
TEST(MirrorGhosts, EdgesAndVertexIn3D) {
    for (const MirrorType type : {MirrorType::slip, MirrorType::stick}) {
        SCOPED_TRACE(type == MirrorType::slip ? "slip" : "stick");
        Particles<3> p = makeParticles<3>({{{0.05, 0.06, 0.07}, {1, 2, 3}, 0.1}});
        GhostRefresh<3> refresh(
            {{{0, 0, 0}, {-1, 0, 0}, type}, {{0, 0, 0}, {0, -1, 0}, type}, {{0, 0, 0}, {0, 0, -1}, type}});
        refresh.haloPointOne(p, kKappa);
        const bool slip = type == MirrorType::slip;
        // clang-format off
        expectGhosts<3>(p, refresh, {
            {0, {-0.05,  0.06,  0.07}, slip ? Vec<3>{-1,  2,  3} : Vec<3>{-1, -2, -3}},
            {0, { 0.05, -0.06,  0.07}, slip ? Vec<3>{ 1, -2,  3} : Vec<3>{-1, -2, -3}},
            {0, { 0.05,  0.06, -0.07}, slip ? Vec<3>{ 1,  2, -3} : Vec<3>{-1, -2, -3}},
            {0, {-0.05, -0.06,  0.07}, slip ? Vec<3>{-1, -2,  3} : Vec<3>{ 1,  2,  3}},
            {0, {-0.05,  0.06, -0.07}, slip ? Vec<3>{-1,  2, -3} : Vec<3>{ 1,  2,  3}},
            {0, { 0.05, -0.06, -0.07}, slip ? Vec<3>{ 1, -2, -3} : Vec<3>{ 1,  2,  3}},
            {0, {-0.05, -0.06, -0.07}, slip ? Vec<3>{-1, -2, -3} : Vec<3>{-1, -2, -3}}});
        // clang-format on
    }
}

TEST(MirrorGhosts, HaloPointTwoRefusesAStoreChangedSinceHaloPointOne) {
    Particles<1> p = makeParticles<1>({{{0.05}, {1.0}, 0.1}});
    GhostRefresh<1> refresh({{{0.0}, {-1.0}, MirrorType::slip}});
    refresh.haloPointOne(p, kKappa);
    p.setCounts(p.n_owned(), 0);
    EXPECT_THROW(refresh.haloPointTwo(p), std::logic_error);
}

TEST(MirrorGhosts, PlanesNeitherOrthogonalNorParallelAreRejected) {
    const Real r = 1 / std::sqrt(2.0);
    EXPECT_THROW(GhostRefresh<2>({{{0, 0}, {-1, 0}, MirrorType::slip}, {{0, 0}, {-r, -r}, MirrorType::slip}}),
                 std::invalid_argument);
    EXPECT_THROW(GhostRefresh<2>({{{0, 0}, {-2, 0}, MirrorType::slip}}), std::invalid_argument);  // not unit
}

// A moving stick wall: its ghost's velocity is 2v_w − v, a no-slip wall moving at v_w.
// Plane y = 1 moves at (0.5, 0); the parallel wall y = 0 is fixed (v' = −v).
TEST(MirrorGhosts, AMovingStickWallGivesTwiceItsVelocityMinusV) {
    Particles<2> p = makeParticles<2>({{{0.3, 0.95}, {1, 2}, 0.1}, {{0.6, 0.05}, {3, 4}, 0.1}});
    MirrorPlane<2> top{{0, 1}, {0, 1}, MirrorType::stick};
    top.velocity = {0.5, 0};
    GhostRefresh<2> refresh({top, {{0, 0}, {0, -1}, MirrorType::stick}});
    refresh.haloPointOne(p, kKappa);
    expectGhosts<2>(p, refresh, {{0, {0.3, 1.05}, {0, -2}}, {1, {0.6, -0.05}, {-3, -4}}});
}

// The edge of a moving wall z = 0, v_w = (0.5, 0, 0), and a slip plane y = 0 whose normal is
// orthogonal to v_w: the two rules commute, slip(moving(v)) = moving(slip(v)) = (0, 2, −3).
TEST(MirrorGhosts, AMovingWallMeetsASlipPlaneAlongItsVelocity) {
    Particles<3> p = makeParticles<3>({{{0.5, 0.05, 0.05}, {1, 2, 3}, 0.1}});
    MirrorPlane<3> floor{{0, 0, 0}, {0, 0, -1}, MirrorType::stick};
    floor.velocity = {0.5, 0, 0};
    GhostRefresh<3> refresh({floor, {{0, 0, 0}, {0, -1, 0}, MirrorType::slip}});
    refresh.haloPointOne(p, kKappa);
    expectGhosts<3>(p, refresh,
                    {{0, {0.5, 0.05, -0.05}, {0, -2, -3}},
                     {0, {0.5, -0.05, 0.05}, {1, -2, 3}},
                     {0, {0.5, -0.05, -0.05}, {0, 2, -3}}});
}

// Where the image would depend on the order of the reflections, or the wall would leave the domain,
// the planes are refused: a wall velocity with a normal component, a slip plane's own velocity, a
// moving wall meeting a stick plane, and one meeting a slip plane its velocity crosses.
TEST(MirrorGhosts, MovingWallsThatDoNotCommuteAreRejected) {
    MirrorPlane<2> wall{{0, 0}, {0, -1}, MirrorType::stick};
    wall.velocity = {0.5, 0.1};
    EXPECT_THROW(GhostRefresh<2>({wall}), std::invalid_argument);
    wall.velocity = {0.5, 0};
    MirrorPlane<2> slip_wall{{0, 0}, {0, -1}, MirrorType::slip};
    slip_wall.velocity = {0.5, 0};
    EXPECT_THROW(GhostRefresh<2>({slip_wall}), std::invalid_argument);
    EXPECT_THROW(GhostRefresh<2>({wall, {{0, 0}, {-1, 0}, MirrorType::stick}}), std::invalid_argument);
    EXPECT_THROW(GhostRefresh<2>({wall, {{0, 0}, {-1, 0}, MirrorType::slip}}), std::invalid_argument);
    EXPECT_NO_THROW(GhostRefresh<2>({wall, {{0, 1}, {0, 1}, MirrorType::stick}}));  // parallel: never combined
}

ParticleOptions solidOptions() {
    ParticleOptions o;
    o.gradient_group       = true;
    o.evolved_stress_group = true;
    o.n_hist_max           = 2;
    return o;
}

/// s, history and ∇v of Particle 0 set by hand; returns the ghost's s, history and ∇v after both halo points.
template <int D>
struct SolidGhost {
    std::vector<Real> s, history, grad_v;
};

template <int D>
SolidGhost<D> solidGhost(const Vec<D>& x, const MirrorPlane<D>& plane, const std::vector<Real>& s,
                         const std::vector<Real>& grad_v) {
    Particles<D> p = makeParticles<D>({{x, Vec<D>{}, 0.1}}, solidOptions());
    {
        auto hs = Kokkos::create_mirror_view(p.s);
        auto hh = Kokkos::create_mirror_view(p.history);
        for (std::size_t k = 0; k < s.size(); ++k) hs(0, k) = s[k];
        hh(0, 0) = 7, hh(0, 1) = 8;
        Kokkos::deep_copy(p.s, hs);
        Kokkos::deep_copy(p.history, hh);
    }
    GhostRefresh<D> refresh({plane});
    refresh.haloPointOne(p, kKappa);
    {
        // ∇v is finished by pass A, after halo point 1.
        auto hg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.grad_v);
        for (int a = 0; a < D; ++a)
            for (int b = 0; b < D; ++b) hg(0, a, b) = grad_v[a * D + b];
        Kokkos::deep_copy(p.grad_v, hg);
    }
    refresh.haloPointTwo(p);
    EXPECT_EQ(p.n_ghost(), 1u);
    const auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.s);
    const auto hh = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.history);
    const auto hg = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.grad_v);
    SolidGhost<D> out;
    for (std::size_t k = 0; k < s.size(); ++k) out.s.push_back(hs(1, k));
    out.history = {hh(1, 0), hh(1, 1)};
    for (int a = 0; a < D; ++a)
        for (int b = 0; b < D; ++b) out.grad_v.push_back(hg(1, a, b));
    return out;
}

// Plane x = 0, R = diag(−1, 1): s' = R s R flips xy for slip and stick alike; ∇v follows the velocity
// rule, R ∇v R for slip and −∇v R for stick; history is copied.
TEST(MirrorGhosts, StressAndVelocityGradientReflect2D) {
    const std::vector<Real> s = {1, 2, 3}, g = {1, 2, 3, 4};
    const auto slip  = solidGhost<2>({0.05, 0.5}, {{0, 0}, {-1, 0}, MirrorType::slip}, s, g);
    const auto stick = solidGhost<2>({0.05, 0.5}, {{0, 0}, {-1, 0}, MirrorType::stick}, s, g);
    EXPECT_EQ(slip.s, (std::vector<Real>{1, 2, -3}));
    EXPECT_EQ(stick.s, (std::vector<Real>{1, 2, -3}));
    EXPECT_EQ(slip.history, (std::vector<Real>{7, 8}));
    EXPECT_EQ(slip.grad_v, (std::vector<Real>{1, -2, -3, 4}));
    EXPECT_EQ(stick.grad_v, (std::vector<Real>{1, -2, 3, -4}));
}

// Plane z = 0, R = diag(1, 1, −1): s = (xx, yy, zz, xy, xz, yz) flips xz and yz; R ∇v R flips the
// entries with exactly one z index; −∇v R negates columns x and y.
TEST(MirrorGhosts, StressAndVelocityGradientReflect3D) {
    const std::vector<Real> s = {1, 2, 3, 4, 5, 6}, g = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const auto slip  = solidGhost<3>({0.5, 0.5, 0.05}, {{0, 0, 0}, {0, 0, -1}, MirrorType::slip}, s, g);
    const auto stick = solidGhost<3>({0.5, 0.5, 0.05}, {{0, 0, 0}, {0, 0, -1}, MirrorType::stick}, s, g);
    EXPECT_EQ(slip.s, (std::vector<Real>{1, 2, 3, 4, -5, -6}));
    EXPECT_EQ(stick.s, (std::vector<Real>{1, 2, 3, 4, -5, -6}));
    EXPECT_EQ(slip.grad_v, (std::vector<Real>{1, 2, -3, 4, 5, -6, -7, -8, 9}));
    EXPECT_EQ(stick.grad_v, (std::vector<Real>{-1, -2, 3, -4, -5, 6, -7, -8, 9}));
}

}  // namespace
