// The MPI halo behind the ghost-refresh seam, run on 1, 2 and 4 ranks. Every
// rank generates the same Particle cloud and keeps the Particles it owns; the expected ghost and pair
// sets come from a brute force over the whole cloud and its mirror images, gathered on every rank:
//
//  - the MPI ghosts are exactly the remote Particles that are symmetric neighbours of an Owned one,
//    each once, carrying its halo-point-1 fields;
//  - every Owned Particle's pairs (MPI ghosts, mirror ghosts of Owned and MPI ghosts, corner images)
//    are those of the brute force;
//  - halo point 2 brings Ω to every ghost, MPI and mirror alike;
//  - with periodic axes, the same holds with the periodic images in the brute force: the
//    MPI halo brings the remote Particles the images need, on any rank count.
#include <gtest/gtest.h>
#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <set>
#include <tuple>
#include <vector>

#include "ghosts/ghost_refresh.hpp"
#include "neighbour_search/bvh_search.hpp"
#include "particles/particles.hpp"

namespace {

using sphiros::BVHSearch;
using sphiros::GhostRefresh;
using sphiros::MirrorPlane;
using sphiros::MirrorType;
using sphiros::Particles;
using sphiros::PeriodicAxis;
using sphiros::Real;
using sphiros::Vec;

constexpr Real kKappa = 3.0;
constexpr int kNx = 14, kNy = 10;

int rank() {
    int r = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &r);
    return r;
}
int ranks() {
    int n = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &n);
    return n;
}

/// The whole cloud: a jittered 14 × 10 lattice on [0, 1.4] × [0, 1] with smoothing lengths varying by
/// a factor of three, so the symmetric criterion d < max(κh_i, κh_j) matters.
struct Seed {
    std::int64_t gid;
    Vec<2> x, v;
    Real h;
};
std::vector<Seed> cloud() {
    std::vector<Seed> s;
    for (int i = 0; i < kNx; ++i)
        for (int j = 0; j < kNy; ++j) {
            const std::int64_t g = static_cast<std::int64_t>(s.size());
            const Real jx = 0.03 * std::sin(1.7 * g), jy = 0.03 * std::cos(2.3 * g);
            s.push_back({g, Vec<2>{0.05 + 0.1 * i + jx, 0.05 + 0.1 * j + jy},
                         Vec<2>{std::sin(g * 1.0), std::cos(g * 0.5)}, 0.025 + 0.025 * (1 + std::sin(0.9 * g))});
        }
    return s;
}
Real rhoOf(std::int64_t g) { return 1.0 + 0.01 * g; }
Real uOf(std::int64_t g) { return 2.0 + 0.001 * g; }
Real omegaOf(std::int64_t g) { return 100.0 + g; }

/// The boundaries of a case: none; walls at x = 0 (slip) and y = 0 (stick), with face and corner
/// images; periodic in x on [0, 1.4] with the stick wall y = 0; periodic in x and y on [0, 1.4] × [0, 1].
enum Boundaries { kNone, kWalls, kPeriodicX, kPeriodicXY };
std::vector<MirrorPlane<2>> planes(Boundaries b) {
    const MirrorPlane<2> slip_x{Vec<2>{0.0, 0.0}, Vec<2>{-1.0, 0.0}, MirrorType::slip};
    const MirrorPlane<2> stick_y{Vec<2>{0.0, 0.0}, Vec<2>{0.0, -1.0}, MirrorType::stick};
    if (b == kWalls) return {slip_x, stick_y};
    if (b == kPeriodicX) return {stick_y};
    return {};
}
std::vector<PeriodicAxis> periodic(Boundaries b) {
    if (b == kPeriodicX) return {{0, 0.0, 1.4}};
    if (b == kPeriodicXY) return {{0, 0.0, 1.4}, {1, 0.0, 1.0}};
    return {};
}
GhostRefresh<2> refresh(Boundaries b) { return GhostRefresh<2>(planes(b), periodic(b), MPI_COMM_WORLD); }

/// Owned Particles of this rank: the seeds `owner` assigns to it.
Particles<2> ownedParticles(const std::vector<Seed>& seeds, const std::function<int(const Seed&)>& owner,
                            sphiros::ParticleOptions options = {}) {
    std::vector<Seed> mine;
    for (const Seed& s : seeds)
        if (owner(s) == rank()) mine.push_back(s);
    const std::size_t n = mine.size();
    Particles<2> p(n, options);
    p.setCounts(n, 0);
    auto x = Kokkos::create_mirror_view(p.x), v = Kokkos::create_mirror_view(p.v);
    auto h = Kokkos::create_mirror_view(p.h), rho = Kokkos::create_mirror_view(p.rho),
         eint = Kokkos::create_mirror_view(p.eint);
    auto m = Kokkos::create_mirror_view(p.mass), pr = Kokkos::create_mirror_view(p.p),
         c    = Kokkos::create_mirror_view(p.c);
    auto gid  = Kokkos::create_mirror_view(p.global_id);
    auto part = Kokkos::create_mirror_view(p.part_id);
    for (std::size_t k = 0; k < n; ++k) {
        const Seed& s = mine[k];
        for (int a = 0; a < 2; ++a) {
            x(k, a) = s.x[a];
            v(k, a) = s.v[a];
        }
        h(k)    = s.h;
        rho(k)  = rhoOf(s.gid);
        eint(k) = uOf(s.gid);
        m(k)    = 0.01 + 1e-4 * s.gid;
        pr(k)   = 3.0 * s.gid;
        c(k)    = 0.5 * s.gid;
        gid(k)  = s.gid;
        part(k) = static_cast<int>(s.gid % 3);
    }
    Kokkos::deep_copy(p.x, x);
    Kokkos::deep_copy(p.v, v);
    Kokkos::deep_copy(p.h, h);
    Kokkos::deep_copy(p.rho, rho);
    Kokkos::deep_copy(p.eint, eint);
    Kokkos::deep_copy(p.mass, m);
    Kokkos::deep_copy(p.p, pr);
    Kokkos::deep_copy(p.c, c);
    Kokkos::deep_copy(p.global_id, gid);
    Kokkos::deep_copy(p.part_id, part);
    return p;
}

bool symmetric(const Vec<2>& a, Real ha, const Vec<2>& b, Real hb) {
    const Real dx = a[0] - b[0], dy = a[1] - b[1];
    const Real r = kKappa * std::max(ha, hb);
    return dx * dx + dy * dy < r * r;
}

/// The cloud and every image, each tagged with its source gid: in the walls (x → −x, y → −y, both); by
/// the periodic shifts; and the shifted images reflected in the wall y = 0.
std::vector<Seed> cloudWithImages(const std::vector<Seed>& seeds, Boundaries b) {
    std::vector<Seed> all = seeds;
    for (const Seed& s : seeds) {
        if (b == kWalls) {
            all.push_back({s.gid, Vec<2>{-s.x[0], s.x[1]}, s.v, s.h});
            all.push_back({s.gid, Vec<2>{s.x[0], -s.x[1]}, s.v, s.h});
            all.push_back({s.gid, Vec<2>{-s.x[0], -s.x[1]}, s.v, s.h});
        } else if (b == kPeriodicX) {
            for (const Real dx : {-1.4, 0.0, 1.4}) {
                if (dx != 0) all.push_back({s.gid, Vec<2>{s.x[0] + dx, s.x[1]}, s.v, s.h});
                all.push_back({s.gid, Vec<2>{s.x[0] + dx, -s.x[1]}, s.v, s.h});
            }
        } else if (b == kPeriodicXY) {
            for (const Real dx : {-1.4, 0.0, 1.4})
                for (const Real dy : {-1.0, 0.0, 1.0})
                    if (dx != 0 || dy != 0) all.push_back({s.gid, Vec<2>{s.x[0] + dx, s.x[1] + dy}, s.v, s.h});
        }
    }
    return all;
}

using Pair = std::tuple<std::int64_t, std::int64_t, long long, long long>;  // gid_i, gid_j, x_j, y_j (1e-9)
long long grid(Real x) { return std::llround(x * 1e9); }

std::multiset<Pair> bruteForcePairs(const std::vector<Seed>& seeds, const std::vector<Seed>& all,
                                    const std::function<int(const Seed&)>& owner) {
    std::multiset<Pair> pairs;
    for (const Seed& i : seeds) {
        if (owner(i) != rank()) continue;
        for (const Seed& j : all)
            if (symmetric(i.x, i.h, j.x, j.h)) pairs.insert({i.gid, j.gid, grid(j.x[0]), grid(j.x[1])});
    }
    return pairs;
}

std::multiset<Pair> searchPairs(const Particles<2>& p) {
    BVHSearch<2> search;
    search.build(p, kKappa);
    Kokkos::View<int> count("count");
    const std::size_t cap = p.n_owned() * p.size() + 1;
    Kokkos::View<int* [2]> found("found", cap);
    search.forEachPair(KOKKOS_LAMBDA(const int i, const int j, const Vec<2>&, const Real) {
        const int slot = Kokkos::atomic_fetch_add(&count(), 1);
        found(slot, 0) = i;
        found(slot, 1) = j;
    });
    const auto n   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, count);
    const auto f   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, found);
    const auto x   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.x);
    const auto gid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
    std::multiset<Pair> pairs;
    for (int k = 0; k < n(); ++k) {
        const int i = f(k, 0), j = f(k, 1);
        pairs.insert({gid(i), gid(j), grid(x(j, 0)), grid(x(j, 1))});
    }
    return pairs;
}

struct Ownership {
    const char* name;
    std::function<int(const Seed&)> owner;
};

class MPIHalo : public ::testing::TestWithParam<std::tuple<int, Boundaries>> {
   protected:
    Ownership ownership() const {
        const int n = ranks();
        if (std::get<0>(GetParam()) == 0)  // slabs in x, as a space-filling-curve split would give
            return {"slabs", [n](const Seed& s) { return std::min(n - 1, static_cast<int>(s.x[0] / 1.4 * n)); }};
        return {"scattered", [n](const Seed& s) { return static_cast<int>((s.gid * 7) % n); }};
    }
    Boundaries boundaries() const { return std::get<1>(GetParam()); }
};

TEST_P(MPIHalo, TheMPIGhostsAreExactlyTheRemoteNeighboursWithTheirFields) {
    const std::vector<Seed> seeds = cloud();
    const auto owner              = ownership().owner;
    Particles<2> p                = ownedParticles(seeds, owner);
    GhostRefresh<2> ghosts        = refresh(boundaries());
    ghosts.haloPointOne(p, kKappa);

    // The remote Particles with an image (or themselves) a symmetric neighbour of an Owned one.
    std::set<std::int64_t> expected;
    const std::vector<Seed> all = cloudWithImages(seeds, boundaries());
    for (const Seed& i : seeds)
        if (owner(i) == rank())
            for (const Seed& j : all)
                if (owner(seeds[j.gid]) != rank() && symmetric(i.x, i.h, j.x, j.h)) expected.insert(j.gid);

    const std::size_t n_mpi = ghosts.mpiGhostCount();
    const auto gid          = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
    const auto x            = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.x);
    const auto v            = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.v);
    const auto h            = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.h);
    const auto rho          = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.rho);
    const auto eint         = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.eint);
    const auto m            = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.mass);
    const auto pr           = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.p);
    const auto c            = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.c);
    const auto pid          = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.part_id);
    std::set<std::int64_t> got;
    for (std::size_t g = p.n_owned(); g < p.n_owned() + n_mpi; ++g) {
        EXPECT_TRUE(got.insert(gid(g)).second) << "gid " << gid(g) << " is an MPI ghost twice";
        const Seed& s = seeds[gid(g)];
        EXPECT_NE(owner(s), rank());
        EXPECT_EQ(x(g, 0), s.x[0]);
        EXPECT_EQ(x(g, 1), s.x[1]);
        EXPECT_EQ(v(g, 0), s.v[0]);
        EXPECT_EQ(v(g, 1), s.v[1]);
        EXPECT_EQ(h(g), s.h);
        EXPECT_EQ(rho(g), rhoOf(s.gid));
        EXPECT_EQ(eint(g), uOf(s.gid));
        EXPECT_EQ(m(g), 0.01 + 1e-4 * s.gid);
        EXPECT_EQ(pr(g), 3.0 * s.gid);
        EXPECT_EQ(c(g), 0.5 * s.gid);
        EXPECT_EQ(pid(g), static_cast<int>(s.gid % 3));
    }
    EXPECT_EQ(got, expected) << ownership().name << " on rank " << rank();
    if (ranks() > 1) {
        int any = !expected.empty();
        MPI_Allreduce(MPI_IN_PLACE, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        EXPECT_EQ(any, 1) << "the cloud should give some rank remote neighbours";
    }
}

TEST_P(MPIHalo, EveryOwnedParticleHasTheBruteForcePairs) {
    const std::vector<Seed> seeds = cloud();
    const auto owner              = ownership().owner;
    Particles<2> p                = ownedParticles(seeds, owner);
    GhostRefresh<2> ghosts        = refresh(boundaries());
    ghosts.haloPointOne(p, kKappa);
    const std::multiset<Pair> got      = searchPairs(p);
    const std::multiset<Pair> expected = bruteForcePairs(seeds, cloudWithImages(seeds, boundaries()), owner);
    EXPECT_EQ(got.size(), expected.size());
    EXPECT_TRUE(got == expected) << ownership().name << " on rank " << rank();
}

TEST_P(MPIHalo, HaloPointTwoBringsOmegaToEveryGhost) {
    const std::vector<Seed> seeds = cloud();
    Particles<2> p                = ownedParticles(seeds, ownership().owner);
    GhostRefresh<2> ghosts        = refresh(boundaries());
    ghosts.haloPointOne(p, kKappa);
    {
        auto omega     = Kokkos::create_mirror_view(p.omega);
        const auto gid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
        for (std::size_t i = 0; i < p.size(); ++i) omega(i) = i < p.n_owned() ? omegaOf(gid(i)) : -1.0;
        Kokkos::deep_copy(p.omega, omega);
    }
    ghosts.haloPointTwo(p);
    const auto omega = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.omega);
    const auto gid   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
    for (std::size_t g = p.n_owned(); g < p.size(); ++g) EXPECT_EQ(omega(g), omegaOf(gid(g))) << "ghost slot " << g;
}

TEST_P(MPIHalo, ARepeatedRefreshGivesTheSameGhosts) {
    // Halo point 1 rebuilds from scratch: a second call must not keep or duplicate the first's ghosts.
    const std::vector<Seed> seeds = cloud();
    Particles<2> p                = ownedParticles(seeds, ownership().owner);
    GhostRefresh<2> ghosts        = refresh(boundaries());
    ghosts.haloPointOne(p, kKappa);
    const std::size_t first         = p.n_ghost();
    const std::multiset<Pair> pairs = searchPairs(p);
    ghosts.haloPointOne(p, kKappa);
    EXPECT_EQ(p.n_ghost(), first);
    EXPECT_TRUE(searchPairs(p) == pairs);
}

TEST_P(MPIHalo, EveryFieldShapeTravels) {
    // The optional groups: s (symmetric tensor) and history (n_hist_max columns, here 3, then none) at
    // halo point 1, ∇v (a D × D tensor) at halo point 2.
    for (const int n_hist : {3, 0}) {
        sphiros::ParticleOptions options;
        options.gradient_group        = true;
        options.evolved_stress_group  = true;
        options.n_hist_max            = n_hist;
        const std::vector<Seed> seeds = cloud();
        Particles<2> p                = ownedParticles(seeds, ownership().owner, options);
        const auto tag                = [](std::int64_t g, int a) { return 10.0 * g + a; };
        {
            auto s         = Kokkos::create_mirror_view(p.s);
            auto hist      = Kokkos::create_mirror_view(p.history);
            const auto gid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
            for (std::size_t i = 0; i < p.n_owned(); ++i) {
                for (int a = 0; a < 3; ++a) s(i, a) = tag(gid(i), a);
                for (int a = 0; a < n_hist; ++a) hist(i, a) = tag(gid(i), 5 + a);
            }
            Kokkos::deep_copy(p.s, s);
            Kokkos::deep_copy(p.history, hist);
        }
        GhostRefresh<2> ghosts({}, MPI_COMM_WORLD);  // MPI ghosts only: mirror images reflect s and ∇v
        ghosts.haloPointOne(p, kKappa);
        {
            auto grad      = Kokkos::create_mirror_view(p.grad_v);
            const auto gid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
            for (std::size_t i = 0; i < p.n_owned(); ++i)
                for (int a = 0; a < 2; ++a)
                    for (int b = 0; b < 2; ++b) grad(i, a, b) = tag(gid(i), 20 + 2 * a + b);
            Kokkos::deep_copy(p.grad_v, grad);
        }
        ghosts.haloPointTwo(p);
        const auto s    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.s);
        const auto hist = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.history);
        const auto grad = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.grad_v);
        const auto gid  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
        const auto rho  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.rho);
        EXPECT_EQ(p.n_ghost() > 0, ranks() > 1);
        for (std::size_t g = p.n_owned(); g < p.size(); ++g) {
            EXPECT_EQ(rho(g), rhoOf(gid(g)));
            for (int a = 0; a < 3; ++a) EXPECT_EQ(s(g, a), tag(gid(g), a));
            for (int a = 0; a < n_hist; ++a) EXPECT_EQ(hist(g, a), tag(gid(g), 5 + a));
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b) EXPECT_EQ(grad(g, a, b), tag(gid(g), 20 + 2 * a + b)) << a << b;
        }
    }
}

std::string caseName(const ::testing::TestParamInfo<std::tuple<int, Boundaries>>& info) {
    static const char* const kNames[] = {"", "WithWalls", "PeriodicXWithAWall", "PeriodicXY"};
    return std::string(std::get<0>(info.param) == 0 ? "Slabs" : "Scattered") + kNames[std::get<1>(info.param)];
}
INSTANTIATE_TEST_SUITE_P(Ownerships, MPIHalo,
                         ::testing::Combine(::testing::Values(0, 1),
                                            ::testing::Values(kNone, kWalls, kPeriodicX, kPeriodicXY)),
                         caseName);

}  // namespace
