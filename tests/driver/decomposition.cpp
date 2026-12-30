// The one-time partition, on 1, 2, 3 and 4 ranks: rank 0 holds
// every Particle (a cold start) or every rank holds some (a restart); afterwards each rank holds one
// block of a space-filling-curve order, the block sizes differ by at most one, every Particle is on
// exactly one rank, and every field arrives with its Particle.
#include <gtest/gtest.h>
#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <numeric>
#include <vector>

#include "driver/decomposition.hpp"
#include "particles/particles.hpp"

namespace {

using sphiros::Particles;
using sphiros::Real;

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

/// A field value that names its Particle and field.
Real value(std::int64_t gid, int field) { return 1000.0 * field + 0.5 * gid; }

/// Rank 0: n Particles, shuffled so that store order is not space order; gid k at position x_k.
template <int D>
Particles<D> rootParticles(std::size_t n, const std::function<sphiros::Vec<D>(std::int64_t)>& position,
                           sphiros::ParticleOptions options = {}) {
    if (rank() != 0) return Particles<D>(0, options);
    Particles<D> p(n, options);
    p.setCounts(n, 0);
    auto x = Kokkos::create_mirror_view(p.x), v = Kokkos::create_mirror_view(p.v);
    auto rho = Kokkos::create_mirror_view(p.rho), eint = Kokkos::create_mirror_view(p.eint);
    auto m = Kokkos::create_mirror_view(p.mass), rho_half = Kokkos::create_mirror_view(p.rho_half);
    auto gid  = Kokkos::create_mirror_view(p.global_id);
    auto part = Kokkos::create_mirror_view(p.part_id);
    for (std::size_t k = 0; k < n; ++k) {
        const std::int64_t g = static_cast<std::int64_t>((k * 37) % n);  // 37 is coprime with the sizes used
        const auto xg        = position(g);
        for (int a = 0; a < D; ++a) {
            x(k, a) = xg[a];
            v(k, a) = value(g, 1 + a);
        }
        rho(k)      = value(g, 5);
        eint(k)     = value(g, 6);
        m(k)        = value(g, 7);
        rho_half(k) = value(g, 8);
        gid(k)      = g;
        part(k)     = static_cast<int>(g % 4);
    }
    Kokkos::deep_copy(p.x, x);
    Kokkos::deep_copy(p.v, v);
    Kokkos::deep_copy(p.rho, rho);
    Kokkos::deep_copy(p.eint, eint);
    Kokkos::deep_copy(p.mass, m);
    Kokkos::deep_copy(p.rho_half, rho_half);
    Kokkos::deep_copy(p.global_id, gid);
    Kokkos::deep_copy(p.part_id, part);
    return p;
}

template <int D>
void expectFieldsFollowTheirParticles(const Particles<D>& p,
                                      const std::function<sphiros::Vec<D>(std::int64_t)>& position) {
    const auto x        = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.x);
    const auto v        = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.v);
    const auto rho      = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.rho);
    const auto eint     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.eint);
    const auto m        = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.mass);
    const auto rho_half = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.rho_half);
    const auto gid      = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
    const auto part     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.part_id);
    for (std::size_t k = 0; k < p.n_owned(); ++k) {
        const std::int64_t g = gid(k);
        const auto xg        = position(g);
        for (int a = 0; a < D; ++a) {
            EXPECT_EQ(x(k, a), xg[a]);
            EXPECT_EQ(v(k, a), value(g, 1 + a));
        }
        EXPECT_EQ(rho(k), value(g, 5));
        EXPECT_EQ(eint(k), value(g, 6));
        EXPECT_EQ(m(k), value(g, 7));
        EXPECT_EQ(rho_half(k), value(g, 8));
        EXPECT_EQ(part(k), static_cast<int>(g % 4));
    }
}

/// Every rank's global ids, in rank order then store order, gathered on every rank.
template <int D>
std::vector<std::int64_t> allGlobalIds(const Particles<D>& p) {
    const auto gid = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
    std::vector<std::int64_t> mine(gid.data(), gid.data() + p.n_owned());
    int n = static_cast<int>(mine.size());
    std::vector<int> counts(ranks()), offsets(ranks() + 1, 0);
    MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
    std::partial_sum(counts.begin(), counts.end(), offsets.begin() + 1);
    std::vector<std::int64_t> all(offsets.back());
    MPI_Allgatherv(mine.data(), n, MPI_INT64_T, all.data(), counts.data(), offsets.data(), MPI_INT64_T, MPI_COMM_WORLD);
    return all;
}

TEST(Decomposition, EqualBlocksHoldEveryParticleOnceWithItsFields) {
    const std::size_t n = 101;  // not a multiple of 2, 3 or 4
    const auto position = [](std::int64_t g) {
        return sphiros::Vec<2>{std::fmod(0.37 * g, 1.0), std::fmod(0.61 * g, 1.0)};
    };
    Particles<2> p = rootParticles<2>(n, position);
    sphiros::partition(p, MPI_COMM_WORLD);

    EXPECT_EQ(p.n_ghost(), 0u);
    const std::size_t base = n / ranks();
    EXPECT_GE(p.n_owned(), base);
    EXPECT_LE(p.n_owned(), base + 1);
    std::vector<std::int64_t> all = allGlobalIds(p);
    std::sort(all.begin(), all.end());
    std::vector<std::int64_t> expected(n);
    std::iota(expected.begin(), expected.end(), 0);
    EXPECT_EQ(all, expected);
    expectFieldsFollowTheirParticles<2>(p, position);
}

TEST(Decomposition, In1DEachRankHoldsAnIntervalInRankOrder) {
    // The space-filling curve in 1D is the x order: rank r's Particles all lie left of rank r + 1's.
    const std::size_t n = 64;
    const auto position = [](std::int64_t g) { return sphiros::Vec<1>{std::sin(0.1 * g) + 0.002 * g}; };
    Particles<1> p      = rootParticles<1>(n, position);
    sphiros::partition(p, MPI_COMM_WORLD);
    const auto x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.x);
    Real lo = INFINITY, hi = -INFINITY;
    for (std::size_t k = 0; k < p.n_owned(); ++k) {
        lo = std::min(lo, x(k, 0));
        hi = std::max(hi, x(k, 0));
    }
    std::vector<Real> los(ranks()), his(ranks());
    MPI_Allgather(&lo, 1, MPI_DOUBLE, los.data(), 1, MPI_DOUBLE, MPI_COMM_WORLD);
    MPI_Allgather(&hi, 1, MPI_DOUBLE, his.data(), 1, MPI_DOUBLE, MPI_COMM_WORLD);
    for (int r = 0; r + 1 < ranks(); ++r) EXPECT_LT(his[r], los[r + 1]) << "ranks " << r << " and " << r + 1;
    expectFieldsFollowTheirParticles<1>(p, position);
}

TEST(Decomposition, In2DTheBlocksAreCompact) {
    // A 16 × 16 lattice on 4 ranks: Morton blocks are the four 8 × 8 quadrants, whose bounding boxes are
    // a quarter of the domain each. (A row-major split would give strips spanning the whole width.)
    if (ranks() != 4) GTEST_SKIP() << "needs 4 ranks";
    const auto position = [](std::int64_t g) { return sphiros::Vec<2>{(g % 16) + 0.5, (g / 16) + 0.5}; };
    Particles<2> p      = rootParticles<2>(256, position);
    sphiros::partition(p, MPI_COMM_WORLD);
    const auto x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.x);
    Real lo[2] = {INFINITY, INFINITY}, hi[2] = {-INFINITY, -INFINITY};
    for (std::size_t k = 0; k < p.n_owned(); ++k)
        for (int a = 0; a < 2; ++a) {
            lo[a] = std::min(lo[a], x(k, a));
            hi[a] = std::max(hi[a], x(k, a));
        }
    EXPECT_EQ(p.n_owned(), 64u);
    EXPECT_DOUBLE_EQ(hi[0] - lo[0], 7.0);
    EXPECT_DOUBLE_EQ(hi[1] - lo[1], 7.0);
}

TEST(Decomposition, OptionalGroupsTravelToo) {
    sphiros::ParticleOptions options;
    options.gradient_group = true;
    const std::size_t n    = 30;
    const auto position    = [](std::int64_t g) { return sphiros::Vec<1>{0.1 * g}; };
    Particles<1> p         = rootParticles<1>(n, position, options);
    if (rank() == 0) {
        auto grad = Kokkos::create_mirror_view(p.grad_v);
        auto gid  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
        for (std::size_t k = 0; k < n; ++k) grad(k, 0, 0) = value(gid(k), 9);
        Kokkos::deep_copy(p.grad_v, grad);
    }
    sphiros::partition(p, MPI_COMM_WORLD);
    const auto grad = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.grad_v);
    const auto gid  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
    for (std::size_t k = 0; k < p.n_owned(); ++k) EXPECT_EQ(grad(k, 0, 0), value(gid(k), 9));
}

/// The Particles rootParticles would put on rank 0, spread instead over the ranks: rank r keeps the
/// r-th of P interleaved shares (k mod P == r), so no rank's share is spatially contiguous.
template <int D>
Particles<D> spreadParticles(std::size_t n, const std::function<sphiros::Vec<D>(std::int64_t)>& position) {
    Particles<D> p(n, {});
    std::size_t mine = 0;
    auto x = Kokkos::create_mirror_view(p.x), v = Kokkos::create_mirror_view(p.v);
    auto rho = Kokkos::create_mirror_view(p.rho), eint = Kokkos::create_mirror_view(p.eint);
    auto m = Kokkos::create_mirror_view(p.mass), rho_half = Kokkos::create_mirror_view(p.rho_half);
    auto gid  = Kokkos::create_mirror_view(p.global_id);
    auto part = Kokkos::create_mirror_view(p.part_id);
    for (std::size_t k = 0; k < n; ++k) {
        if (static_cast<int>(k % ranks()) != rank()) continue;
        const std::int64_t g = static_cast<std::int64_t>((k * 37) % n);
        const auto xg        = position(g);
        for (int a = 0; a < D; ++a) {
            x(mine, a) = xg[a];
            v(mine, a) = value(g, 1 + a);
        }
        rho(mine)      = value(g, 5);
        eint(mine)     = value(g, 6);
        m(mine)        = value(g, 7);
        rho_half(mine) = value(g, 8);
        gid(mine)      = g;
        part(mine)     = static_cast<int>(g % 4);
        ++mine;
    }
    Kokkos::deep_copy(p.x, x);
    Kokkos::deep_copy(p.v, v);
    Kokkos::deep_copy(p.rho, rho);
    Kokkos::deep_copy(p.eint, eint);
    Kokkos::deep_copy(p.mass, m);
    Kokkos::deep_copy(p.rho_half, rho_half);
    Kokkos::deep_copy(p.global_id, gid);
    Kokkos::deep_copy(p.part_id, part);
    p.setCounts(mine, 0);
    return p;
}

TEST(Decomposition, ParticlesSpreadOverTheRanksEndInTheBlocksOfTheRootPartition) {
    // A restart: every rank reads a block of the checkpoint, and the partition must give
    // the blocks a cold start from one rank would. In 1D the store order of each block is checked too.
    const std::size_t n = 101;
    const auto position = [](std::int64_t g) { return sphiros::Vec<1>{std::sin(0.1 * g) + 0.002 * g}; };
    Particles<1> root   = rootParticles<1>(n, position);
    sphiros::partition(root, MPI_COMM_WORLD);
    Particles<1> spread = spreadParticles<1>(n, position);
    sphiros::partition(spread, MPI_COMM_WORLD);
    EXPECT_EQ(spread.n_owned(), root.n_owned());
    EXPECT_EQ(allGlobalIds(spread), allGlobalIds(root));
    expectFieldsFollowTheirParticles<1>(spread, position);
}

TEST(Decomposition, In2DSpreadParticlesEndInTheSameBlocksAsFromRankZero) {
    // Distinct positions (irrational steps), so no two keys tie and store order cannot matter.
    const std::size_t n = 257;
    const auto position = [](std::int64_t g) {
        return sphiros::Vec<2>{std::fmod(0.6180339887 * g, 1.0), std::fmod(0.4142135624 * g, 1.0)};
    };
    Particles<2> root = rootParticles<2>(n, position);
    sphiros::partition(root, MPI_COMM_WORLD);
    Particles<2> spread = spreadParticles<2>(n, position);
    sphiros::partition(spread, MPI_COMM_WORLD);
    EXPECT_EQ(allGlobalIds(spread), allGlobalIds(root));
    expectFieldsFollowTheirParticles<2>(spread, position);
}

TEST(Decomposition, GhostsAreRefused) {
    Particles<1> p(2, {});
    p.setCounts(rank() == 0 ? 1 : 0, rank() == 0 ? 1 : 0);
    EXPECT_THROW(sphiros::partition(p, MPI_COMM_WORLD), std::invalid_argument);
}

}  // namespace
