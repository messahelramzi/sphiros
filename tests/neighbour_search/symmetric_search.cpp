// The neighbour-search seam, both backends, D = 1, 2, 3, with a 3× jump in h and
// Ghost Particles after the Owned ones: every Owned Particle gets exactly its symmetric neighbour set
// d < max(κh_i, κh_j) (checked against a host reference), its self pair exactly once, and one callback
// per pair (calls = pairs + N). The counting functor writes only to i, without atomics, as the pair
// passes do, so a race between callbacks of one i would show up as a wrong count.
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "neighbour_search/bvh_search.hpp"
#include "neighbour_search/brute_force_search.hpp"
#include "particles/particles.hpp"

namespace {

using sphiros::Particles;
using sphiros::Real;
using sphiros::Vec;

constexpr Real kKappa = 3.0;  // the Gaussian's support factor

template <template <int> class Backend, int Dim>
struct Case {
    template <int D>
    using Search                = Backend<D>;
    static constexpr int d      = Dim;
    static constexpr bool brute = std::is_same_v<Backend<1>, sphiros::BruteForceSearch<1>>;
};

using Cases = testing::Types<Case<sphiros::BVHSearch, 1>, Case<sphiros::BVHSearch, 2>, Case<sphiros::BVHSearch, 3>,
                             Case<sphiros::BruteForceSearch, 1>, Case<sphiros::BruteForceSearch, 2>,
                             Case<sphiros::BruteForceSearch, 3>>;

struct CaseName {
    template <class C>
    static std::string GetName(int) {
        return std::string(C::brute ? "BruteForce" : "BVH") + "_D" + std::to_string(C::d);
    }
};

template <class C>
class SymmetricSearch : public testing::Test {};
TYPED_TEST_SUITE(SymmetricSearch, Cases, CaseName);

/// Per-Owned-Particle tallies of what the callbacks delivered.
struct Tally {
    Kokkos::View<int*> calls, neighbours, self;
    Kokkos::View<std::int64_t*> sum_j, sum_j2;
    Kokkos::View<Real*> sum_r2, sum_dx0;
    explicit Tally(std::size_t n)
        : calls("calls", n),
          neighbours("neighbours", n),
          self("self", n),
          sum_j("sum_j", n),
          sum_j2("sum_j2", n),
          sum_r2("sum_r2", n),
          sum_dx0("sum_dx0", n) {}
};

template <int D>
struct CountPairs {
    Tally t;
    Kokkos::View<int*> bad_r2;  // r² disagrees with x_ij
    KOKKOS_FUNCTION void operator()(int i, int j, const Vec<D>& x_ij, Real r2) const {
        ++t.calls(i);  // gather into i only, no atomics
        if (j == i) {
            ++t.self(i);
        } else {
            ++t.neighbours(i);
            t.sum_j(i) += j;
            t.sum_j2(i) += static_cast<std::int64_t>(j) * j;
        }
        t.sum_r2(i) += r2;
        t.sum_dx0(i) += x_ij[0];
        Real check = 0;
        for (int k = 0; k < D; ++k) check += x_ij[k] * x_ij[k];
        if (Kokkos::abs(check - r2) > 1e-14 * r2) Kokkos::atomic_inc(&bad_r2(0));  // FMA may differ by an ulp
    }
};

/// n Particles, the first n_owned Owned, the rest Ghost; uniform in [0, 1]^D; h jumps 3× at x0 = 0.5.
template <int D>
Particles<D> scattered(std::size_t n, std::size_t n_owned, Real h0, unsigned seed) {
    Particles<D> p(n, {});
    p.setCounts(n_owned, n - n_owned);
    auto x = Kokkos::create_mirror(p.x);
    auto h = Kokkos::create_mirror(p.h);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<Real> eint(0.0, 1.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (int k = 0; k < D; ++k) x(i, k) = eint(gen);
        h(i) = x(i, 0) < 0.5 ? h0 : 3 * h0;
    }
    Kokkos::deep_copy(p.x, x);
    Kokkos::deep_copy(p.h, h);
    return p;
}

template <class TypeParam>
void checkAgainstHostReference(std::size_t n, std::size_t n_owned, Real h0) {
    constexpr int D      = TypeParam::d;
    using Search         = typename TypeParam::template Search<D>;
    const Particles<D> p = scattered<D>(n, n_owned, h0, 12345u + D);

    Search search;
    search.build(p, kKappa);
    Tally t(n_owned);
    Kokkos::View<int*> bad_r2("bad_r2", 1);
    search.forEachPair(CountPairs<D>{t, bad_r2});
    Kokkos::fence();

    const auto calls = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, t.calls);
    const auto nb    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, t.neighbours);
    const auto self  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, t.self);
    const auto sj    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, t.sum_j);
    const auto sj2   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, t.sum_j2);
    const auto sr2   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, t.sum_r2);
    const auto sdx   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, t.sum_dx0);
    const auto x     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.x);
    const auto h     = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.h);
    EXPECT_EQ(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, bad_r2)(0), 0);

    std::int64_t total_calls = 0, total_pairs = 0, ref_pairs = 0;
    int wrong_sets = 0, wrong_self = 0;
    for (std::size_t i = 0; i < n_owned; ++i) {
        // Host reference: every Particle j (Owned or Ghost) with d < max(κh_i, κh_j).
        int ref_nb          = 0;
        std::int64_t ref_sj = 0, ref_sj2 = 0;
        Real ref_r2 = 0, ref_dx = 0, ref_abs_dx = 0;
        for (std::size_t j = 0; j < n; ++j) {
            Real r2 = 0;
            for (int k = 0; k < D; ++k) r2 += (x(i, k) - x(j, k)) * (x(i, k) - x(j, k));
            const Real r = std::max(kKappa * h(i), kKappa * h(j));
            if (!(r2 < r * r)) continue;
            ref_r2 += r2;
            ref_dx += x(i, 0) - x(j, 0);
            ref_abs_dx += std::abs(x(i, 0) - x(j, 0));
            if (j == i) continue;
            ++ref_nb;
            ref_sj += static_cast<std::int64_t>(j);
            ref_sj2 += static_cast<std::int64_t>(j * j);
        }
        if (nb(i) != ref_nb || sj(i) != ref_sj || sj2(i) != ref_sj2) ++wrong_sets;
        if (self(i) != 1) ++wrong_self;
        EXPECT_NEAR(sr2(i), ref_r2, 1e-12 * (1 + ref_r2)) << "i = " << i;
        // Sums in a different order: the tolerance scales with the summed magnitudes.
        EXPECT_NEAR(sdx(i), ref_dx, 1e-13 * (1 + ref_abs_dx)) << "i = " << i;
        total_calls += calls(i);
        total_pairs += nb(i);
        ref_pairs += ref_nb;
    }
    EXPECT_EQ(wrong_sets, 0) << "Owned Particles whose neighbour set differs from the host reference";
    EXPECT_EQ(wrong_self, 0) << "Owned Particles whose self pair did not arrive exactly once";
    EXPECT_EQ(total_calls, ref_pairs + static_cast<std::int64_t>(n_owned)) << "calls = pairs + N (reference pairs)";
    EXPECT_EQ(total_pairs, ref_pairs);
    EXPECT_GT(total_pairs, static_cast<std::int64_t>(10 * n_owned)) << "the case should have real neighbourhoods";
}

// h0 gives tens of neighbours per Particle at n = 3000 in each dimension.
template <int D>
constexpr Real kH0 = D == 1   ? 1.0e-3
                     : D == 2 ? 0.015
                              : 0.05;

TYPED_TEST(SymmetricSearch, EveryOwnedParticleGetsExactlyItsSymmetricNeighbours) {
    checkAgainstHostReference<TypeParam>(3000, 2400, kH0<TypeParam::d>);
}

TYPED_TEST(SymmetricSearch, WithoutGhostsToo) {
    checkAgainstHostReference<TypeParam>(1500, 1500, 2 * kH0<TypeParam::d>);
}

TYPED_TEST(SymmetricSearch, NoOwnedParticlesMeansNoCallbacks) {
    constexpr int D      = TypeParam::d;
    using Search         = typename TypeParam::template Search<D>;
    const Particles<D> p = scattered<D>(50, 0, kH0<D>, 7u);
    Search search;
    search.build(p, kKappa);
    Tally t(1);
    Kokkos::View<int*> bad_r2("bad_r2", 1);
    search.forEachPair(CountPairs<D>{t, bad_r2});
    EXPECT_EQ(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, t.calls)(0), 0);
}

}  // namespace
