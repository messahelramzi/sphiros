// The start-up sort of the Owned Particles by (Part, space-filling-curve cell) (spec §3, ticket 09).
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <vector>

#include "particles/particles.hpp"
#include "particles/sort_by_part_and_cell.hpp"

namespace {

using sphiros::Particles;
using sphiros::Real;

template <int D>
Particles<D> withPositions(const std::vector<std::vector<Real>>& x, const std::vector<int>& part) {
    const std::size_t n = x.size();
    Particles<D> p(n, {});
    p.setCounts(n, 0);
    auto hx = Kokkos::create_mirror_view(p.x);
    auto hp = Kokkos::create_mirror_view(p.part_id);
    auto hm = Kokkos::create_mirror_view(p.mass);
    for (std::size_t i = 0; i < n; ++i) {
        for (int k = 0; k < D; ++k) hx(i, k) = x[i][k];
        hp(i) = part[i];
        hm(i) = static_cast<Real>(i);  // follows its Particle
    }
    Kokkos::deep_copy(p.x, hx);
    Kokkos::deep_copy(p.part_id, hp);
    Kokkos::deep_copy(p.mass, hm);
    p.assignGlobalIds(0);
    return p;
}

/// The original index (carried in mass) of each slot after the sort.
template <int D>
std::vector<int> order(const Particles<D>& p) {
    const auto m = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.mass);
    const auto g = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
    std::vector<int> o;
    for (std::size_t i = 0; i < p.n_owned(); ++i) {
        EXPECT_EQ(static_cast<std::int64_t>(m(i)), g(i)) << "fields must move together";
        o.push_back(static_cast<int>(m(i)));
    }
    return o;
}

TEST(SortByPartAndCell, PartsBecomeContiguousAndOrderedAlongTheAxisIn1D) {
    Particles<1> p = withPositions<1>({{0.9}, {0.1}, {0.5}, {0.3}, {0.7}}, {1, 0, 1, 1, 0});
    sphiros::sortByPartAndCell(p);
    EXPECT_EQ(order(p), (std::vector<int>{1, 4, 3, 2, 0}));  // Part 0: 0.1, 0.7; Part 1: 0.3, 0.5, 0.9
}

// The corners of a square (cube) in Z-order, axis 0 the lowest bit: (0,0) (1,0) (0,1) (1,1).
TEST(SortByPartAndCell, EachPartIsInZOrderIn2D) {
    Particles<2> p = withPositions<2>({{1, 1}, {0, 1}, {1, 0}, {0, 0}, {0.5, 0.5}}, {0, 0, 0, 0, 1});
    sphiros::sortByPartAndCell(p);
    EXPECT_EQ(order(p), (std::vector<int>{3, 2, 1, 0, 4}));
}

TEST(SortByPartAndCell, EachPartIsInZOrderIn3D) {
    std::vector<std::vector<Real>> x;
    for (int c = 7; c >= 0; --c) x.push_back({Real(c & 1), Real((c >> 1) & 1), Real((c >> 2) & 1)});
    Particles<3> p = withPositions<3>(x, std::vector<int>(8, 0));
    sphiros::sortByPartAndCell(p);
    EXPECT_EQ(order(p), (std::vector<int>{7, 6, 5, 4, 3, 2, 1, 0}));
}

}  // namespace
