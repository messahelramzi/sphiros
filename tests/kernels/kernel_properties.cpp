// Properties every kernel in the type list must have, for D = 1, 2, 3 (spec §4.3, DEV-05): exactly 0
// at and beyond κh, unit integral, ∂W/∂h and ∇W consistent with W, and ∇W(0) = 0.
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <vector>

#include "kernel_eval.hpp"
#include "kernels/kernel_types.hpp"

namespace {

using sphiros::Real;
using sphiros::TypeList;
using sphiros::test::evalOnDevice;
using sphiros::test::KernelValues;

template <class K, int D>
struct Case {
    using Kernel           = K;
    static constexpr int d = D;
};

// Every (kernel, D) pair of the kernel type list.
template <class List>
struct CasesOf;
template <class... Ks>
struct CasesOf<TypeList<Ks...>> {
    using type = testing::Types<Case<Ks, 1>..., Case<Ks, 2>..., Case<Ks, 3>...>;
};

template <class C>
class KernelProperties : public testing::Test {};

struct CaseName {
    template <class C>
    static std::string GetName(int) {
        return std::string(C::Kernel::name) + "_D" + std::to_string(C::d);
    }
};

TYPED_TEST_SUITE(KernelProperties, typename CasesOf<sphiros::KernelTypes>::type, CaseName);

// Surface of the unit sphere in D dimensions (the D = 1 "sphere" is the two points ±1).
constexpr Real unitSphereArea(int d) {
    return d == 1 ? 2.0 : d == 2 ? 2.0 * std::numbers::pi : 4.0 * std::numbers::pi;
}

// Points strictly inside the support, away from κh so a finite difference does not cross it.
template <class K>
std::vector<Real> interiorQs() {
    std::vector<Real> qs;
    for (int k = 0; k <= 12; ++k) qs.push_back(k * (K::kappa - 0.2) / 12);
    return qs;
}

TYPED_TEST(KernelProperties, IsExactlyZeroAtAndBeyondTheSupportRadius) {
    using K           = typename TypeParam::Kernel;
    constexpr int D   = TypeParam::d;
    std::vector<Real> r, h;
    for (const Real hh : {0.5, 1.0, 2.3, 1.0e-3}) {
        for (const Real factor : {1.0, 1.0 + 1.0e-15, 1.0 + 1.0e-9, 1.5, 10.0}) {
            r.push_back(factor * K::kappa * hh);
            h.push_back(hh);
        }
    }
    const auto values = evalOnDevice<K, D>(r, h);
    for (std::size_t i = 0; i < r.size(); ++i) {
        SCOPED_TRACE("r = " + std::to_string(r[i]) + ", h = " + std::to_string(h[i]));
        EXPECT_EQ(values[i].w, 0.0);
        EXPECT_EQ(values[i].f, 0.0);
        EXPECT_EQ(values[i].dwdh, 0.0);
    }
}

TYPED_TEST(KernelProperties, IntegratesToOne) {
    using K         = typename TypeParam::Kernel;
    constexpr int D = TypeParam::d;
    // ∫W dV = S_D ∫_0^{κh} W(r) r^{D-1} dr, by the midpoint rule (no sample on the cut at κh).
    for (const Real h : {1.0, 0.37}) {
        const int n        = 40000;
        const Real dr      = K::kappa * h / n;
        std::vector<Real> r(n), hv(n, h);
        for (int i = 0; i < n; ++i) r[i] = (i + 0.5) * dr;
        const auto values = evalOnDevice<K, D>(r, hv);
        Real sum          = 0;
        for (int i = 0; i < n; ++i) sum += values[i].w * std::pow(r[i], D - 1) * dr;
        EXPECT_NEAR(unitSphereArea(D) * sum, 1.0, 1.0e-8) << "h = " << h;
    }
}

TYPED_TEST(KernelProperties, DWdhMatchesACentralDifferenceInH) {
    using K         = typename TypeParam::Kernel;
    constexpr int D = TypeParam::d;
    const Real h    = 0.8;
    const Real dh   = 1.0e-6 * h;
    for (const Real q : interiorQs<K>()) {
        const Real r            = q * h;
        const KernelValues at   = evalOnDevice<K, D>(r, h);
        const Real fd           = (evalOnDevice<K, D>(r, h + dh).w - evalOnDevice<K, D>(r, h - dh).w) / (2 * dh);
        const Real scale        = evalOnDevice<K, D>(0.0, h).w / h;  // σ_D / h^{D+1}
        EXPECT_NEAR(at.dwdh, fd, 1.0e-7 * scale) << "q = " << q;
    }
}

TYPED_TEST(KernelProperties, GradientFactorTimesRMatchesACentralDifferenceInR) {
    using K         = typename TypeParam::Kernel;
    constexpr int D = TypeParam::d;
    const Real h    = 1.3;
    const Real dr   = 1.0e-6 * h;
    for (const Real q : interiorQs<K>()) {
        if (q == 0) continue;
        const Real r      = q * h;
        const Real fd     = (evalOnDevice<K, D>(r + dr, h).w - evalOnDevice<K, D>(r - dr, h).w) / (2 * dr);
        const Real scale  = evalOnDevice<K, D>(0.0, h).w / h;  // σ_D / h^{D+1}
        EXPECT_NEAR((evalOnDevice<K, D>(r, h).f * r), fd, 1.0e-7 * scale) << "q = " << q;
    }
}

// ∇W = F · r_ij → 0 as r → 0 needs F bounded near the origin: F(0) is finite and F is continuous there,
// so no 1/r blows up when two Particles nearly coincide.
TYPED_TEST(KernelProperties, GradientVanishesAtTheOrigin) {
    using K               = typename TypeParam::Kernel;
    constexpr int D       = TypeParam::d;
    const Real h          = 0.9;
    const KernelValues at = evalOnDevice<K, D>(0.0, h);
    ASSERT_TRUE(std::isfinite(at.f));
    ASSERT_LT(at.f, 0.0);  // W decreases away from the origin
    for (const Real q : {1.0e-300, 1.0e-12, 1.0e-6}) {
        const Real f_near = evalOnDevice<K, D>(q * h, h).f;
        EXPECT_NEAR(f_near, at.f, 1.0e-5 * std::abs(at.f)) << "q = " << q;
        EXPECT_NEAR(f_near * q * h, 0.0, 1.0e-5 * std::abs(at.f) * h) << "q = " << q;
    }
    EXPECT_GT(at.w, 0.0);
    EXPECT_TRUE(std::isfinite(at.dwdh));
}

}  // namespace
