// The kernels against reference implementations of their textbook formulas (spec §4.3): the
// untruncated Gaussian, W = π^{−D/2} / h^D · exp(−q²), and the cubic B-spline of Monaghan and Lattanzio
// (1985), written piecewise with branches as they are usually published. Each returns W, the scalar F
// of ∇W = F · dx and, for the Gaussian, ∂W/∂h. Intended differences, and only these:
//  - the Gaussian is renormalised over its 3h support: every value is the untruncated one times
//    π^{D/2} / Z_D, with Z_D = ∫_{q<3} exp(−q²) dV computed here from std::erf;
//  - the cubic spline's ∂W/∂h has no reference here; it is checked by finite difference in
//    kernel_properties.cpp;
//  - every value is exactly 0 for r ≥ κh (DEV-05).
#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <vector>

#include "kernel_eval.hpp"
#include "kernels/kernel_types.hpp"

namespace {

using sphiros::CubicSpline;
using sphiros::Gaussian;
using sphiros::Real;
using sphiros::test::evalOnDevice;
using sphiros::test::KernelValues;

constexpr Real pi = std::numbers::pi;

// ---- Reference Gaussian (untruncated) ----
Real referenceGaussianFac(int dim) { return dim == 1 ? 1 / std::sqrt(pi) : dim == 2 ? 1 / pi : 1 / (pi * std::sqrt(pi)); }

Real referenceGaussianW(int dim, Real r, Real h) {  // W
    const Real q2 = (r / h) * (r / h);
    return referenceGaussianFac(dim) / std::pow(h, dim) * std::exp(-q2);
}
Real referenceGaussianF(int dim, Real r, Real h) {  // ∇W = F · dx
    const Real q2 = (r / h) * (r / h);
    return -2 * std::exp(-q2) * referenceGaussianFac(dim) / std::pow(h, dim + 2);
}
Real referenceGaussianDWdh(int dim, Real r, Real h) {  // ∂W/∂h
    const Real q2 = (r / h) * (r / h);
    return std::exp(-q2) * referenceGaussianFac(dim) * (-dim + 2 * q2) / std::pow(h, dim + 1);
}

// ---- Reference cubic B-spline (piecewise) ----
Real referenceCubicFac(int dim, Real h) {
    return dim == 1 ? 1 / h : dim == 2 ? 15 / (7 * pi * h * h) : 3 / (2 * pi * h * h * h);
}
Real referenceCubicW(int dim, Real r, Real h) {  // W
    const Real q = r / h;
    if (q >= 0 && q <= 1) return referenceCubicFac(dim, h) * (2.0 / 3.0 - q * q + 0.5 * q * q * q);
    if (q > 1 && q <= 2) return referenceCubicFac(dim, h) / 6 * std::pow(2 - q, 3);
    return 0;
}
Real referenceCubicF(int dim, Real r, Real h) {  // ∇W = F · dx
    const Real q = r / h;
    if (q >= 0 && q <= 1) return referenceCubicFac(dim, h) * (-2 + 1.5 * q) / (h * h);
    if (q > 1 && q <= 2) return -referenceCubicFac(dim, h) / 6 * 3 * std::pow(2 - q, 2) / h / r;
    return 0;
}

// π^{D/2} / Z_D: the renormalised σ_D over the untruncated one.
Real gaussianRenormalisation(int dim) {
    const Real e9 = std::exp(-9.0);
    const Real z  = dim == 1 ? std::sqrt(pi) * std::erf(3.0)
                    : dim == 2 ? pi * (1 - e9)
                               : std::pow(pi, 1.5) * std::erf(3.0) - 6 * pi * e9;
    return std::pow(pi, dim / 2.0) / z;
}

void expectRel(Real actual, Real expected, Real tol, const char* what, Real q) {
    EXPECT_NEAR(actual, expected, tol * std::abs(expected) + 1e-300) << what << " at q = " << q;
}

template <int D>
void checkGaussian() {
    const Real c = gaussianRenormalisation(D);
    for (const Real h : {1.0, 0.25, 3.0}) {
        for (int k = 0; k < 30; ++k) {  // q in [0, 3)
            const Real q            = k * 0.1;
            const Real r            = q * h;
            const KernelValues ours = evalOnDevice<Gaussian, D>(r, h);
            expectRel(ours.w, c * referenceGaussianW(D, r, h), 1e-14, "W", q);
            expectRel(ours.f, c * referenceGaussianF(D, r, h), 1e-14, "F", q);
            expectRel(ours.dwdh, c * referenceGaussianDWdh(D, r, h), 1e-13, "dWdh", q);
        }
    }
}

template <int D>
void checkCubicSpline() {
    for (const Real h : {1.0, 0.25, 3.0}) {
        for (int k = 0; k < 40; ++k) {  // q in [0, 2), through the q = 1 joint
            const Real q            = k * 0.05;
            const Real r            = q * h;
            const KernelValues ours = evalOnDevice<CubicSpline, D>(r, h);
            expectRel(ours.w, referenceCubicW(D, r, h), 1e-13, "W", q);
            if (q > 0) expectRel(ours.f, referenceCubicF(D, r, h), 1e-12, "F", q);
        }
        // At r = 0 the reference inner branch is evaluated directly (no division by r).
        expectRel(evalOnDevice<CubicSpline, D>(0.0, h).f, referenceCubicF(D, 0.0, h), 1e-14, "F", 0.0);
    }
}

TEST(KernelReferenceValues, GaussianMatchesTheRenormalisedReference) {
    checkGaussian<1>();
    checkGaussian<2>();
    checkGaussian<3>();
}

TEST(KernelReferenceValues, CubicSplineMatchesTheReference) {
    checkCubicSpline<1>();
    checkCubicSpline<2>();
    checkCubicSpline<3>();
}

// Hand-computed values, independent of both implementations.
TEST(KernelReferenceValues, HandComputedValues) {
    // Cubic spline, D = 1, h = 1: W(0) = 2/3, W(1) = 1/6, F(0) = −2.
    EXPECT_DOUBLE_EQ((evalOnDevice<CubicSpline, 1>(0.0, 1.0).w), 2.0 / 3.0);
    EXPECT_DOUBLE_EQ((evalOnDevice<CubicSpline, 1>(1.0, 1.0).w), 1.0 / 6.0);
    EXPECT_DOUBLE_EQ((evalOnDevice<CubicSpline, 1>(0.0, 1.0).f), -2.0);
    // Cubic spline, D = 3, h = 2: W(0) = (3 / (2π·8)) · 2/3 = 1 / (8π).
    EXPECT_DOUBLE_EQ((evalOnDevice<CubicSpline, 3>(0.0, 2.0).w), 1.0 / (8 * pi));
    // Renormalised Gaussian, D = 1, h = 1: W(0) = 1 / (√π erf 3) = 0.5642020470513833.
    EXPECT_DOUBLE_EQ((evalOnDevice<Gaussian, 1>(0.0, 1.0).w), 0.5642020470513833);
    // D = 2: W(0) = 1 / (π (1 − e⁻⁹)) = 0.3183491735929349.
    EXPECT_DOUBLE_EQ((evalOnDevice<Gaussian, 2>(0.0, 1.0).w), 0.3183491735929349);
    // D = 3: W(0) = 1 / (π^{3/2} erf 3 − 6π e⁻⁹) = 0.17966614821808718.
    EXPECT_DOUBLE_EQ((evalOnDevice<Gaussian, 3>(0.0, 1.0).w), 0.17966614821808718);
}

}  // namespace
