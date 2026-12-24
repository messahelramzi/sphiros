// The kernels against the Fortran reference, comp_sph_fortran/source/kernel.f90 (spec §4.3).
//
// The reference functions below are transcriptions of the Fortran `wij`, `dwdxi` (returned as the
// scalar F of dwdxi = F · dx) and `dwdhi`. Intended differences, and only these:
//  - the Gaussian is renormalised over its 3h support (defect #4): every value is the Fortran one
//    times π^{D/2} / Z_D, with Z_D = ∫_{q<3} exp(−q²) dV computed here from std::erf;
//  - the cubic spline gets ∂W/∂h, which the Fortran lacks (defect #3; its dwdhi is Gaussian-only);
//    that one is checked by finite difference in kernel_properties.cpp;
//  - every value is exactly 0 for r ≥ κh (DEV-05); the Fortran leaves that cut to its callers.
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

// ---- Fortran transcriptions (kernel.f90), skf = 1 (Gaussian) ----
Real fortranGaussianFac(int dim) { return dim == 1 ? 1 / std::sqrt(pi) : dim == 2 ? 1 / pi : 1 / (pi * std::sqrt(pi)); }

Real fortranGaussianW(int dim, Real driac, Real h) {  // wij
    const Real q2 = (driac / h) * (driac / h);
    return fortranGaussianFac(dim) / std::pow(h, dim) * std::exp(-q2);
}
Real fortranGaussianF(int dim, Real driac, Real h) {  // dwdxi(:) = F * dxiac(:)
    const Real q2 = (driac / h) * (driac / h);
    return -2 * std::exp(-q2) * fortranGaussianFac(dim) / std::pow(h, dim + 2);
}
Real fortranGaussianDWdh(int dim, Real driac, Real h) {  // dwdhi
    const Real q2 = (driac / h) * (driac / h);
    return std::exp(-q2) * fortranGaussianFac(dim) * (-dim + 2 * q2) / std::pow(h, dim + 1);
}

// ---- Fortran transcriptions (kernel.f90), skf = 2 (cubic spline) ----
Real fortranCubicFac(int dim, Real h) {
    return dim == 1 ? 1 / h : dim == 2 ? 15 / (7 * pi * h * h) : 3 / (2 * pi * h * h * h);
}
Real fortranCubicW(int dim, Real driac, Real h) {  // wij
    const Real q = driac / h;
    if (q >= 0 && q <= 1) return fortranCubicFac(dim, h) * (2.0 / 3.0 - q * q + 0.5 * q * q * q);
    if (q > 1 && q <= 2) return fortranCubicFac(dim, h) / 6 * std::pow(2 - q, 3);
    return 0;
}
Real fortranCubicF(int dim, Real driac, Real h) {  // dwdxi(:) = F * dxiac(:)
    const Real q = driac / h;
    if (q >= 0 && q <= 1) return fortranCubicFac(dim, h) * (-2 + 1.5 * q) / (h * h);
    if (q > 1 && q <= 2) return -fortranCubicFac(dim, h) / 6 * 3 * std::pow(2 - q, 2) / h / driac;
    return 0;
}

// π^{D/2} / Z_D: the renormalised σ_D over the Fortran one.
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
            expectRel(ours.w, c * fortranGaussianW(D, r, h), 1e-14, "W", q);
            expectRel(ours.f, c * fortranGaussianF(D, r, h), 1e-14, "F", q);
            expectRel(ours.dwdh, c * fortranGaussianDWdh(D, r, h), 1e-13, "dWdh", q);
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
            expectRel(ours.w, fortranCubicW(D, r, h), 1e-13, "W", q);
            if (q > 0) expectRel(ours.f, fortranCubicF(D, r, h), 1e-12, "F", q);
        }
        // At r = 0 the Fortran inner branch is evaluated directly (no division by r).
        expectRel(evalOnDevice<CubicSpline, D>(0.0, h).f, fortranCubicF(D, 0.0, h), 1e-14, "F", 0.0);
    }
}

TEST(KernelFortranParity, GaussianMatchesTheRenormalisedFortranKernel) {
    checkGaussian<1>();
    checkGaussian<2>();
    checkGaussian<3>();
}

TEST(KernelFortranParity, CubicSplineMatchesTheFortranKernel) {
    checkCubicSpline<1>();
    checkCubicSpline<2>();
    checkCubicSpline<3>();
}

// Hand-computed values, independent of both codes.
TEST(KernelFortranParity, HandComputedValues) {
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
