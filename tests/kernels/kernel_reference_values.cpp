// The kernels against reference implementations of their textbook formulas: the
// untruncated Gaussian, W = π^{−D/2} / h^D · exp(−q²), and the cubic B-spline of Monaghan and Lattanzio
// (1985), written piecewise with branches as they are usually published. Each returns W, the scalar F
// of ∇W = F · dx and, for the Gaussian, ∂W/∂h. Intended differences, and only these:
//  - the Gaussian is renormalised over its 3h support: every value is the untruncated one times
//    π^{D/2} / Z_D, with Z_D = ∫_{q<3} exp(−q²) dV computed here from std::erf;
//  - the cubic spline's ∂W/∂h has no reference here; it is checked by finite difference in
//    kernel_properties.cpp;
//  - every value is exactly 0 for r ≥ κh (DEV-05).
// The kernels added from the kernel literature are checked the same way against the published forms:
// the quartic and quintic B-splines piecewise, the Wendland kernels in Dehnen and Aly's (2012) form with
// radius R = 2h (the 1D polynomials apart), and the Sinc kernel's shape against (sin x / x)ⁿ. Their ∂W/∂h, and the
// Wendland kernels' F, are checked by finite difference in kernel_properties.cpp.
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

#include "kernel_eval.hpp"
#include "kernels/kernel_types.hpp"

namespace {

using sphiros::CubicSpline;
using sphiros::Gaussian;
using sphiros::QuarticSpline;
using sphiros::QuinticSpline;
using sphiros::Real;
using sphiros::Sinc;
using sphiros::WendlandC2;
using sphiros::WendlandC4;
using sphiros::WendlandC6;
using sphiros::test::evalOnDevice;
using sphiros::test::KernelValues;

constexpr Real pi = std::numbers::pi;

// ---- Reference Gaussian (untruncated) ----
Real referenceGaussianFac(int dim) {
    return dim == 1 ? 1 / std::sqrt(pi) : dim == 2 ? 1 / pi : 1 / (pi * std::sqrt(pi));
}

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
    const Real z  = dim == 1   ? std::sqrt(pi) * std::erf(3.0)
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

// ---- Reference B-splines (piecewise), W = α_D / h^D · w(q) and F = α_D w′(q) / (h^{D+2} q) ----
struct Spline {
    std::vector<Real> edges;    // the knots, innermost first; the last is κ
    std::vector<Real> weights;  // w = Σ_k weights[k] (edges[k] − q)^power for q < edges[k]
    int power;
    Real alpha[3];
};
const Spline kQuartic{{0.5, 1.5, 2.5}, {10, -5, 1}, 4, {1.0 / 24, 96 / (1199 * pi), 1 / (20 * pi)}};
const Spline kQuintic{{1, 2, 3}, {15, -6, 1}, 5, {1.0 / 120, 7 / (478 * pi), 1 / (120 * pi)}};

Real referenceSplineW(const Spline& s, int dim, Real r, Real h) {
    const Real q = r / h;
    Real w       = 0;
    for (std::size_t k = 0; k < s.edges.size(); ++k)
        if (q < s.edges[k]) w += s.weights[k] * std::pow(s.edges[k] - q, s.power);
    return s.alpha[dim - 1] / std::pow(h, dim) * w;
}
Real referenceSplineF(const Spline& s, int dim, Real r, Real h) {
    const Real q = r / h;
    Real dw      = 0;
    for (std::size_t k = 0; k < s.edges.size(); ++k)
        if (q < s.edges[k]) dw -= s.power * s.weights[k] * std::pow(s.edges[k] - q, s.power - 1);
    return s.alpha[dim - 1] / std::pow(h, dim + 2) * dw / q;
}

template <class K, int D>
void checkSpline(const Spline& s) {
    for (const Real h : {1.0, 0.25, 3.0}) {
        for (int k = 0; k < 60; ++k) {  // q in [0, κ), through every knot
            const Real q            = k * K::kappa / 60;
            const Real r            = q * h;
            const KernelValues ours = evalOnDevice<K, D>(r, h);
            expectRel(ours.w, referenceSplineW(s, D, r, h), 1e-13, "W", q);
            if (q > 0) expectRel(ours.f, referenceSplineF(s, D, r, h), 1e-11, "F", q);
        }
    }
}

// ---- Reference Wendland kernels (Dehnen and Aly 2012, Table 1), u = r/R, R = 2h ----
Real referenceWendlandW(int order, int dim, Real r, Real h) {
    const Real u = r / (2 * h);
    if (u >= 1) return 0;
    const Real t = 1 - u;
    // W = b / R^D · shape(u), with the 1D polynomials apart.
    if (dim == 1) {
        if (order == 2) return 5.0 / 4 / (2 * h) * std::pow(t, 3) * (1 + 3 * u);
        if (order == 4) return 3.0 / 2 / (2 * h) * std::pow(t, 5) * (1 + 5 * u + 8 * u * u);
        return 55.0 / 32 / (2 * h) * std::pow(t, 7) * (1 + 7 * u + 19 * u * u + 21 * u * u * u);
    }
    const Real scale = 1 / std::pow(2 * h, dim);
    if (order == 2) return (dim == 2 ? 7 / pi : 21 / (2 * pi)) * scale * std::pow(t, 4) * (1 + 4 * u);
    if (order == 4)
        return (dim == 2 ? 9 / pi : 495 / (32 * pi)) * scale * std::pow(t, 6) * (1 + 6 * u + 35.0 / 3 * u * u);
    return (dim == 2 ? 78 / (7 * pi) : 1365 / (64 * pi)) * scale * std::pow(t, 8) *
           (1 + 8 * u + 25 * u * u + 32 * u * u * u);
}

template <class K, int Order, int D>
void checkWendland() {
    for (const Real h : {1.0, 0.25, 3.0}) {
        for (int k = 0; k < 40; ++k) {
            const Real q = k * 0.05;
            expectRel((evalOnDevice<K, D>(q * h, h).w), referenceWendlandW(Order, D, q * h, h), 1e-13, "W", q);
        }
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

TEST(KernelReferenceValues, BSplinesMatchThePiecewiseReference) {
    checkSpline<QuarticSpline, 1>(kQuartic);
    checkSpline<QuarticSpline, 2>(kQuartic);
    checkSpline<QuarticSpline, 3>(kQuartic);
    checkSpline<QuinticSpline, 1>(kQuintic);
    checkSpline<QuinticSpline, 2>(kQuintic);
    checkSpline<QuinticSpline, 3>(kQuintic);
}

TEST(KernelReferenceValues, WendlandKernelsMatchDehnenAndAly) {
    checkWendland<WendlandC2, 2, 1>();
    checkWendland<WendlandC2, 2, 2>();
    checkWendland<WendlandC2, 2, 3>();
    checkWendland<WendlandC4, 4, 1>();
    checkWendland<WendlandC4, 4, 2>();
    checkWendland<WendlandC4, 4, 3>();
    checkWendland<WendlandC6, 6, 1>();
    checkWendland<WendlandC6, 6, 2>();
    checkWendland<WendlandC6, 6, 3>();
}

TEST(KernelReferenceValues, SincShapeIsAPowerOfSinc) {
    for (const Real n : {3.0, 5.0, 7.5}) {
        const Sinc kernel(std::array<Real, 1>{n});
        for (int k = 1; k < 40; ++k) {
            const Real q = k * 0.05, h = 1.7;
            const Real x = 0.5 * pi * q;
            const Real w = kernel.sigma<2>() / (h * h) * std::pow(std::sin(x) / x, n);
            expectRel((evalOnDevice<Sinc, 2>(kernel, q * h, h).w), w, 1e-13, "W", q);
        }
        EXPECT_DOUBLE_EQ((evalOnDevice<Sinc, 3>(kernel, 0.0, 1.0).w), kernel.sigma<3>());
    }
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
    // Quartic, D = 1, h = 1: W(0) = (2.5⁴ − 5 · 1.5⁴ + 10 · 0.5⁴) / 24 = 14.375 / 24.
    EXPECT_DOUBLE_EQ((evalOnDevice<QuarticSpline, 1>(0.0, 1.0).w), 14.375 / 24);
    // Quintic, D = 1, h = 1: W(0) = (3⁵ − 6 · 2⁵ + 15) / 120 = 66 / 120.
    EXPECT_DOUBLE_EQ((evalOnDevice<QuinticSpline, 1>(0.0, 1.0).w), 66.0 / 120);
    // Wendland C2, D = 3, h = 1: W(0) = 21 / (16π); W(1) = 21/(16π) · (1/2)⁴ · 3.
    EXPECT_DOUBLE_EQ((evalOnDevice<WendlandC2, 3>(0.0, 1.0).w), 21 / (16 * pi));
    EXPECT_DOUBLE_EQ((evalOnDevice<WendlandC2, 3>(1.0, 1.0).w), 21 / (16 * pi) * 3 / 16);
}

}  // namespace
