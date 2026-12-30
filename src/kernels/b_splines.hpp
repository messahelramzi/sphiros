/// \file
/// The quartic (M5) and quintic (M6) B-spline kernels, in the forms of Price (2012), with (x)₊ = max(x, 0):
///   M5: f(q) = (5/2 − q)₊⁴ − 5 (3/2 − q)₊⁴ + 10 (1/2 − q)₊⁴,            κ = 5/2,
///       σ_D = 1/24, 96/(1199π), 1/(20π) for D = 1, 2, 3;
///   M6: f(q) = (3 − q)₊⁵ − 6 (2 − q)₊⁵ + 15 (1 − q)₊⁵,                   κ = 3,
///       σ_D = 1/120, 7/(478π), 1/(120π).
/// Each sum is the piecewise polynomial without a branch (G-02). f′/q is a polynomial on the innermost
/// piece (finite at q = 0); beyond it the sum of the pieces' f′ is divided by q, which is at least that
/// piece's edge there; a 0/1 mask blends the two.
#pragma once

#include <Kokkos_MathematicalConstants.hpp>
#include <Kokkos_MinMax.hpp>

#include <array>

#include "kernels/radial_kernel.hpp"

namespace sphiros {

/// The quartic B-spline (M5) W = σ_D / h^D · f(q), support radius 5h/2.
struct QuarticSpline : RadialKernel<QuarticSpline> {
    static constexpr const char* name = "QuarticSpline";  ///< the input's `type` is quartic_spline
    static constexpr std::array<Param, 0> params{};       ///< no parameters
    static constexpr Real kappa       = 2.5;              ///< the support radius in units of h
    static constexpr Real default_eta = 1.2;              ///< η when solver.kernel.eta is left out

    /// σ_D: 1/24, 96/(1199π), 1/(20π) for D = 1, 2, 3.
    template <int D>
    KOKKOS_FUNCTION static constexpr Real sigma() {
        static_assert(D >= 1 && D <= 3);
        if constexpr (D == 1)
            return 1.0 / 24.0;
        else if constexpr (D == 2)
            return 96.0 / (1199.0 * Kokkos::numbers::pi);
        else
            return 1.0 / (20.0 * Kokkos::numbers::pi);
    }

    QuarticSpline() = default;  ///< the kernel has no state
    /// From the (empty) parameter values, as every extension type.
    explicit QuarticSpline(const std::array<Real, 0>&) {}

    /// f(q) = (5/2 − q)₊⁴ − 5 (3/2 − q)₊⁴ + 10 (1/2 − q)₊⁴.
    template <int D>
    KOKKOS_FUNCTION static Real f(Real q) {
        return pow4(detail::positivePart(2.5 - q)) - 5 * pow4(detail::positivePart(1.5 - q)) +
               10 * pow4(detail::positivePart(0.5 - q));
    }
    /// f′/q: 24q² − 30 on [0, 1/2); −4[(5/2 − q)₊³ − 5 (3/2 − q)₊³ + 10 (1/2 − q)₊³] / q beyond.
    template <int D>
    KOKKOS_FUNCTION static Real fPrimeOverQ(Real q) {
        const Real inner     = 24 * q * q - 30;
        const Real fprime    = -4 * (pow3(detail::positivePart(2.5 - q)) - 5 * pow3(detail::positivePart(1.5 - q)) +
                                     10 * pow3(detail::positivePart(0.5 - q)));
        const Real outer     = fprime / Kokkos::max(q, Real(0.5));
        const Real inner_arm = static_cast<Real>(q < 0.5);
        return inner_arm * inner + (1 - inner_arm) * outer;
    }

   private:
    /// x³.
    KOKKOS_FUNCTION static Real pow3(Real x) { return x * x * x; }
    /// x⁴.
    KOKKOS_FUNCTION static Real pow4(Real x) { return x * x * x * x; }
};

/// The quintic B-spline (M6) W = σ_D / h^D · f(q), support radius 3h.
struct QuinticSpline : RadialKernel<QuinticSpline> {
    static constexpr const char* name = "QuinticSpline";  ///< the input's `type` is quintic_spline
    static constexpr std::array<Param, 0> params{};       ///< no parameters
    static constexpr Real kappa       = 3.0;              ///< the support radius in units of h
    static constexpr Real default_eta = 1.2;              ///< η when solver.kernel.eta is left out

    /// σ_D: 1/120, 7/(478π), 1/(120π) for D = 1, 2, 3.
    template <int D>
    KOKKOS_FUNCTION static constexpr Real sigma() {
        static_assert(D >= 1 && D <= 3);
        if constexpr (D == 1)
            return 1.0 / 120.0;
        else if constexpr (D == 2)
            return 7.0 / (478.0 * Kokkos::numbers::pi);
        else
            return 1.0 / (120.0 * Kokkos::numbers::pi);
    }

    QuinticSpline() = default;  ///< the kernel has no state
    /// From the (empty) parameter values, as every extension type.
    explicit QuinticSpline(const std::array<Real, 0>&) {}

    /// f(q) = (3 − q)₊⁵ − 6 (2 − q)₊⁵ + 15 (1 − q)₊⁵.
    template <int D>
    KOKKOS_FUNCTION static Real f(Real q) {
        return pow5(detail::positivePart(3 - q)) - 6 * pow5(detail::positivePart(2 - q)) +
               15 * pow5(detail::positivePart(1 - q));
    }
    /// f′/q: −10(5q³ − 12q² + 12) on [0, 1); −5[(3 − q)₊⁴ − 6 (2 − q)₊⁴ + 15 (1 − q)₊⁴] / q beyond.
    template <int D>
    KOKKOS_FUNCTION static Real fPrimeOverQ(Real q) {
        const Real inner     = -10 * ((5 * q - 12) * q * q + 12);
        const Real fprime    = -5 * (pow4(detail::positivePart(3 - q)) - 6 * pow4(detail::positivePart(2 - q)) +
                                     15 * pow4(detail::positivePart(1 - q)));
        const Real outer     = fprime / Kokkos::max(q, Real(1));
        const Real inner_arm = static_cast<Real>(q < 1);
        return inner_arm * inner + (1 - inner_arm) * outer;
    }

   private:
    /// x⁴.
    KOKKOS_FUNCTION static Real pow4(Real x) { return x * x * x * x; }
    /// x⁵.
    KOKKOS_FUNCTION static Real pow5(Real x) { return x * x * x * x * x; }
};

static_assert(KernelType<QuarticSpline>);
static_assert(KernelType<QuinticSpline>);

}  // namespace sphiros
