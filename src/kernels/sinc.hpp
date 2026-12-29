/// \file
/// The Sinc kernel family (Cabezón, García-Senz and Relaño 2008): a power n of the sinc function,
///   f(q) = S(x)ⁿ,  S(x) = sin x / x,  x = πq/2,  support radius 2h,
/// the exponent n (input `n`, at least 2, default 5) setting its sharpness. σ_D = 1 / (S_D ∫₀² f q^{D−1} dq),
/// S_D the area of the unit sphere, has no closed form in n: the constructor integrates it on the host
/// (composite Simpson, 2·10⁴ intervals; relative error below 1e-12). The kernel is still a plain normalised
/// kernel, not a renormalisation over particles.
///   f′/q = n Sⁿ⁻¹ (π²/4) g(x),  g(x) = (x cos x − sin x)/x³,
/// g by its Taylor series for x < 1/4, where the closed form cancels, and by the closed form beyond; a 0/1
/// mask blends them (G-02). Sⁿ and Sⁿ⁻¹ take S clamped at 0, so a non-integer n is safe at the edge.
#pragma once

#include <Kokkos_MathematicalConstants.hpp>
#include <Kokkos_MathematicalFunctions.hpp>
#include <Kokkos_MinMax.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

#include "kernels/radial_kernel.hpp"

namespace sphiros {

/// The Sinc kernel W = σ_D(n) / h^D · S(πq/2)ⁿ, support radius 2h.
struct Sinc : RadialKernel<Sinc> {
    static constexpr const char* name = "Sinc";  ///< the input's `type` is sinc
    /// The exponent n (at least 2, so the gradient vanishes at the edge), 5 when left out.
    static constexpr std::array<Param, 1> params{{optionalAtLeast("n", 5.0, 2.0)}};
    static constexpr Real kappa = 2.0;        ///< the support radius in units of h
    static constexpr Real default_eta = 1.2;  ///< η when solver.kernel.eta is left out

    /// With the default exponent n = 5.
    Sinc() : Sinc(std::array<Real, 1>{5.0}) {}
    /// From the exponent n; integrates σ_D for D = 1, 2, 3 (host only).
    explicit Sinc(const std::array<Real, 1>& values) : n_(values[0]) {
        for (int d = 1; d <= 3; ++d) sigma_[d - 1] = 1 / (sphereArea(d) * shapeMoment(d));
    }

    /// The exponent n.
    KOKKOS_FUNCTION Real exponent() const { return n_; }
    /// σ_D, integrated at construction.
    template <int D>
    KOKKOS_FUNCTION Real sigma() const {
        static_assert(D >= 1 && D <= 3);
        return sigma_[D - 1];
    }
    /// f = S(πq/2)ⁿ.
    template <int D>
    KOKKOS_FUNCTION Real f(Real q) const {
        return Kokkos::pow(clampedS(halfPi() * q), n_);
    }
    /// f′/q = n Sⁿ⁻¹ (π²/4) g(πq/2).
    template <int D>
    KOKKOS_FUNCTION Real fPrimeOverQ(Real q) const {
        const Real x = halfPi() * q;
        return n_ * Kokkos::pow(clampedS(x), n_ - 1) * halfPi() * halfPi() * g(x);
    }

   private:
    Real n_;               ///< the exponent
    Real sigma_[3] = {};  ///< σ_1, σ_2, σ_3 (a C array: std::array's operator[] is host-only in CUDA)

    /// π/2.
    KOKKOS_FUNCTION static constexpr Real halfPi() { return 0.5 * Kokkos::numbers::pi; }
    /// max(sin x / x, 0), 1 at x = 0 (x is never negative).
    KOKKOS_FUNCTION static Real clampedS(Real x) {
        const Real xs = Kokkos::max(x, Real(1.0e-300));
        return Kokkos::max(Kokkos::sin(xs) / xs, Real(0));
    }
    /// g(x) = (x cos x − sin x)/x³: −1/3 + x²/30 − x⁴/840 + x⁶/45360 − x⁸/3991680 for x < 1/4.
    KOKKOS_FUNCTION static Real g(Real x) {
        const Real x2     = x * x;
        const Real series = Real(-1.0 / 3.0) +
                            x2 * (Real(1.0 / 30.0) + x2 * (Real(-1.0 / 840.0) +
                                                           x2 * (Real(1.0 / 45360.0) + x2 * Real(-1.0 / 3991680.0))));
        const Real xs     = Kokkos::max(x, Real(0.25));
        const Real closed = (xs * Kokkos::cos(xs) - Kokkos::sin(xs)) / (xs * xs * xs);
        const Real small  = static_cast<Real>(x < 0.25);
        return small * series + (1 - small) * closed;
    }

    /// The area of the unit sphere in d dimensions (2 points in 1D).
    static Real sphereArea(int d) { return d == 1 ? 2.0 : d == 2 ? 2.0 * std::numbers::pi : 4.0 * std::numbers::pi; }
    /// ∫₀² S(πq/2)ⁿ q^{d−1} dq, by the composite Simpson rule (host).
    Real shapeMoment(int d) const {
        constexpr int intervals = 20000;
        const double step       = 2.0 / intervals;
        double sum              = 0;
        for (int i = 0; i <= intervals; ++i) {
            const double q      = i * step;
            const double x      = 0.5 * std::numbers::pi * q;
            const double s      = i == 0 ? 1.0 : std::max(std::sin(x) / x, 0.0);
            const double weight = (i == 0 || i == intervals) ? 1.0 : (i % 2 ? 4.0 : 2.0);
            sum += weight * std::pow(s, n_) * std::pow(q, d - 1);
        }
        return sum * step / 3;
    }
};

static_assert(KernelType<Sinc>);

}  // namespace sphiros
