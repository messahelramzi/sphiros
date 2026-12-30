/// \file
/// Cubic B-spline kernel, κ = 2.
///
/// The textbook form (Monaghan and Lattanzio 1985) is
///   W = fac · (2/3 − q² + q³/2) for q ≤ 1,  fac/6 · (2 − q)³ for 1 < q ≤ 2,
///   fac = 1/h, 15/(7πh²), 3/(2πh³) for D = 1, 2, 3.
/// Here W = σ_D / h^D · f(q) with σ_D = (2/3) h^D fac = 2/3, 10/(7π), 1/π and
///   f(q) = (2 − q)₊³ / 4 − (1 − q)₊³,   (x)₊ = max(x, 0),
/// which equals 1 − 3q²/2 + 3q³/4 on [0, 1] and (2 − q)³/4 on [1, 2] without a branch (G-02).
/// ∂W/∂h = −σ_D / h^{D+1} · (D f + q f′).
///
/// Exactly 0 for r ≥ κh needs no support mask: 2h is exact in floating point, so r ≥ 2h gives
/// q = fl(r/h) ≥ 2, hence (2 − q)₊ = (1 − q)₊ = 0 and every term vanishes. This relies on correctly
/// rounded division (IEEE double on every Kokkos backend; not under fast-math approximate division).
#pragma once

#include <Kokkos_MathematicalConstants.hpp>
#include <Kokkos_MinMax.hpp>

#include <array>

#include "kernels/kernel_base.hpp"

namespace sphiros {

/// The cubic B-spline kernel W = σ_D / h^D · f(q), q = r/h, with support radius 2h.
struct CubicSpline : KernelBase<CubicSpline> {
    static constexpr const char* name = "CubicSpline";  ///< the input's `type` is cubic_spline
    static constexpr std::array<Param, 0> params{};     ///< no parameters
    static constexpr Real kappa       = 2.0;            ///< the support radius in units of h
    static constexpr Real default_eta = 1.2;            ///< η when solver.kernel.eta is left out

    /// The normalisation σ_D: 2/3, 10/(7π), 1/π for D = 1, 2, 3.
    template <int D>
    KOKKOS_FUNCTION static constexpr Real sigma() {
        static_assert(D >= 1 && D <= 3);
        if constexpr (D == 1)
            return 2.0 / 3.0;
        else if constexpr (D == 2)
            return 10.0 / (7.0 * Kokkos::numbers::pi);
        else
            return 1.0 / Kokkos::numbers::pi;
    }

    CubicSpline() = default;  ///< the kernel has no state
    /// From the (empty) parameter values, as every extension type.
    explicit CubicSpline(const std::array<Real, 0>&) {}

    /// W at distance r with smoothing length h; exactly 0 for r ≥ 2h.
    template <int D>
    KOKKOS_FUNCTION Real WImpl(Real r, Real h) const {
        const Real q = r / h;
        return sigma<D>() / detail::ipow<D>(h) * f(q);
    }
    /// F = σ_D / h^{D+2} · f′(q)/q, with f′/q = −3 + 9q/4 on [0, 1) (finite at q = 0, no division) and
    /// −3(2 − q)²/(4q) on [1, 2); the two arms are blended by a mask.
    template <int D>
    KOKKOS_FUNCTION Real gradWFactorImpl(Real r, Real h) const {
        const Real q         = r / h;
        const Real two_minus = twoMinusQ(q);
        const Real inner     = Real(-3) + Real(2.25) * q;
        const Real outer     = Real(-0.75) * two_minus * two_minus / Kokkos::max(q, Real(1));
        const Real inner_arm = static_cast<Real>(q < 1);
        const Real fprime_q  = inner_arm * inner + (1 - inner_arm) * outer;
        return sigma<D>() / detail::ipow<D + 2>(h) * fprime_q;
    }
    /// ∂W/∂h = −σ_D / h^{D+1} · (D f + q f′), for the grad-h factor Ω.
    template <int D>
    KOKKOS_FUNCTION Real dWdhImpl(Real r, Real h) const {
        const Real q = r / h;
        return -sigma<D>() / detail::ipow<D + 1>(h) * (D * f(q) + q * fPrime(q));
    }

   private:
    /// (2 − q)₊.
    KOKKOS_FUNCTION static Real twoMinusQ(Real q) { return Kokkos::max(2 - q, Real(0)); }
    /// (1 − q)₊.
    KOKKOS_FUNCTION static Real oneMinusQ(Real q) { return Kokkos::max(1 - q, Real(0)); }

    /// f(q) = (2 − q)₊³ / 4 − (1 − q)₊³.
    KOKKOS_FUNCTION static Real f(Real q) {
        const Real two_minus = twoMinusQ(q);
        const Real one_minus = oneMinusQ(q);
        return Real(0.25) * two_minus * two_minus * two_minus - one_minus * one_minus * one_minus;
    }
    /// f′(q) = −3(2 − q)₊² / 4 + 3(1 − q)₊².
    KOKKOS_FUNCTION static Real fPrime(Real q) {
        const Real two_minus = twoMinusQ(q);
        const Real one_minus = oneMinusQ(q);
        return Real(-0.75) * two_minus * two_minus + 3 * one_minus * one_minus;
    }
};

static_assert(KernelType<CubicSpline>);

}  // namespace sphiros
