/// \file
/// The Wendland kernels C2, C4 and C6 [Wendland 1995; Dehnen and Aly 2012], support radius 2h. With s = q/2 and
/// t = (1 − s)₊:
///   D = 2, 3:  C2  f = t⁴ (1 + 4s)                    σ = 7/(4π),   21/(16π)
///              C4  f = t⁶ (1 + 6s + 35s²/3)           σ = 9/(4π),   495/(256π)
///              C6  f = t⁸ (1 + 8s + 25s² + 32s³)      σ = 39/(14π), 1365/(512π)
///   D = 1:     C2  f = t³ (1 + 3s)                    σ = 5/8
///              C4  f = t⁵ (1 + 5s + 8s²)              σ = 3/4
///              C6  f = t⁷ (1 + 7s + 19s² + 21s³)      σ = 55/64
/// Every f′/q below is the factored derivative of f, a polynomial in q and t: no division by q.
#pragma once

#include <Kokkos_MathematicalConstants.hpp>

#include <array>

#include "kernels/radial_kernel.hpp"

namespace sphiros {

namespace detail {

/// t = (1 − q/2)₊.
KOKKOS_INLINE_FUNCTION Real wendlandT(Real q) { return positivePart(1 - Real(0.5) * q); }

/// t^N for a small compile-time N.
template <int N>
KOKKOS_INLINE_FUNCTION Real tPow(Real t) {
    return ipow<N>(t);
}

/// The Wendland shape of order K (2, 4 or 6) in dimension D: f and f′/q.
template <int K, int D>
struct WendlandShape {
    static_assert(K == 2 || K == 4 || K == 6);
    static_assert(D >= 1 && D <= 3);
    /// f(q).
    KOKKOS_FUNCTION static Real f(Real q) {
        const Real t = wendlandT(q);
        if constexpr (D == 1) {
            if constexpr (K == 2)
                return tPow<3>(t) * (1 + Real(1.5) * q);
            else if constexpr (K == 4)
                return tPow<5>(t) * (1 + q * (Real(2.5) + 2 * q));
            else
                return tPow<7>(t) * (1 + q * (Real(3.5) + q * (Real(4.75) + Real(2.625) * q)));
        } else {
            if constexpr (K == 2)
                return tPow<4>(t) * (1 + 2 * q);
            else if constexpr (K == 4)
                return tPow<6>(t) * (1 + q * (3 + Real(35.0 / 12.0) * q));
            else
                return tPow<8>(t) * (1 + q * (4 + q * (Real(6.25) + 4 * q)));
        }
    }
    /// f′(q)/q.
    KOKKOS_FUNCTION static Real fPrimeOverQ(Real q) {
        const Real t = wendlandT(q);
        if constexpr (D == 1) {
            if constexpr (K == 2)
                return -3 * tPow<2>(t);
            else if constexpr (K == 4)
                return Real(-3.5) * tPow<4>(t) * (1 + 2 * q);
            else
                return Real(-0.375) * tPow<6>(t) * (12 + q * (36 + 35 * q));
        } else {
            if constexpr (K == 2)
                return -5 * tPow<3>(t);
            else if constexpr (K == 4)
                return Real(-7.0 / 3.0) * tPow<5>(t) * (2 + 5 * q);
            else
                return Real(-2.75) * tPow<7>(t) * (2 + q * (7 + 8 * q));
        }
    }
};

/// σ_D of the Wendland kernel of order K.
template <int K, int D>
KOKKOS_INLINE_FUNCTION constexpr Real wendlandSigma() {
    static_assert(D >= 1 && D <= 3);
    constexpr Real pi = Kokkos::numbers::pi;
    if constexpr (D == 1)
        return K == 2 ? 5.0 / 8.0 : K == 4 ? 3.0 / 4.0 : 55.0 / 64.0;
    else if constexpr (D == 2)
        return K == 2 ? 7.0 / (4.0 * pi) : K == 4 ? 9.0 / (4.0 * pi) : 39.0 / (14.0 * pi);
    else
        return K == 2 ? 21.0 / (16.0 * pi) : K == 4 ? 495.0 / (256.0 * pi) : 1365.0 / (512.0 * pi);
}

/// The Wendland kernel of order K: W = σ_D / h^D · f(q), support radius 2h.
template <class Self, int K>
struct WendlandKernel : RadialKernel<Self> {
    static constexpr std::array<Param, 0> params{};  ///< no parameters
    static constexpr Real kappa = 2.0;               ///< the support radius in units of h

    /// σ_D (see the file comment).
    template <int D>
    KOKKOS_FUNCTION static constexpr Real sigma() {
        return wendlandSigma<K, D>();
    }
    /// f(q).
    template <int D>
    KOKKOS_FUNCTION static Real f(Real q) {
        return WendlandShape<K, D>::f(q);
    }
    /// f′(q)/q.
    template <int D>
    KOKKOS_FUNCTION static Real fPrimeOverQ(Real q) {
        return WendlandShape<K, D>::fPrimeOverQ(q);
    }
};

}  // namespace detail

/// The Wendland C2 kernel, support radius 2h.
struct WendlandC2 : detail::WendlandKernel<WendlandC2, 2> {
    static constexpr const char* name = "WendlandC2";  ///< the input's `type` is wendland_c2
    static constexpr Real default_eta = 1.5;           ///< η when solver.kernel.eta is left out
    WendlandC2()                      = default;       ///< the kernel has no state
    /// From the (empty) parameter values, as every extension type.
    explicit WendlandC2(const std::array<Real, 0>&) {}
};

/// The Wendland C4 kernel, support radius 2h.
struct WendlandC4 : detail::WendlandKernel<WendlandC4, 4> {
    static constexpr const char* name = "WendlandC4";  ///< the input's `type` is wendland_c4
    static constexpr Real default_eta = 1.8;           ///< η when solver.kernel.eta is left out
    WendlandC4()                      = default;       ///< the kernel has no state
    /// From the (empty) parameter values, as every extension type.
    explicit WendlandC4(const std::array<Real, 0>&) {}
};

/// The Wendland C6 kernel, support radius 2h.
struct WendlandC6 : detail::WendlandKernel<WendlandC6, 6> {
    static constexpr const char* name = "WendlandC6";  ///< the input's `type` is wendland_c6
    static constexpr Real default_eta = 1.8;           ///< η when solver.kernel.eta is left out
    WendlandC6()                      = default;       ///< the kernel has no state
    /// From the (empty) parameter values, as every extension type.
    explicit WendlandC6(const std::array<Real, 0>&) {}
};

static_assert(KernelType<WendlandC2>);
static_assert(KernelType<WendlandC4>);
static_assert(KernelType<WendlandC6>);

}  // namespace sphiros
