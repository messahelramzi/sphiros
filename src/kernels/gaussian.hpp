/// \file
/// Gaussian kernel, truncated at κ = 3 and renormalised over that support.
///
/// σ_D = 1 / Z_D with Z_D = ∫_{q<3} exp(−q²) dV, in place of the untruncated π^{−D/2}, so W integrates
/// to exactly 1 over its support:
///   W = σ_D / h^D · exp(−q²),   F = −2 σ_D / h^{D+2} · exp(−q²),   ∂W/∂h = σ_D / h^{D+1} · exp(−q²) (2q² − D).
#pragma once

#include <Kokkos_MathematicalFunctions.hpp>

#include <array>

#include "kernels/kernel_base.hpp"

namespace sphiros {

/// The Gaussian kernel W = σ_D / h^D · exp(−q²), q = r/h, truncated at 3h and renormalised over that
/// support.
struct Gaussian : KernelBase<Gaussian> {
    static constexpr const char* name = "Gaussian";  ///< the input's `type` is gaussian
    static constexpr std::array<Param, 0> params{};  ///< no parameters
    static constexpr Real kappa       = 3.0;         ///< the support radius in units of h
    static constexpr Real default_eta = 1.2;         ///< η when solver.kernel.eta is left out

    /// 1 / Z_D: Z_1 = √π erf 3, Z_2 = π (1 − e⁻⁹), Z_3 = π^{3/2} erf 3 − 6π e⁻⁹ (erf is not constexpr,
    /// so the values are literals; kernel_reference_values.cpp recomputes them).
    template <int D>
    KOKKOS_FUNCTION static constexpr Real sigma() {
        static_assert(D >= 1 && D <= 3);
        if constexpr (D == 1)
            return 0.5642020470513833;
        else if constexpr (D == 2)
            return 0.3183491735929349;
        else
            return 0.17966614821808718;
    }

    Gaussian() = default;  ///< the kernel has no state
    /// From the (empty) parameter values, as every extension type.
    explicit Gaussian(const std::array<Real, 0>&) {}

    /// W at distance r with smoothing length h; exactly 0 for r ≥ 3h.
    template <int D>
    KOKKOS_FUNCTION Real WImpl(Real r, Real h) const {
        return maskedExp<D>(r, h) / detail::ipow<D>(h);
    }
    /// F of ∇W = F · x_ij: −2 σ_D / h^{D+2} · exp(−q²).
    template <int D>
    KOKKOS_FUNCTION Real gradWFactorImpl(Real r, Real h) const {
        return -2 * maskedExp<D>(r, h) / detail::ipow<D + 2>(h);
    }
    /// ∂W/∂h = σ_D / h^{D+1} · exp(−q²) (2q² − D), for the grad-h factor Ω.
    template <int D>
    KOKKOS_FUNCTION Real dWdhImpl(Real r, Real h) const {
        const Real q = r / h;
        return maskedExp<D>(r, h) / detail::ipow<D + 1>(h) * (2 * q * q - D);
    }

   private:
    /// σ_D exp(−q²) inside the support (r < κh), exactly 0 at and beyond it.
    template <int D>
    KOKKOS_FUNCTION static Real maskedExp(Real r, Real h) {
        const Real q = r / h;
        return detail::supportMask(r, kappa * h) * sigma<D>() * Kokkos::exp(-q * q);
    }
};

static_assert(KernelType<Gaussian>);

}  // namespace sphiros
