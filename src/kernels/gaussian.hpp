// Gaussian kernel, truncated at κ = 3 and renormalised over that support (spec §4.3, defect #4).
//
// Same shape and derivatives as the Fortran (comp_sph_fortran/source/kernel.f90, skf = 1: wij, dwdxi,
// dwdhi), with σ_D = 1 / Z_D, Z_D = ∫_{q<3} exp(−q²) dV, in place of the Fortran π^{−D/2}:
//   W = σ_D / h^D · exp(−q²),   F = −2 σ_D / h^{D+2} · exp(−q²),   ∂W/∂h = σ_D / h^{D+1} · exp(−q²) (2q² − D).
#pragma once

#include <Kokkos_MathematicalFunctions.hpp>

#include <array>

#include "kernels/kernel_base.hpp"

namespace sphiros {

struct Gaussian : KernelBase<Gaussian> {
    static constexpr const char* name = "Gaussian";
    static constexpr std::array<Param, 0> params{};
    static constexpr Real kappa = 3.0;

    /// 1 / Z_D: Z_1 = √π erf 3, Z_2 = π (1 − e⁻⁹), Z_3 = π^{3/2} erf 3 − 6π e⁻⁹ (erf is not constexpr,
    /// so the values are literals; kernel_fortran_parity.cpp recomputes them).
    template <int D>
    KOKKOS_FUNCTION static constexpr Real sigma() {
        static_assert(D >= 1 && D <= 3);
        if constexpr (D == 1) return 0.5642020470513833;
        else if constexpr (D == 2) return 0.3183491735929349;
        else return 0.17966614821808718;
    }

    Gaussian() = default;
    explicit Gaussian(const std::array<Real, 0>&) {}

    template <int D>
    KOKKOS_FUNCTION Real WImpl(Real r, Real h) const {
        return maskedExp<D>(r, h) / detail::ipow<D>(h);
    }
    template <int D>
    KOKKOS_FUNCTION Real gradWFactorImpl(Real r, Real h) const {
        return -2 * maskedExp<D>(r, h) / detail::ipow<D + 2>(h);
    }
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
