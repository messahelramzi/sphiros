/// \file
/// JWL EOS of detonation products: p = F·(A(1 − ω/(R₁V))e^{−R₁V} + B(1 − ω/(R₂V))e^{−R₂V} + ωρ eint), V = ρ₀/ρ,
/// with an optional burn fraction F.
#pragma once

#include <Kokkos_MathematicalFunctions.hpp>
#include <Kokkos_MinMax.hpp>

#include <array>

#include "eos/burn_fraction.hpp"
#include "eos/eos_base.hpp"

namespace sphiros {

/// The Jones–Wilkins–Lee EOS: p = F·(g(V) + ωρ eint) with g(V) = A(1 − ω/(R₁V))e^{−R₁V} + B(1 − ω/(R₂V))e^{−R₂V}
/// and V = ρ₀/ρ the relative volume. F is the burn fraction (burn_fraction.hpp), 1 unless `v_cj` < 1.
/// c² = ∂p/∂ρ|_eint + (p/ρ²) ∂p/∂eint|_ρ = F(ω eint − (V/ρ)g'(V)) + F'·(g + ωρ eint) + F²ω(g + ωρ eint)/ρ,
/// clamped at 0.
struct JWL : EOSBase<JWL> {
    static constexpr const char* name = "JWL";  ///< the input's `type`
    /// The input keys: `rho0`, `A`, `B`, `R1`, `R2`, `omega` and `v_cj` (default 1: no burn fraction).
    static constexpr std::array<Param, 7> params{{required("rho0"), required("A"), required("B"), required("R1"),
                                                  required("R2"), required("omega"), optional("v_cj", 1.0)}};

    Real rho0  = 0;      ///< the explosive's initial density ρ₀
    Real A     = 0;      ///< the first pressure coefficient
    Real B     = 0;      ///< the second pressure coefficient
    Real R1    = 0;      ///< the first decay rate R₁
    Real R2    = 0;      ///< the second decay rate R₂
    Real omega = 0;      ///< the Grüneisen coefficient ω
    BurnFraction burn;  ///< F, from `v_cj`

    JWL() = default;  ///< unset parameters (all 0)
    /// Values in the order of `params`.
    explicit JWL(const std::array<Real, params.size()>& values)
        : rho0(values[0]),
          A(values[1]),
          B(values[2]),
          R1(values[3]),
          R2(values[4]),
          omega(values[5]),
          burn(values[6]) {}

    /// Pressure and speed of sound at density rho and specific internal energy eint.
    KOKKOS_FUNCTION PressureSound evalImpl(Real rho, Real eint) const {
        const Real v  = rho0 / rho;
        const Real e1 = A * Kokkos::exp(-R1 * v), e2 = B * Kokkos::exp(-R2 * v);
        const Real g  = cold(v);
        const Real dg_dv =
            e1 * (omega / (R1 * v * v) - R1 + omega / v) + e2 * (omega / (R2 * v * v) - R2 + omega / v);
        const Real products = g + omega * rho * eint;   // the products' pressure, before F
        const Real dp_drho  = omega * eint - v / rho * dg_dv;  // ∂/∂ρ at fixed eint (dV/dρ = −V/ρ)
        const BurnValue f   = burn.at(v, rho);
        const Real c2       = f.F * dp_drho + f.dF_drho * products + f.F * f.F * omega * products / rho;
        return {f.F * products, Kokkos::sqrt(Kokkos::max(c2, Real(0)))};
    }
    /// The specific internal energy giving pressure p at density rho; where F = 0 (unburnt) p is 0 for
    /// every energy, and the current energy eint is kept.
    KOKKOS_FUNCTION Real energyFromPressureImpl(Real rho, Real p, Real eint) const {
        const Real v     = rho0 / rho;
        const Real F     = burn.at(v, rho).F;
        const Real burnt = Real(F > 0);
        return burnt * (p / (F + (1 - burnt)) - cold(v)) / (omega * rho) + (1 - burnt) * eint;
    }

   private:
    /// g(V) = A(1 − ω/(R₁V))e^{−R₁V} + B(1 − ω/(R₂V))e^{−R₂V}, the part of p that does not depend on eint.
    KOKKOS_FUNCTION Real cold(Real v) const {
        return A * Kokkos::exp(-R1 * v) * (1 - omega / (R1 * v)) + B * Kokkos::exp(-R2 * v) * (1 - omega / (R2 * v));
    }
};

static_assert(EOSType<JWL>);

}  // namespace sphiros
