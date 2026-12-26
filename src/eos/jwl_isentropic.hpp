/// \file
/// JWL along the Chapman–Jouguet isentrope: p = F·(A e^{−R₁V} + B e^{−R₂V} + C V^{−(1+ω)}), V = ρ₀/ρ, with
/// an optional burn fraction F (spec §4.1).
#pragma once

#include <Kokkos_MathematicalFunctions.hpp>
#include <Kokkos_MinMax.hpp>

#include <array>

#include "eos/burn_fraction.hpp"
#include "eos/eos_base.hpp"

namespace sphiros {

/// The JWL isentrope through the CJ state: p = F·p_s(V) with p_s = A e^{−R₁V} + B e^{−R₂V} + C V^{−(1+ω)} and
/// V = ρ₀/ρ. Barotropic: p does not depend on the internal energy. F is the burn fraction
/// (burn_fraction.hpp), 1 unless `v_cj` < 1. c² = F dp_s/dρ + F' p_s, clamped at 0, with
/// dp_s/dρ = (V/ρ)(AR₁e^{−R₁V} + BR₂e^{−R₂V} + C(1+ω)V^{−(2+ω)}).
struct JWLIsentropic : EOSBase<JWLIsentropic> {
    static constexpr const char* name = "JWLIsentropic";  ///< the input's `type`
    /// The input keys: `rho0`, `A`, `B`, `C`, `R1`, `R2`, `omega` and `v_cj` (default 1: no burn fraction).
    static constexpr std::array<Param, 8> params{{required("rho0"), required("A"), required("B"), required("C"),
                                                  required("R1"), required("R2"), required("omega"),
                                                  optional("v_cj", 1.0)}};

    Real rho0  = 0;      ///< the explosive's initial density ρ₀
    Real A     = 0;      ///< the first pressure coefficient
    Real B     = 0;      ///< the second pressure coefficient
    Real C     = 0;      ///< the power-law coefficient
    Real R1    = 0;      ///< the first decay rate R₁
    Real R2    = 0;      ///< the second decay rate R₂
    Real omega = 0;      ///< the Grüneisen coefficient ω
    BurnFraction burn;  ///< F, from `v_cj`

    JWLIsentropic() = default;  ///< unset parameters (all 0)
    /// Values in the order of `params`.
    explicit JWLIsentropic(const std::array<Real, params.size()>& values)
        : rho0(values[0]),
          A(values[1]),
          B(values[2]),
          C(values[3]),
          R1(values[4]),
          R2(values[5]),
          omega(values[6]),
          burn(values[7]) {}

    /// Pressure and speed of sound at density rho; the internal energy is not used.
    KOKKOS_FUNCTION PressureSound evalImpl(Real rho, Real /*u*/) const {
        const Real v     = rho0 / rho;
        const Real e1    = A * Kokkos::exp(-R1 * v), e2 = B * Kokkos::exp(-R2 * v);
        const Real power = C * Kokkos::pow(v, -(1 + omega));
        const Real ps    = e1 + e2 + power;
        const Real dps_drho = v / rho * (R1 * e1 + R2 * e2 + (1 + omega) * power / v);
        const BurnValue f   = burn.at(v, rho);
        const Real c2       = f.F * dps_drho + f.dF_drho * ps;
        return {f.F * ps, Kokkos::sqrt(Kokkos::max(c2, Real(0)))};
    }
    /// p does not depend on the energy: the current energy u is kept.
    KOKKOS_FUNCTION Real energyFromPressureImpl(Real /*rho*/, Real /*p*/, Real u) const { return u; }
};

static_assert(EOSType<JWLIsentropic>);

}  // namespace sphiros
