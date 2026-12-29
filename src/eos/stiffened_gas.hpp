/// \file
/// Stiffened gas EOS: p = (γ−1)ρ eint − γp∞, clamped below at pcutoff; c = √(γ(p+p∞)/ρ).
#pragma once

#include <Kokkos_MathematicalFunctions.hpp>
#include <Kokkos_MinMax.hpp>

#include <array>

#include "eos/eos_base.hpp"

namespace sphiros {

/// The stiffened gas: p = max((γ−1)ρ eint − γp∞, pcutoff), c = √(γ(p+p∞)/ρ). pcutoff must be >= −pinf, or
/// c is the square root of a negative number.
struct StiffenedGas : EOSBase<StiffenedGas> {
    static constexpr const char* name = "StiffenedGas";  ///< the input's `type`
    /// The input keys: `gamma`, `pinf`, and `pcutoff` (default 0).
    static constexpr std::array<Param, 3> params{{required("gamma"), required("pinf"), optional("pcutoff", 0.0)}};

    Real gamma   = 0;  ///< the ratio of specific heats γ
    Real pinf    = 0;  ///< the stiffening pressure p∞
    Real pcutoff = 0;  ///< the lowest pressure returned

    StiffenedGas() = default;  ///< unset parameters (all 0)
    /// Values in the order of `params`.
    explicit StiffenedGas(const std::array<Real, params.size()>& values)
        : gamma(values[0]), pinf(values[1]), pcutoff(values[2]) {}

    /// Pressure and speed of sound at density rho and specific internal energy eint.
    KOKKOS_FUNCTION PressureSound evalImpl(Real rho, Real eint) const {
        const Real p = Kokkos::max((gamma - 1) * rho * eint - gamma * pinf, pcutoff);
        return {p, Kokkos::sqrt(gamma * (p + pinf) / rho)};
    }
    /// The specific internal energy giving pressure p at density rho (the inverse of evalImpl's p); the
    /// current energy is not needed.
    KOKKOS_FUNCTION Real energyFromPressureImpl(Real rho, Real p, Real /*eint*/) const {
        return (p + gamma * pinf) / ((gamma - 1) * rho);
    }
};

static_assert(EOSType<StiffenedGas>);

}  // namespace sphiros
