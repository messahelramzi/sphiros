/// \file
/// Ideal gas EOS: p = (γ−1)ρ eint, clamped below at pcutoff; c = √(γp/ρ).
#pragma once

#include <Kokkos_MathematicalFunctions.hpp>
#include <Kokkos_MinMax.hpp>

#include <array>

#include "eos/eos_base.hpp"

namespace sphiros {

/// The ideal gas: p = max((γ−1)ρ eint, pcutoff), c = √(γp/ρ).
struct IdealGas : EOSBase<IdealGas> {
    static constexpr const char* name = "IdealGas";  ///< the input's `type`
    /// The input keys: `gamma`, and `pcutoff` (default 0).
    static constexpr std::array<Param, 2> params{{required("gamma"), optional("pcutoff", 0.0)}};

    Real gamma   = 0;  ///< the ratio of specific heats γ
    Real pcutoff = 0;  ///< the lowest pressure returned

    IdealGas() = default;  ///< unset parameters (all 0)
    /// Values in the order of `params`.
    explicit IdealGas(const std::array<Real, params.size()>& values) : gamma(values[0]), pcutoff(values[1]) {}

    /// Pressure and speed of sound at density rho and specific internal energy eint.
    KOKKOS_FUNCTION PressureSound evalImpl(Real rho, Real eint) const {
        const Real p = Kokkos::max((gamma - 1) * rho * eint, pcutoff);
        return {p, Kokkos::sqrt(gamma * p / rho)};
    }
    /// The specific internal energy giving pressure p at density rho (the inverse of evalImpl's p); the
    /// current energy is not needed.
    KOKKOS_FUNCTION Real energyFromPressureImpl(Real rho, Real p, Real /*eint*/) const {
        return p / ((gamma - 1) * rho);
    }
};

static_assert(EOSType<IdealGas>);

}  // namespace sphiros
