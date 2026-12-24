// Stiffened gas EOS: p = (γ−1)ρu − γp∞, clamped below at pcutoff; c = √(γ(p+p∞)/ρ) (spec §4.1, §14).
#pragma once

#include <Kokkos_MathematicalFunctions.hpp>
#include <Kokkos_MinMax.hpp>

#include <array>

#include "eos/eos_base.hpp"

namespace sphiros {

/// pcutoff must be >= −pinf, or c is the square root of a negative number.
struct StiffenedGas : EOSBase<StiffenedGas> {
    static constexpr const char* name = "StiffenedGas";
    static constexpr std::array<Param, 3> params{{required("gamma"), required("pinf"), optional("pcutoff", 0.0)}};

    Real gamma   = 0;
    Real pinf    = 0;
    Real pcutoff = 0;

    StiffenedGas() = default;
    /// Values in the order of `params`.
    explicit StiffenedGas(const std::array<Real, params.size()>& values)
        : gamma(values[0]), pinf(values[1]), pcutoff(values[2]) {}

    KOKKOS_FUNCTION PressureSound evalImpl(Real rho, Real u) const {
        const Real p = Kokkos::max((gamma - 1) * rho * u - gamma * pinf, pcutoff);
        return {p, Kokkos::sqrt(gamma * (p + pinf) / rho)};
    }
    KOKKOS_FUNCTION Real energyFromPressureImpl(Real rho, Real p) const {
        return (p + gamma * pinf) / ((gamma - 1) * rho);
    }
};

static_assert(EOSType<StiffenedGas>);

}  // namespace sphiros
