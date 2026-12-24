// Ideal gas EOS: p = (γ−1)ρu, clamped below at pcutoff; c = √(γp/ρ) (spec §4.1).
#pragma once

#include <Kokkos_MathematicalFunctions.hpp>
#include <Kokkos_MinMax.hpp>

#include <array>

#include "eos/eos_base.hpp"

namespace sphiros {

struct IdealGas : EOSBase<IdealGas> {
    static constexpr const char* name = "IdealGas";
    static constexpr std::array<Param, 2> params{{required("gamma"), optional("pcutoff", 0.0)}};

    Real gamma   = 0;
    Real pcutoff = 0;

    IdealGas() = default;
    /// Values in the order of `params`.
    explicit IdealGas(const std::array<Real, params.size()>& values) : gamma(values[0]), pcutoff(values[1]) {}

    KOKKOS_FUNCTION PressureSound evalImpl(Real rho, Real u) const {
        const Real p = Kokkos::max((gamma - 1) * rho * u, pcutoff);
        return {p, Kokkos::sqrt(gamma * p / rho)};
    }
    KOKKOS_FUNCTION Real energyFromPressureImpl(Real rho, Real p) const { return p / ((gamma - 1) * rho); }
};

static_assert(EOSType<IdealGas>);

}  // namespace sphiros
