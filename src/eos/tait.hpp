/// \file
/// Tait EOS: p = B((ρ/ρ₀)^γ − 1) + A, clamped below at pcutoff; c = √(γB(ρ/ρ₀)^γ/ρ) (spec §4.1).
#pragma once

#include <Kokkos_MathematicalFunctions.hpp>
#include <Kokkos_MinMax.hpp>

#include <array>

#include "eos/eos_base.hpp"

namespace sphiros {

/// The Tait EOS of a weakly compressible liquid: p = max(B((ρ/ρ₀)^γ − 1) + A, pcutoff). Barotropic: p
/// does not depend on the internal energy. c is that of the unclamped p, √(γB(ρ/ρ₀)^γ/ρ), so a clamped
/// Particle still carries sound.
struct Tait : EOSBase<Tait> {
    static constexpr const char* name = "Tait";  ///< the input's `type`
    /// The input keys: `rho0`, `B`, `gamma`, `A` (default 0) and `pcutoff` (default 0).
    static constexpr std::array<Param, 5> params{
        {required("rho0"), required("B"), required("gamma"), optional("A", 0.0), optional("pcutoff", 0.0)}};

    Real rho0    = 0;  ///< the reference density ρ₀
    Real B       = 0;  ///< the stiffness B
    Real gamma   = 0;  ///< the exponent γ
    Real A       = 0;  ///< the pressure A at ρ₀
    Real pcutoff = 0;  ///< the lowest pressure returned

    Tait() = default;  ///< unset parameters (all 0)
    /// Values in the order of `params`.
    explicit Tait(const std::array<Real, params.size()>& values)
        : rho0(values[0]), B(values[1]), gamma(values[2]), A(values[3]), pcutoff(values[4]) {}

    /// Pressure and speed of sound at density rho; the internal energy is not used.
    KOKKOS_FUNCTION PressureSound evalImpl(Real rho, Real /*u*/) const {
        const Real stiff = B * Kokkos::pow(rho / rho0, gamma);
        return {Kokkos::max(stiff - B + A, pcutoff), Kokkos::sqrt(gamma * stiff / rho)};
    }
    /// p does not depend on the energy: the current energy u is kept.
    KOKKOS_FUNCTION Real energyFromPressureImpl(Real /*rho*/, Real /*p*/, Real u) const { return u; }
};

static_assert(EOSType<Tait>);

}  // namespace sphiros
