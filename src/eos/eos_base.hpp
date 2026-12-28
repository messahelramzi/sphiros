/// \file
/// The EOS extension point (spec §4, §4.1; ADR 0002): per-point device functions only. No EOS launches a
/// kernel; the Spatial solver calls eval() from its own kernels (DEV-03).
#pragma once

#include <Kokkos_Macros.hpp>

#include <array>
#include <concepts>
#include <type_traits>

#include "common/extension_type.hpp"
#include "common/params.hpp"
#include "common/real.hpp"

namespace sphiros {

/// Pressure and speed of sound at one point.
struct PressureSound {
    Real p;  ///< pressure
    Real c;  ///< speed of sound
};

/// Temperature and void fraction of a state, for the output fields `temperature` and `void_fraction`:
/// an EOS that knows them defines thermoStateImpl; for the others both are 0.
struct ThermoState {
    Real T;      ///< temperature
    Real alpha;  ///< void fraction: 0 liquid, 1 vapour
};

/// Whether an EOS type knows T and α (defines thermoStateImpl): only then does a run hold the output
/// fields temperature and void_fraction (input::particleOptions).
template <class T>
constexpr bool hasThermoState() {
    return requires(const T& e, Real r) { e.thermoStateImpl(r, r); };
}

/// CRTP base of every EOS type: KOKKOS_FUNCTION forwarders to the public Impl methods (DEV-06).
template <class Impl>
struct EOSBase {
    /// (p, c) from density and specific internal energy.
    KOKKOS_FUNCTION PressureSound eval(Real rho, Real u) const { return impl().evalImpl(rho, u); }
    /// Specific internal energy that gives pressure p at density rho (the density initialiser). Where p
    /// does not depend on the energy (a barotropic EOS, a JWL burn fraction of 0), the current energy u
    /// is returned unchanged.
    KOKKOS_FUNCTION Real energyFromPressure(Real rho, Real p, Real u) const {
        return impl().energyFromPressureImpl(rho, p, u);
    }
    /// T and α at (ρ, u), from thermoStateImpl where the type defines it, else {0, 0}.
    KOKKOS_FUNCTION ThermoState thermoState(Real rho, Real u) const {
        if constexpr (requires(const Impl& e) { e.thermoStateImpl(rho, u); })
            return impl().thermoStateImpl(rho, u);
        else
            return {Real(0), Real(0)};
    }

   private:
    /// The derived type (CRTP).
    KOKKOS_FUNCTION const Impl& impl() const { return static_cast<const Impl&>(*this); }
};

/// Requirements on every entry of the EOS type list (DEV-02, DEV-04; ADR 0004). The Impl methods are
/// checked directly: a base forwarder's declared return type would satisfy a requires-expression alone.
template <class T>
concept EOSType = ExtensionType<T, EOSBase> && requires(const T& eos, Real rho, Real u, Real p) {
    { eos.evalImpl(rho, u) } -> std::same_as<PressureSound>;
    { eos.energyFromPressureImpl(rho, p, u) } -> std::same_as<Real>;
};

}  // namespace sphiros
