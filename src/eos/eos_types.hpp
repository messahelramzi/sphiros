/// \file
/// The closed list of EOS types in this build. To add a type: write its class, satisfying
/// EOSType, and add it here. Its index in the list is its tag.
#pragma once

#include <Kokkos_Macros.hpp>

#include <type_traits>

#include "common/type_list.hpp"
#include "common/type_table.hpp"
#include "eos/eos_base.hpp"
#include "eos/ideal_gas.hpp"
#include "eos/jwl.hpp"
#include "eos/jwl_isentropic.hpp"
#include "eos/mie_gruneisen.hpp"
#include "eos/stiffened_gas.hpp"
#include "eos/tait.hpp"
#include "eos/water_phase_change.hpp"

namespace sphiros {

/// A TypeList whose every entry satisfies EOSType.
template <EOSType... Ts>
using EOSTypeList = TypeList<Ts...>;

/// Every EOS type of this build; a type's index here is its tag in the input and the files.
using EOSTypes = EOSTypeList<IdealGas, StiffenedGas, Tait, JWL, JWLIsentropic, MieGruneisen, WaterPhaseChange>;

/// Every EOS instance of a Simulation, captured by value into the EOS stage.
using EOSTable = TypeTable<EOSTypes>;
static_assert(std::is_trivially_copyable_v<EOSTable>, "EOSTable is captured by value (DEV-02)");

namespace detail {
/// The visitor that evaluates an EOS instance at (ρ, eint).
struct EvalEOS {
    Real rho;   ///< density
    Real eint;  ///< specific internal energy
    /// p and c of `eos` at (rho, eint).
    template <class EOS>
    KOKKOS_FUNCTION PressureSound operator()(const EOS& eos) const {
        return eos.eval(rho, eint);
    }
};

/// The visitor that inverts an EOS instance: eint from (ρ, p), or the current eint where p does not depend on it.
struct EnergyFromPressure {
    Real rho;   ///< density
    Real p;     ///< pressure
    Real eint;  ///< the current specific internal energy
    /// The specific internal energy giving p at rho for `eos`.
    template <class EOS>
    KOKKOS_FUNCTION Real operator()(const EOS& eos) const {
        return eos.energyFromPressure(rho, p, eint);
    }
};
/// The visitor that asks an EOS instance for T and α (0 for an EOS that knows neither).
struct ThermoStateOf {
    Real rho;   ///< density
    Real eint;  ///< specific internal energy
    /// T and α of `eos` at (rho, eint).
    template <class EOS>
    KOKKOS_FUNCTION ThermoState operator()(const EOS& eos) const {
        return eos.thermoState(rho, eint);
    }
};
}  // namespace detail

/// (T, α) of the EOS instance `ref` at one point, for the output fields temperature and void_fraction.
KOKKOS_INLINE_FUNCTION ThermoState thermoState(const EOSTable& table, TypeRef ref, Real rho, Real eint) {
    return table.visit(ref, detail::ThermoStateOf{rho, eint});
}

/// (p, c) of the EOS instance `ref` at one point; the per-Particle dispatch of the EOS stage.
KOKKOS_INLINE_FUNCTION PressureSound evalEOS(const EOSTable& table, TypeRef ref, Real rho, Real eint) {
    return table.visit(ref, detail::EvalEOS{rho, eint});
}

/// eint with p = EOS(ρ, eint) for the EOS instance `ref`: the density initialiser keeps p. Where p
/// does not depend on the energy, the current energy eint is kept.
KOKKOS_INLINE_FUNCTION Real energyFromPressure(const EOSTable& table, TypeRef ref, Real rho, Real p, Real eint) {
    return table.visit(ref, detail::EnergyFromPressure{rho, p, eint});
}

}  // namespace sphiros
