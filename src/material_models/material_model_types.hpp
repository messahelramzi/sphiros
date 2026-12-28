/// \file
/// The closed list of material-model types in this build (ADR 0004). To add a type: write its class,
/// satisfying MaterialModelType, and add it here. Its index in the list is its tag.
#pragma once

#include <Kokkos_Macros.hpp>

#include <type_traits>

#include "common/type_list.hpp"
#include "common/type_table.hpp"
#include "material_models/inviscid.hpp"
#include "material_models/material_model_base.hpp"
#include "material_models/newtonian.hpp"

namespace sphiros {

/// A TypeList whose every entry satisfies MaterialModelType.
template <MaterialModelType... Ts>
using MaterialModelTypeList = TypeList<Ts...>;

/// Every material model of this build; a model's index here is its tag.
using MaterialModelTypes = MaterialModelTypeList<Inviscid, Newtonian>;

/// Every material-model instance of a Simulation, captured by value into stage 7 and pass B.
using MaterialModelTable = TypeTable<MaterialModelTypes>;
static_assert(std::is_trivially_copyable_v<MaterialModelTable>, "MaterialModelTable is captured by value (DEV-02)");

namespace detail {
/// The visitor that asks a material model instance for the deviatoric stress.
template <int D>
struct DeviatoricStress {
    const MaterialState<D>& state;  ///< the Particle's state
    const Tensor<D>& grad_v;        ///< its velocity gradient
    /// σ_dev from `model`.
    template <class Model>
    KOKKOS_FUNCTION SymTensor<D> operator()(const Model& model) const {
        return model.template deviatoricStress<D>(state, grad_v);
    }
};
/// The visitor that asks a material model instance for its effective sound speed.
struct EffectiveSoundSpeed {
    Real c_eos;  ///< the EOS sound speed
    Real rho;    ///< density
    /// The sound speed `model` uses in the signal velocity and the CFL bound.
    template <class Model>
    KOKKOS_FUNCTION Real operator()(const Model& model) const {
        return model.effectiveSoundSpeed(c_eos, rho);
    }
};
/// The visitor that asks a material model instance for its kinematic viscosity.
struct KinematicViscosity {
    Real rho;  ///< density
    /// ν of `model` at density rho.
    template <class Model>
    KOKKOS_FUNCTION Real operator()(const Model& model) const {
        return model.kinematicViscosity(rho);
    }
};
}  // namespace detail

/// σ_dev of the material-model instance `ref` at one point.
template <int D>
KOKKOS_INLINE_FUNCTION SymTensor<D> deviatoricStress(const MaterialModelTable& table, TypeRef ref,
                                                     const MaterialState<D>& state, const Tensor<D>& grad_v) {
    return table.visit(ref, detail::DeviatoricStress<D>{state, grad_v});
}

/// Signal speed of the material-model instance `ref` at one point.
KOKKOS_INLINE_FUNCTION Real effectiveSoundSpeed(const MaterialModelTable& table, TypeRef ref, Real c_eos, Real rho) {
    return table.visit(ref, detail::EffectiveSoundSpeed{c_eos, rho});
}

/// Kinematic viscosity of the material-model instance `ref` at density rho (0 for Inviscid).
KOKKOS_INLINE_FUNCTION Real kinematicViscosity(const MaterialModelTable& table, TypeRef ref, Real rho) {
    return table.visit(ref, detail::KinematicViscosity{rho});
}

}  // namespace sphiros
