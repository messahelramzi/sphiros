/// \file
/// Newtonian viscous fluid (ticket 19): σ = −pI + τ with τ = 2μ(D − ⅓tr(D)I), D the symmetric part of ∇v.
/// The ⅓ holds in 1D and 2D too: those are planar 3D flows (∂/∂z = 0, w = 0). No bulk viscosity.
#pragma once

#include <array>

#include "material_models/material_model_base.hpp"

namespace sphiros {

/// The Newtonian viscous fluid of dynamic viscosity μ: τ = 2μ(D − ⅓tr(D)I), instantaneous, so nothing
/// evolves and nothing is projected. Its kinematic viscosity μ/ρ bounds the time step.
struct Newtonian : MaterialModelBase<Newtonian> {
    static constexpr const char* name = "Newtonian";  ///< the input's `type`
    /// The input key: `mu`, the dynamic viscosity (Pa·s), at least 0.
    static constexpr std::array<Param, 1> params{{requiredAtLeast("mu", 0.0)}};
    static constexpr bool has_evolved_stress = false;  ///< τ follows ∇v instantly
    static constexpr bool has_projection     = false;  ///< no return mapping
    static constexpr int n_hist              = 0;      ///< no history variables

    Real mu = 0;  ///< the dynamic viscosity μ

    Newtonian() = default;  ///< μ = 0
    /// Values in the order of `params`.
    explicit Newtonian(const std::array<Real, params.size()>& values) : mu(values[0]) {}

    /// τ = 2μ(D − ⅓tr(D)I) from the full velocity gradient (row-major), in SymTensor order.
    template <int D>
    KOKKOS_FUNCTION SymTensor<D> deviatoricStressImpl(const MaterialState<D>&, const Tensor<D>& grad_v) const {
        Real trace = 0;
        for (int a = 0; a < D; ++a) trace += grad_v[a * D + a];
        SymTensor<D> tau{};
        for (int a = 0; a < D; ++a) tau[a] = 2 * mu * (grad_v[a * D + a] - trace / 3);
        // Off-diagonal components in SymTensor order: (0,1) in 2D; (0,1), (0,2), (1,2) in 3D.
        int k = D;
        for (int a = 0; a < D; ++a)
            for (int b = a + 1; b < D; ++b) tau[k++] = mu * (grad_v[a * D + b] + grad_v[b * D + a]);
        return tau;
    }

    /// ν = μ/ρ, for the viscous time-step bound.
    KOKKOS_FUNCTION Real kinematicViscosityImpl(Real rho) const { return mu / rho; }
};

static_assert(MaterialModelType<Newtonian>);

}  // namespace sphiros
