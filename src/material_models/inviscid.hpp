/// \file
/// Inviscid (Euler) material model: σ = −pI, so σ_dev = 0, nothing evolves and nothing is projected.
#pragma once

#include <array>

#include "material_models/material_model_base.hpp"

namespace sphiros {

/// The inviscid (Euler) fluid: σ = −pI, so the deviatoric stress is zero, nothing evolves and nothing is
/// projected.
struct Inviscid : MaterialModelBase<Inviscid> {
    static constexpr const char* name = "Inviscid";    ///< the input's `type`
    static constexpr std::array<Param, 0> params{};    ///< no parameters
    static constexpr bool has_evolved_stress = false;  ///< no deviatoric stress s to integrate
    static constexpr bool has_projection     = false;  ///< no return mapping after the updates
    static constexpr int n_hist              = 0;      ///< no history variables

    Inviscid() = default;  ///< the only state: none
    /// From the (empty) parameter values, as every extension type.
    explicit Inviscid(const std::array<Real, 0>&) {}

    /// The deviatoric stress: always zero.
    template <int D>
    KOKKOS_FUNCTION SymTensor<D> deviatoricStressImpl(const MaterialState<D>&, const Tensor<D>&) const {
        return SymTensor<D>{};
    }
};

static_assert(MaterialModelType<Inviscid>);

}  // namespace sphiros
