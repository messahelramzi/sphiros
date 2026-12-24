// Inviscid (Euler) material model: σ = −pI, so σ_dev = 0, nothing evolves and nothing is projected.
#pragma once

#include <array>

#include "material_models/material_model_base.hpp"

namespace sphiros {

struct Inviscid : MaterialModelBase<Inviscid> {
    static constexpr const char* name = "Inviscid";
    static constexpr std::array<Param, 0> params{};
    static constexpr bool has_evolved_stress = false;
    static constexpr bool has_projection     = false;
    static constexpr int n_hist              = 0;

    Inviscid() = default;
    explicit Inviscid(const std::array<Real, 0>&) {}

    template <int D>
    KOKKOS_FUNCTION SymTensor<D> deviatoricStressImpl(const MaterialState<D>&, const Tensor<D>&) const {
        return SymTensor<D>{};
    }
};

static_assert(MaterialModelType<Inviscid>);

}  // namespace sphiros
