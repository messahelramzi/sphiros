/// \file
/// The material-model extension point: per-point device functions only, called by
/// the Spatial solver's stage 7 and pass B (DEV-03). σ = −pI + σ_dev; the model supplies σ_dev.
#pragma once

#include <Kokkos_Macros.hpp>

#include <array>
#include <concepts>
#include <type_traits>

#include "common/choices.hpp"
#include "common/extension_type.hpp"
#include "common/params.hpp"
#include "common/real.hpp"
#include "common/tensors.hpp"

namespace sphiros {

/// The per-Particle state a material model reads: density, EOS pressure, evolved deviatoric stress s
/// (zero unless the model has_evolved_stress). History variables join it with the first J2 model.
template <int D>
struct MaterialState {
    Real rho = 0;      ///< density
    Real p   = 0;      ///< the EOS pressure
    SymTensor<D> s{};  ///< the evolved deviatoric stress
};

/// CRTP base of every material model: KOKKOS_FUNCTION forwarders to the public Impl methods (DEV-06).
template <class Impl>
struct MaterialModelBase {
    /// σ_dev from the state and the full velocity gradient ∇v (row-major D×D). Always required.
    template <int D>
    KOKKOS_FUNCTION SymTensor<D> deviatoricStress(const MaterialState<D>& state, const Tensor<D>& grad_v) const {
        return impl().template deviatoricStressImpl<D>(state, grad_v);
    }
    /// Jaumann rate ds/dt. Required when Impl::has_evolved_stress.
    template <int D>
    KOKKOS_FUNCTION SymTensor<D> deviatoricRate(const MaterialState<D>& state, const Tensor<D>& grad_v) const {
        return impl().template deviatoricRateImpl<D>(state, grad_v);
    }
    /// Returns s to the admissible set (for example a J2 radial return). Required when Impl::has_projection.
    template <int D>
    KOKKOS_FUNCTION void project(MaterialState<D>& state, ProjectionMode mode) const {
        impl().template projectImpl<D>(state, mode);
    }
    /// Signal speed for the CFL estimate and v_sig; c_eos unless Impl defines effectiveSoundSpeedImpl
    /// (a solid returns √(c² + 4G/(3ρ))).
    KOKKOS_FUNCTION Real effectiveSoundSpeed(Real c_eos, Real rho) const {
        if constexpr (requires(const Impl& m) { m.effectiveSoundSpeedImpl(c_eos, rho); })
            return impl().effectiveSoundSpeedImpl(c_eos, rho);
        else
            return c_eos;
    }
    /// Kinematic viscosity ν for the viscous time-step bound dt ≤ C_ν h²/ν; 0 unless Impl defines
    /// kinematicViscosityImpl (a Newtonian fluid returns μ/ρ).
    KOKKOS_FUNCTION Real kinematicViscosity(Real rho) const {
        if constexpr (requires(const Impl& m) { m.kinematicViscosityImpl(rho); })
            return impl().kinematicViscosityImpl(rho);
        else
            return Real(0);
    }

   private:
    /// The derived type (CRTP).
    KOKKOS_FUNCTION const Impl& impl() const { return static_cast<const Impl&>(*this); }
};

namespace detail {
/// What a material model provides in dimension D. Checks the Impl methods, not the base forwarders: a
/// forwarder's declared return type would satisfy a requires-expression even when Impl lacks the method.
template <class T, int D>
concept MaterialModelInD = requires(const T& m, MaterialState<D>& state, const Tensor<D>& grad_v) {
    { m.template deviatoricStressImpl<D>(state, grad_v) } -> std::same_as<SymTensor<D>>;
} && (!T::has_evolved_stress || requires(const T& m, const MaterialState<D>& state, const Tensor<D>& grad_v) {
                               { m.template deviatoricRateImpl<D>(state, grad_v) } -> std::same_as<SymTensor<D>>;
                           }) && (!T::has_projection || requires(const T& m, MaterialState<D>& state) {
                               m.template projectImpl<D>(state, ProjectionMode::update);
                           });
}  // namespace detail

/// Requirements on every entry of the material-model type list (DEV-02, DEV-04).
template <class T>
concept MaterialModelType = ExtensionType<T, MaterialModelBase> && requires(const T& m, Real c_eos, Real rho) {
    { T::has_evolved_stress } -> std::convertible_to<bool>;
    { T::has_projection } -> std::convertible_to<bool>;
    { T::n_hist } -> std::convertible_to<int>;
    { m.effectiveSoundSpeed(c_eos, rho) } -> std::same_as<Real>;
} && detail::MaterialModelInD<T, 1> && detail::MaterialModelInD<T, 2> && detail::MaterialModelInD<T, 3>;

}  // namespace sphiros
