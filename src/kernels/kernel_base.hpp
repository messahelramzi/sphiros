/// \file
/// The Kernel extension point: per-pair device functions only. No kernel type
/// launches a Kokkos kernel; the Spatial solver calls these from its pair callbacks (DEV-03).
///
/// The dimension D is a template parameter of the functions, not of the type: the kernel is one choice
/// per Simulation, and D is fixed by the Spatial solver instantiation.
///
/// Conventions, for every kernel and every D:
///  - W(r, h) = σ_D / h^D · f(r/h), with ∫W dV = 1;
///  - gradWFactor(r, h) = F with ∇_i W(|r_ij|, h) = F · r_ij, r_ij = x_i − x_j (so F = W'(r) / r ≤ 0,
///    finite at r = 0);
///  - dWdh(r, h) = ∂W/∂h at fixed r;
///  - all three return exactly 0 for r ≥ κh (DEV-05), with r ≥ κh evaluated as the neighbour criterion
///    does (r against κ·h, not q = r/h against κ). Each kernel documents how it guarantees this.
/// Formulas are written branch-free (G-02): selections are 0/1 masks from comparisons.
#pragma once

#include <Kokkos_Macros.hpp>

#include <array>
#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "common/extension_type.hpp"
#include "common/params.hpp"
#include "common/real.hpp"

namespace sphiros {

/// CRTP base of every kernel type: KOKKOS_FUNCTION forwarders to the public Impl methods (DEV-06).
template <class Impl>
struct KernelBase {
    /// The kernel W(r, h) in dimension D.
    template <int D>
    KOKKOS_FUNCTION Real W(Real r, Real h) const {
        return impl().template WImpl<D>(r, h);
    }
    /// F such that ∇_i W(r_ij, h) = F · x_ij.
    template <int D>
    KOKKOS_FUNCTION Real gradWFactor(Real r, Real h) const {
        return impl().template gradWFactorImpl<D>(r, h);
    }
    /// ∂W/∂h at fixed r.
    template <int D>
    KOKKOS_FUNCTION Real dWdh(Real r, Real h) const {
        return impl().template dWdhImpl<D>(r, h);
    }

   private:
    /// The derived type (CRTP).
    KOKKOS_FUNCTION const Impl& impl() const { return static_cast<const Impl&>(*this); }
};

namespace detail {

/// h^N for a small compile-time N ≥ 0.
template <int N>
KOKKOS_INLINE_FUNCTION constexpr Real ipow(Real h) {
    Real p = 1;
    for (int i = 0; i < N; ++i) p *= h;
    return p;
}

/// 1 inside the support (r < κh), 0 at and beyond it; a select, not a branch.
KOKKOS_INLINE_FUNCTION constexpr Real supportMask(Real r, Real support_radius) {
    return static_cast<Real>(r < support_radius);
}

/// What a kernel provides in dimension D: the Impl methods (not the base forwarders) and σ_D, static or,
/// for a kernel whose normalisation depends on its parameters, a member.
template <class T, int D>
concept KernelInD = requires(const T& k, Real r, Real h) {
    { k.template WImpl<D>(r, h) } -> std::same_as<Real>;
    { k.template gradWFactorImpl<D>(r, h) } -> std::same_as<Real>;
    { k.template dWdhImpl<D>(r, h) } -> std::same_as<Real>;
    { k.template sigma<D>() } -> std::same_as<Real>;
};

}  // namespace detail

/// Requirements on every entry of the kernel type list (DEV-02, DEV-04, DEV-05). The Impl
/// methods are checked directly, for D = 1, 2, 3; κ and the default smoothing-length factor η must be
/// positive compile-time constants.
template <class T>
concept KernelType =
    ExtensionType<T, KernelBase> &&
    requires {
        { T::kappa } -> std::convertible_to<Real>;
        { T::default_eta } -> std::convertible_to<Real>;
    } && std::bool_constant<(T::kappa > 0)>::value && std::bool_constant<(T::default_eta > 0)>::value &&
    detail::KernelInD<T, 1> && detail::KernelInD<T, 2> && detail::KernelInD<T, 3>;

/// The kernel K built from its parameter values, in its `params` order (host only). Values left out at the
/// end take their defaults, so a configuration that gives none builds the default kernel.
template <KernelType K>
K makeKernel(const std::vector<Real>& values) {
    if (values.size() > K::params.size())
        throw std::invalid_argument(std::string("kernel ") + K::name + ": " + std::to_string(values.size()) +
                                    " parameter values for " + std::to_string(K::params.size()) + " parameters");
    std::array<Real, K::params.size()> all{};
    std::size_t i = 0;  // range-for: a kernel may declare no parameters
    for (const auto& p : K::params) {
        if (i < values.size())
            all[i] = values[i];
        else if (p.has_default)
            all[i] = p.default_value;
        else
            throw std::invalid_argument(std::string("kernel ") + K::name + ": no value for " + p.name);
        ++i;
    }
    return K(all);
}

}  // namespace sphiros
