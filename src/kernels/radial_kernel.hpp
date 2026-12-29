/// \file
/// The common form of the kernels defined by a radial shape: W = σ_D / h^D · f(q), q = r/h.
///
/// A kernel derived from RadialKernel<Impl> supplies, for each D:
///  - `f<D>(q)`, the shape on [0, κ];
///  - `fPrimeOverQ<D>(q)`, f′(q)/q, finite at q = 0 (written without a division by q there);
///  - `sigma<D>()`, the normalisation that makes ∫W dV = 1.
/// RadialKernel derives the three kernel functions from them:
///   W = σ_D / h^D · f,   F = σ_D / h^{D+2} · f′/q,   ∂W/∂h = −σ_D / h^{D+1} · (D f + q² f′/q).
/// q is clamped to κ before the shape is evaluated, so no shape sees an argument beyond its support, and
/// the support mask makes every value exactly 0 for r ≥ κh, with r against κ·h as the neighbour criterion
/// (DEV-05). Branch-free (G-02): the mask is a 0/1 factor.
#pragma once

#include <Kokkos_MinMax.hpp>

#include "kernels/kernel_base.hpp"

namespace sphiros {

/// CRTP base of the kernels given by a radial shape f(q) (see the file comment).
template <class Impl>
struct RadialKernel : KernelBase<Impl> {
    /// W at distance r with smoothing length h; exactly 0 for r ≥ κh.
    template <int D>
    KOKKOS_FUNCTION Real WImpl(Real r, Real h) const {
        return mask(r, h) * impl().template sigma<D>() / detail::ipow<D>(h) * impl().template f<D>(clampedQ(r, h));
    }
    /// F such that ∇_i W(r_ij, h) = F · x_ij.
    template <int D>
    KOKKOS_FUNCTION Real gradWFactorImpl(Real r, Real h) const {
        return mask(r, h) * impl().template sigma<D>() / detail::ipow<D + 2>(h) *
               impl().template fPrimeOverQ<D>(clampedQ(r, h));
    }
    /// ∂W/∂h at fixed r, for the grad-h factor Ω.
    template <int D>
    KOKKOS_FUNCTION Real dWdhImpl(Real r, Real h) const {
        const Real q = clampedQ(r, h);
        return -mask(r, h) * impl().template sigma<D>() / detail::ipow<D + 1>(h) *
               (D * impl().template f<D>(q) + q * q * impl().template fPrimeOverQ<D>(q));
    }

   private:
    /// The derived type (CRTP).
    KOKKOS_FUNCTION const Impl& impl() const { return static_cast<const Impl&>(*this); }
    /// q = r/h, clamped to κ.
    KOKKOS_FUNCTION static Real clampedQ(Real r, Real h) { return Kokkos::min(r / h, Real(Impl::kappa)); }
    /// 1 inside the support, 0 at and beyond κh.
    KOKKOS_FUNCTION static Real mask(Real r, Real h) { return detail::supportMask(r, Impl::kappa * h); }
};

namespace detail {

/// (x)₊ = max(x, 0).
KOKKOS_INLINE_FUNCTION Real positivePart(Real x) { return Kokkos::max(x, Real(0)); }

}  // namespace detail

}  // namespace sphiros
