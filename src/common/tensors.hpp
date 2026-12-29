/// \file
/// Small per-point vector and tensor values for device code: D-vectors, symmetric tensors in
/// a fixed Voigt-like order, and the full D×D velocity gradient stored row-major.
#pragma once

#include <Kokkos_Array.hpp>
#include <Kokkos_Macros.hpp>

#include "common/real.hpp"

namespace sphiros {

/// A D-component vector value, such as x_ij = x_i − x_j.
template <int D>
using Vec = Kokkos::Array<Real, D>;

/// Number of independent components of a symmetric D×D tensor: 1, 3, 6. A device function too:
/// Kokkos is built without relaxed constexpr (docs/standards/device-code.md).
KOKKOS_INLINE_FUNCTION constexpr int NSym(int D) { return D * (D + 1) / 2; }

/// Symmetric D×D tensor, NSym(D) components: D=1 (xx); D=2 (xx, yy, xy); D=3 (xx, yy, zz, xy, xz, yz).
template <int D>
using SymTensor = Kokkos::Array<Real, NSym(D)>;

/// Full D×D tensor, row-major: t[a * D + b] = T_ab.
template <int D>
using Tensor = Kokkos::Array<Real, D * D>;

}  // namespace sphiros
