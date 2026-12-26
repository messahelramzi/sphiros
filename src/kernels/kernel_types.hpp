/// \file
/// The closed list of kernel types in this build (ADR 0004). To add a type: write its class, satisfying
/// KernelType, and add it here. The kernel is one per Simulation: the Spatial solver is instantiated per
/// kernel (spec §4, ticket 08), and SPHIROS_KERNELS trims those instantiations, not this list.
#pragma once

#include "common/type_list.hpp"
#include "kernels/cubic_spline.hpp"
#include "kernels/gaussian.hpp"
#include "kernels/kernel_base.hpp"

namespace sphiros {

/// A TypeList whose every entry satisfies KernelType.
template <KernelType... Ts>
using KernelTypeList = TypeList<Ts...>;

/// Every kernel of this build; a kernel's index here is solver.kernel's value.
using KernelTypes = KernelTypeList<Gaussian, CubicSpline>;

}  // namespace sphiros
