/// \file
/// The closed list of kernel types in this build. To add a type: write its class, satisfying
/// KernelType, add it here and to SPHIROS_ALL_KERNELS (CMakeLists.txt). The kernel is one per Simulation:
/// the Spatial solver is instantiated per kernel, and SPHIROS_KERNELS trims those instantiations, not this
/// list.
#pragma once

#include "common/type_list.hpp"
#include "kernels/b_splines.hpp"
#include "kernels/cubic_spline.hpp"
#include "kernels/gaussian.hpp"
#include "kernels/kernel_base.hpp"
#include "kernels/sinc.hpp"
#include "kernels/wendland.hpp"

namespace sphiros {

/// A TypeList whose every entry satisfies KernelType.
template <KernelType... Ts>
using KernelTypeList = TypeList<Ts...>;

/// Every kernel of this build; a kernel's index here is solver.kernel's value.
using KernelTypes = KernelTypeList<Gaussian, CubicSpline, QuarticSpline, QuinticSpline, WendlandC2, WendlandC4,
                                   WendlandC6, Sinc>;

}  // namespace sphiros
