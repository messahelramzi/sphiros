/// \file
/// Profiling regions for Kokkos Tools (space-time-stack, the kernel timer, ...): every phase of the
/// program opens one named after it, so a tool attributes the labelled kernels, MPI waits and I/O to the
/// phase that ran them. Without a tool loaded a region costs one branch. Load one at run time:
/// `sphiros --kokkos-tools-libs=<path>/libkp_space_time_stack.so input.yaml` (docs/developer/profiling.rst).
#pragma once

#include <Kokkos_Profiling_ScopedRegion.hpp>

namespace sphiros {

/// A Kokkos Tools region over the enclosing scope: Kokkos::Profiling::pushRegion(name) here and
/// popRegion() at scope exit, so the pushes and pops pair up on every path, an exception's included.
/// Name it "sphiros::<Class>::<function>" or "sphiros::<function>", like the kernels' labels; host code
/// only, never in a kernel.
using ProfilingRegion = Kokkos::Profiling::ScopedRegion;

}  // namespace sphiros
