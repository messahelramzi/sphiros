/// \file
/// The host start-up switch (spec §4, ADR 0004): the one-per-Simulation choices of a validated input,
/// dimension D, kernel, discretisation and integrator, become the template arguments of one call. Every
/// combination SPHIROS_DIMENSIONS and SPHIROS_KERNELS keep is instantiated; asking for one they trimmed
/// is a start-up error.
#pragma once

#include <cstddef>
#include <string>
#include <type_traits>
#include <utility>

#include "common/choices.hpp"
#include "input/simulation_input.hpp"
#include "kernels/kernel_types.hpp"
#include "sphiros_config.hpp"

namespace sphiros::driver {

/// What this build instantiates, from the CMake options (sphiros_config.hpp).
struct BuiltFromConfig {
    /// Whether dimension D is built.
    template <int D>
    static constexpr bool dimension = (D == 1 && SPHIROS_ENABLE_DIMENSION_1) ||
                                      (D == 2 && SPHIROS_ENABLE_DIMENSION_2) || (D == 3 && SPHIROS_ENABLE_DIMENSION_3);
    /// Whether kernel K is built.
    template <class K>
    static constexpr bool kernel = (std::is_same_v<K, Gaussian> && SPHIROS_ENABLE_KERNEL_GAUSSIAN) ||
                                   (std::is_same_v<K, CubicSpline> && SPHIROS_ENABLE_KERNEL_CUBICSPLINE);
};

namespace detail {

/// Throws InputError: `what` (at `where` in the input) is not built; `option` is the CMake option to change.
[[noreturn]] inline void notBuilt(const input::SimulationInput& in, const std::string& where, const std::string& what,
                                  const char* option) {
    throw input::InputError(in.file + ": " + where + ": " + what + " is not built in this executable (" + option + ")");
}

/// The last dispatch step: calls f.operator()<D, K, Disc, I>() with the input's integrator I.
template <int D, class K, Discretisation Disc, class F>
void withIntegrator(const input::SimulationInput& in, F& f) {
    switch (in.time.scheme) {
        case Integrator::leapfrog: f.template operator()<D, K, Disc, Integrator::leapfrog>(); return;
    }
}

/// Dispatches on the input's discretisation, then on the integrator.
template <int D, class K, class F>
void withDiscretisation(const input::SimulationInput& in, F& f) {
    switch (in.solver.discretisation) {
        case Discretisation::number_density: withIntegrator<D, K, Discretisation::number_density>(in, f); return;
        case Discretisation::mass: withIntegrator<D, K, Discretisation::mass>(in, f); return;
        case Discretisation::volume: withIntegrator<D, K, Discretisation::volume>(in, f); return;
    }
}

/// Dispatches on the input's kernel (refusing one Built leaves out), then on the discretisation.
template <class Built, int D, class F, std::size_t... Is>
void withKernel(const input::SimulationInput& in, F& f, std::index_sequence<Is...>) {
    const bool found = ((in.solver.kernel == static_cast<int>(Is) && ([&] {
                             using K = TypeAt<KernelTypes, Is>;
                             if constexpr (Built::template kernel<K>) withDiscretisation<D, K>(in, f);
                             else notBuilt(in, "solver.kernel", std::string("kernel ") + K::name, "SPHIROS_KERNELS");
                         }(), true)) ||
                        ...);
    if (!found) throw input::InputError(in.file + ": solver.kernel: unknown kernel index");
}

/// Dispatches dimension D, if Built has it, on to the kernel.
template <class Built, int D, class F>
void withDimension(const input::SimulationInput& in, F& f) {
    if constexpr (Built::template dimension<D>)
        withKernel<Built, D>(in, f, std::make_index_sequence<KernelTypes::size>{});
    else
        notBuilt(in, "simulation", "dimension " + std::to_string(D), "SPHIROS_DIMENSIONS");
}

}  // namespace detail

/// Calls f.template operator()<D, Kernel, Discretisation, Integrator>() for the input's choices.
template <class Built = BuiltFromConfig, class F>
void dispatch(const input::SimulationInput& in, F&& f) {
    switch (in.simulation.dimension) {
        case 1: detail::withDimension<Built, 1>(in, f); return;
        case 2: detail::withDimension<Built, 2>(in, f); return;
        case 3: detail::withDimension<Built, 3>(in, f); return;
        default: throw input::InputError(in.file + ": simulation: dimension: must be 1, 2 or 3");
    }
}

}  // namespace sphiros::driver
