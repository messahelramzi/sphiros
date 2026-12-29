/// \file
/// The run of one instantiation (dimension D, kernel K, discretisation Disc, integrator I), declared for
/// sphiros.cpp's start-up dispatch. Its definition (run_simulation_impl.hpp) is instantiated per kernel in
/// generated translation units (src/CMakeLists.txt, run_kernel.cpp.in), so that no single file compiles
/// every kernel: the build's memory and time grow with the kernels in parallel, not in one compiler.
#pragma once

#include <mpi.h>

#include <exception>
#include <optional>
#include <stdexcept>

#include "common/choices.hpp"
#include "driver/command_line.hpp"
#include "input/simulation_input.hpp"
#include "particles/point_cloud.hpp"

namespace sphiros::app {

/// What the run needs from the start-up: the command line, the rank, the parsed input and, at a cold
/// start on rank 0, the initial-Particle file's points.
struct RunContext {
    const driver::CommandLine& cl;                ///< the command line
    int rank;                                     ///< this rank
    const input::SimulationInput& in;             ///< the parsed input
    const std::optional<PointCloud>& cloud;       ///< the particle file's points (rank 0, cold start)
};

/// Thrown on the ranks that did not fail when another rank's start-up step did; run() reports the
/// lowest failing rank's own error.
struct FailedElsewhere : std::runtime_error {
    /// The error a rank reports for a failure on another rank.
    FailedElsewhere() : std::runtime_error("start-up failed on another rank") {}
};

/// Runs a step that may fail on some ranks only (rank 0's file read and Particle creation), then agrees
/// on the outcome, so that every rank leaves together before the next collective.
template <class F>
void agreeOnFailure(F&& step) {
    std::exception_ptr error;
    try {
        step();
    } catch (...) {
        error = std::current_exception();
    }
    int failed = error ? 1 : 0, any = 0;
    MPI_Allreduce(&failed, &any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (error) std::rethrow_exception(error);
    if (any) throw FailedElsewhere();
}

/// Creates or restores the Particles, initialises the density if asked, and runs the time loop with its
/// output and checkpoints, for one instantiation. Defined in run_simulation_impl.hpp.
template <int D, class K, Discretisation Disc, Integrator I>
void runSimulation(const RunContext& context);

}  // namespace sphiros::app
