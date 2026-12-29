/**
 * @file sphiros.cpp
 * @brief Main entry point: sphiros <input.yaml> [--restart <checkpoint.vtkhdf>].
 *
 * Parses the command line and the input, reads the initial-Particle file if any,
 * and runs the start-up dispatch to the instantiation for the input's dimension, kernel, discretisation
 * and integrator. At a cold start rank 0 creates the initial Particles; with --restart every
 * rank reads a contiguous block of the checkpoint, on any rank count. The
 * one-time partition hands each rank an equal space-filling-curve block, which it sorts by (Part, cell).
 * Then the time loop runs to end_time, or resumes at the checkpoint's step,
 * writing VTKHDF output and checkpoints when the input has `output` and `checkpoint` sections.
 *
 * A dt below time_integration.dt_min (or NaN) stops the run: it writes a checkpoint of the state at
 * that step, to restart from and debug, and exits with an error naming it.
 */
#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <climits>
#include <cstdio>
#include <exception>
#include <optional>
#include <string>

#include "common/profiling.hpp"
#include "driver/command_line.hpp"
#include "driver/startup.hpp"
#include "input/simulation_input.hpp"
#include "io/vtkhdf_reader.hpp"
#include "particles/toolchain_checks.hpp"
#include "run_simulation.hpp"

namespace {

/// Start-up on this rank. Throws on an input or file error. At a cold start rank 0 alone reads the file
/// and creates the initial Particles; at a restart every rank reads its block of the checkpoint.
void startUp(const sphiros::driver::CommandLine& cl, int rank) {
    using namespace sphiros;
    const ProfilingRegion region("sphiros::startUp");
    const input::SimulationInput in = input::parseFile(cl.input);
    std::optional<PointCloud> cloud;
    app::agreeOnFailure([&] {
        const ProfilingRegion reading("sphiros::startUp::read_source");
        if (rank == 0 && in.file_source && !cl.restart) cloud = io::readVTKHDF(in.file_source->path);
    });

    const app::RunContext context{cl, rank, in, cloud};
    driver::dispatch(in, [&]<int D, class K, Discretisation Disc, Integrator I>() {
        app::runSimulation<D, K, Disc, I>(context);
    });
}

/// Runs startUp on every rank and agrees on the outcome of the start-up, so all ranks fail together (no
/// rank waits in a collective for one that stopped). The error is printed once, by the lowest failing
/// rank. A failure inside the time loop aborts the job instead (startUp).
int run(const sphiros::driver::CommandLine& cl, int rank) {
    std::string error;
    try {
        startUp(cl, rank);
    } catch (const std::exception& e) {  // InputError, io::FileError, the dt_min stop
        error = e.what();
    }
    const int mine = error.empty() ? INT_MAX : rank;
    int first      = INT_MAX;
    MPI_Allreduce(&mine, &first, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (first == INT_MAX) return 0;
    if (rank == first) std::fprintf(stderr, "sphiros: %s\n", error.c_str());
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int status = 0;
    {
        Kokkos::ScopeGuard kokkos(argc, argv);
        sphiros::driver::CommandLine cl;
        auto app = sphiros::driver::makeCommandLineApp(cl);
        try {
            app->parse(argc, argv);
            status = run(cl, rank);
        } catch (const CLI::ParseError& e) {
            status = rank == 0 ? app->exit(e) : (e.get_exit_code() == 0 ? 0 : 1);
        }
    }
    MPI_Finalize();
    return status;
}
