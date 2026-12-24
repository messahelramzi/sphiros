/**
 * @file sphiros.cpp
 * @brief Main entry point: sphiros <input.yaml> [--restart <checkpoint.vtkhdf>].
 *
 * Parses the command line and the input (spec §10), reads the initial-Particle file if any (ADR 0010),
 * and runs the start-up dispatch to the instantiation for the input's dimension, kernel, discretisation
 * and integrator (spec §4). Rank 0 creates the initial Particles; the one-time partition (ticket 12)
 * will distribute them. The time loop is added by build ticket 09.
 */
#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <climits>
#include <cstdio>
#include <stdexcept>
#include <exception>
#include <optional>
#include <string>

#include "driver/command_line.hpp"
#include "driver/startup.hpp"
#include "input/initial_particles.hpp"
#include "input/simulation_input.hpp"
#include "io/vtkhdf_reader.hpp"
#include "particles/toolchain_checks.hpp"

namespace {

const char* discretisationName(sphiros::Discretisation d) {
    switch (d) {
        case sphiros::Discretisation::mass: return "mass";
        case sphiros::Discretisation::volume: return "volume";
        case sphiros::Discretisation::number_density: return "number_density";
    }
    return "?";
}

// Start-up on this rank. Throws on an input or file error; rank 0 alone reads the file and creates the
// initial Particles.
void startUp(const sphiros::driver::CommandLine& cl, int rank) {
    using namespace sphiros;
    if (cl.restart) throw std::runtime_error("--restart is not available yet (build ticket 13)");
    const input::SimulationInput in = input::parseFile(cl.input);
    std::optional<PointCloud> cloud;
    if (rank == 0 && in.file_source) cloud = io::readVTKHDF(in.file_source->path);

    driver::dispatch(in, [&]<int D, class K, Discretisation Disc, Integrator I>() {
        const Particles<D> particles =
            rank == 0 ? input::buildParticles<D>(in, cloud ? &*cloud : nullptr) : Particles<D>(0, input::particleOptions(in));
        if (rank == 0)
            std::printf("%s: %dD, %zu Particles in %zu Parts, kernel %s, discretisation %s, integrator %s\n",
                        in.simulation.name.c_str(), D, particles.n_owned(), in.parts.size(), K::name,
                        discretisationName(Disc), I == Integrator::leapfrog ? "leapfrog" : "?");
    });
}

// Runs startUp on every rank and agrees on the outcome, so all ranks fail together (no rank waits in a
// collective for one that stopped). The error is printed once, by the lowest failing rank.
int run(const sphiros::driver::CommandLine& cl, int rank) {
    std::string error;
    try {
        startUp(cl, rank);
    } catch (const std::exception& e) {  // InputError, io::FileError, --restart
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
