/**
 * @file sphiros.cpp
 * @brief Main entry point: sphiros <input.yaml> [--restart <checkpoint.vtkhdf>].
 *
 * Parses the command line and the input (spec §10), reads the initial-Particle file if any (ADR 0010),
 * and runs the start-up dispatch to the instantiation for the input's dimension, kernel, discretisation
 * and integrator (spec §4). At a cold start rank 0 creates the initial Particles; with --restart every
 * rank reads a contiguous block of the checkpoint, on any rank count (spec §11, build ticket 13). The
 * one-time partition hands each rank an equal space-filling-curve block, which it sorts by (Part, cell)
 * (spec §3, §8). Then the time loop runs to end_time (spec §6.1), or resumes at the checkpoint's step,
 * writing VTKHDF output and checkpoints when the input has `output` and `checkpoint` sections.
 *
 * A dt below time_integration.dt_min (or NaN) stops the run: it writes a checkpoint of the state at
 * that step, to restart from and debug, and exits with an error naming it (user, 2026-12-25).
 */
#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <climits>
#include <cstdio>
#include <stdexcept>
#include <exception>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include "driver/checkpoint.hpp"
#include "driver/command_line.hpp"
#include "driver/decomposition.hpp"
#include "driver/output_observer.hpp"
#include "driver/solver_config.hpp"
#include "driver/startup.hpp"
#include "driver/time_loop.hpp"
#include "input/initial_particles.hpp"
#include "input/simulation_input.hpp"
#include "io/vtkhdf_reader.hpp"
#include "io/vtkhdf_writer.hpp"
#include "particles/sort_by_part_and_cell.hpp"
#include "particles/toolchain_checks.hpp"
#include "spatial_solvers/density_initialiser.hpp"
#include "spatial_solvers/spatial_solver.hpp"

namespace {

/// The input name of a discretisation, for error messages.
const char* discretisationName(sphiros::Discretisation d) {
    switch (d) {
        case sphiros::Discretisation::mass: return "mass";
        case sphiros::Discretisation::volume: return "volume";
        case sphiros::Discretisation::number_density: return "number_density";
    }
    return "?";
}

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

/// The checkpoint configuration: the input's, or for the dt_min stop alone a prefix in the working
/// directory named after the Simulation.
sphiros::input::CheckpointConfig checkpointConfig(const sphiros::input::SimulationInput& in) {
    if (in.checkpoint) return *in.checkpoint;
    sphiros::input::CheckpointConfig config;
    config.prefix = in.simulation.name + "_checkpoint";
    return config;
}

/// Start-up on this rank. Throws on an input or file error. At a cold start rank 0 alone reads the file
/// and creates the initial Particles; at a restart every rank reads its block of the checkpoint.
void startUp(const sphiros::driver::CommandLine& cl, int rank) {
    using namespace sphiros;
    const input::SimulationInput in = input::parseFile(cl.input);
    std::optional<PointCloud> cloud;
    agreeOnFailure([&] {
        if (rank == 0 && in.file_source && !cl.restart) cloud = io::readVTKHDF(in.file_source->path);
    });

    driver::dispatch(in, [&]<int D, class K, Discretisation Disc, Integrator I>() {
        static_assert(I == Integrator::leapfrog, "Leapfrog is the only integrator");
        if constexpr (Disc != Discretisation::number_density) {
            throw input::InputError(in.file + ": solver: discretisation: " + discretisationName(Disc) +
                                    " is not available yet (only number_density)");
        } else {
            Particles<D> particles(0, input::particleOptions(in));
            std::optional<Clock> resume;  // the checkpoint's clock at a restart
            agreeOnFailure([&] {
                if (cl.restart) {
                    Restored<D> restored = readCheckpoint<D>(*cl.restart, input::particleOptions(in), MPI_COMM_WORLD);
                    particles            = std::move(restored.particles);
                    resume               = restored.clock;
                    // The restart's first step updates before any rate evaluation checks the Parts.
                    if (detail::countBadPartIds(particles.part_id, particles.n_owned(), in.parts.size()) > 0)
                        throw io::FileError(*cl.restart + ": a part_id names no Part of " + in.file);
                } else if (rank == 0) {
                    particles = input::buildParticles<D>(in, cloud ? &*cloud : nullptr);
                }
            });
            unsigned long long total = 0, mine = particles.n_owned();
            MPI_Allreduce(&mine, &total, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            partition(particles, MPI_COMM_WORLD);
            sortByPartAndCell(particles);
            if (rank == 0) {
                int ranks = 1;
                MPI_Comm_size(MPI_COMM_WORLD, &ranks);
                std::printf("%s: %dD, %llu Particles in %zu Parts on %d ranks, kernel %s, discretisation %s, integrator leapfrog\n",
                            in.simulation.name.c_str(), D, total, in.parts.size(), ranks, K::name, discretisationName(Disc));
                if (resume)
                    std::printf("restart from %s: step %lld, t = %.6e\n", cl.restart->c_str(),
                                static_cast<long long>(resume->step), resume->time);
            }
            const SpatialSolverConfig<D> solver_config = spatialSolverConfig<D>(in, MPI_COMM_WORLD);
            std::vector<Observer<D>> observers = {[&](const Particles<D>&, const Clock& clock) {
                if (rank == 0 && clock.step % 500 == 0)
                    std::printf("  step %8lld  t = %.6e  last dt = %.3e\n", static_cast<long long>(clock.step), clock.time,
                                clock.dt_previous);
            }};
            // A failure from here on may leave other ranks in a collective (the MPI halo of the density
            // initialiser and of every rate evaluation, the output set-up's directory broadcast, the time
            // loop), so it aborts the job. The dt_min stop is the exception: every rank meets it at the
            // same step (dt is global), so they write its checkpoint together and leave with an error.
            std::optional<io::PdiSession> pdi;
            std::optional<OutputWriter<D>> output;
            std::optional<CheckpointWriter<D>> checkpoint;
            std::optional<DtBelowMinimum> stopped;
            Clock clock;
            try {
                if (!resume && in.solver.initial_density.method == input::InitialDensityMethod::summation) {
                    static_assert(std::is_same_v<Real, double>, "the reduction sends MPI_DOUBLE");
                    const int iterations = initialiseDensity<D, K>(
                        particles, solver_config, densitySummation(in), [](Real local) {
                            Real global = 0;
                            MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                            return global;
                        });
                    if (rank == 0) std::printf("initial density: summation converged in %d iterations\n", iterations);
                }
                SpatialSolver<D, K, Disc> solver(solver_config);
                pdi.emplace();
                if (in.output) {
                    output.emplace(*in.output, in.simulation.units, particles, MPI_COMM_WORLD, resume);
                    observers.push_back(output->observer());
                }
                // Without a checkpoint section the writer is the dt_min stop's alone: it adopts no files, so
                // it never prunes anything it did not write.
                checkpoint.emplace(checkpointConfig(in), in.simulation.units, MPI_COMM_WORLD,
                                   in.checkpoint ? resume : std::nullopt);
                if (in.checkpoint) observers.push_back(checkpoint->observer());  // last: after the output at tⁿ
                clock = runTimeLoop<D>(particles, solver, in.time, observers, MPI_COMM_WORLD, resume);
            } catch (const DtBelowMinimum& e) {
                stopped.emplace(e);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "sphiros: rank %d: %s\n", rank, e.what());
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            if (stopped) {
                std::string file;
                try {
                    file = checkpoint->write(particles, stopped->clock);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "sphiros: rank %d: %s\n", rank, e.what());
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
                throw std::runtime_error(std::string(stopped->what()) + "; wrote the checkpoint " + file +
                                         " (restart from it with --restart " + file + ")");
            }
            if (rank == 0)
                std::printf("%s: reached t = %.6e after %lld steps\n", in.simulation.name.c_str(), clock.time,
                            static_cast<long long>(clock.step));
        }
    });
}

/// Runs startUp on every rank and agrees on the outcome of the start-up, so all ranks fail together (no
/// rank waits in a collective for one that stopped). The error is printed once, by the lowest failing
/// rank. A failure inside the time loop aborts the job instead (startUp).
int run(const sphiros::driver::CommandLine& cl, int rank) {
    std::string error;
    try {
        startUp(cl, rank);
    } catch (const std::exception& e) {  // InputError, io::FileError, an unsupported discretisation, the dt_min stop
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
