/// \file
/// The definition of runSimulation (run_simulation.hpp) and the macro that instantiates it for one kernel
/// in every built dimension and discretisation. Included only by the generated per-kernel translation
/// units (run_kernel.cpp.in).
#pragma once

#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <cstdio>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "common/profiling.hpp"
#include "driver/checkpoint.hpp"
#include "driver/decomposition.hpp"
#include "driver/output_observer.hpp"
#include "driver/solver_config.hpp"
#include "driver/time_loop.hpp"
#include "input/initial_particles.hpp"
#include "io/vtkhdf_writer.hpp"
#include "particles/sort_by_part_and_cell.hpp"
#include "run_simulation.hpp"
#include "spatial_solvers/density_initialiser.hpp"
#include "spatial_solvers/spatial_solver.hpp"
#include "sphiros_config.hpp"

namespace sphiros::app {

/// The input name of a discretisation, for the start-up summary.
inline const char* discretisationName(Discretisation d) {
    switch (d) {
        case Discretisation::number_density: return "number_density";
        case Discretisation::mass: return "mass";
        case Discretisation::volume: return "volume";
    }
    return "?";
}

/// The checkpoint configuration: the input's, or for the dt_min stop alone a prefix in the working
/// directory named after the Simulation.
inline input::CheckpointConfig checkpointConfig(const input::SimulationInput& in) {
    if (in.checkpoint) return *in.checkpoint;
    input::CheckpointConfig config;
    config.prefix = in.simulation.name + "_checkpoint";
    return config;
}

/// The run of one instantiation (run_simulation.hpp): the former body of sphiros.cpp's dispatch.
template <int D, class K, Discretisation Disc, Integrator I>
void runSimulation(const RunContext& context) {
    const auto& cl    = context.cl;
    const int rank    = context.rank;
    const auto& in    = context.in;
    const auto& cloud = context.cloud;
    static_assert(I == Integrator::leapfrog, "Leapfrog is the only integrator");
    Particles<D> particles(0, input::particleOptions(in));
    std::optional<Clock> resume;  // the checkpoint's clock at a restart
    agreeOnFailure([&] {
        const ProfilingRegion creating("sphiros::startUp::initial_particles");
        if (cl.restart) {
            Restored<D> restored = readCheckpoint<D>(*cl.restart, input::particleOptions(in), MPI_COMM_WORLD);
            particles            = std::move(restored.particles);
            resume               = restored.clock;
            // The restart's first step updates before any rate evaluation checks the Parts.
            if (sphiros::detail::countBadPartIds(particles.part_id, particles.n_owned(), in.parts.size()) > 0)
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
            const int iterations = initialiseDensity<D, K, Disc>(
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
            // The writes all happen in the time loop below, while the solver lives.
            output->beforeEachWrite([&solver](const Particles<D>& p) { solver.fillThermoState(p); });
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

}  // namespace sphiros::app

/// Instantiates runSimulation<D, K, Disc, leapfrog> for one dimension D and every discretisation.
#define SPHIROS_INSTANTIATE_RUN_D(K, D)                                                                         \
    template void sphiros::app::runSimulation<D, K, sphiros::Discretisation::number_density,                   \
                                              sphiros::Integrator::leapfrog>(const sphiros::app::RunContext&); \
    template void sphiros::app::runSimulation<D, K, sphiros::Discretisation::mass,                             \
                                              sphiros::Integrator::leapfrog>(const sphiros::app::RunContext&); \
    template void sphiros::app::runSimulation<D, K, sphiros::Discretisation::volume,                           \
                                              sphiros::Integrator::leapfrog>(const sphiros::app::RunContext&);
