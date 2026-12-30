// A 1D input on several ranks against one: rank 0 runs the whole tube
// alone on MPI_COMM_SELF, then every rank runs it partitioned on MPI_COMM_WORLD, through the MPI halo.
// The two may differ only by round-off: the pair sums run in another order. The input is
// examples/sod.yaml, or the file SPHIROS_RANKS_INPUT names (examples/explosive_water.yaml in ctest).
#include <gtest/gtest.h>
#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

#include "driver/decomposition.hpp"
#include "driver/solver_config.hpp"
#include "driver/time_loop.hpp"
#include "input/initial_particles.hpp"
#include "input/simulation_input.hpp"
#include "kernels/gaussian.hpp"
#include "particles/sort_by_part_and_cell.hpp"
#include "spatial_solvers/density_initialiser.hpp"
#include "spatial_solvers/spatial_solver.hpp"

namespace {

using sphiros::Real;
constexpr sphiros::Discretisation kNumberDensity = sphiros::Discretisation::number_density;
using Solver                                     = sphiros::SpatialSolver<1, sphiros::Gaussian, kNumberDensity>;

constexpr int kFields = 5;  // x, v, rho, p, eint

/// The Owned Particles' fields, indexed by global id, gathered on rank 0 of comm.
std::vector<std::vector<Real>> gatherByGlobalId(const sphiros::Particles<1>& p, std::size_t total, MPI_Comm comm) {
    const auto x    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.x);
    const auto v    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.v);
    const auto rho  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.rho);
    const auto pr   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.p);
    const auto eint = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.eint);
    const auto gid  = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, p.global_id);
    std::vector<Real> mine;
    for (std::size_t k = 0; k < p.n_owned(); ++k)
        mine.insert(mine.end(), {static_cast<Real>(gid(k)), x(k, 0), v(k, 0), rho(k), pr(k), eint(k)});
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    int n = static_cast<int>(mine.size());
    std::vector<int> counts(size), offsets(size + 1, 0);
    MPI_Gather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);
    std::partial_sum(counts.begin(), counts.end(), offsets.begin() + 1);
    std::vector<Real> all(rank == 0 ? offsets.back() : 0);
    MPI_Gatherv(mine.data(), n, MPI_DOUBLE, all.data(), counts.data(), offsets.data(), MPI_DOUBLE, 0, comm);
    std::vector<std::vector<Real>> by_gid(total, std::vector<Real>(kFields, NAN));
    for (std::size_t k = 0; k + kFields < all.size() + 1; k += kFields + 1)
        for (int f = 0; f < kFields; ++f) by_gid[static_cast<std::size_t>(all[k])][f] = all[k + 1 + f];
    return by_gid;
}

TEST(Ranks, MatchesTheSingleRankRunToRoundOff) {
    using namespace sphiros;
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const char* chosen              = std::getenv("SPHIROS_RANKS_INPUT");
    const std::string path          = chosen ? chosen : std::string(SPHIROS_SOURCE_DIR) + "/examples/sod.yaml";
    const input::SimulationInput in = input::parseFile(path);

    std::vector<std::vector<Real>> reference;
    std::size_t total         = 0;
    long long reference_steps = 0;
    if (rank == 0) {
        Particles<1> alone = input::buildParticles<1>(in, nullptr);
        total              = alone.n_owned();
        sortByPartAndCell(alone);
        Solver solver(spatialSolverConfig<1>(in, MPI_COMM_SELF));
        reference_steps = runTimeLoop<1>(alone, solver, in.time, {}, MPI_COMM_SELF).step;
        reference       = gatherByGlobalId(alone, total, MPI_COMM_SELF);
    }
    unsigned long long total_all = total;
    MPI_Bcast(&total_all, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);

    Particles<1> particles =
        rank == 0 ? input::buildParticles<1>(in, nullptr) : Particles<1>(0, input::particleOptions(in));
    partition(particles, MPI_COMM_WORLD);
    sortByPartAndCell(particles);
    EXPECT_GT(particles.n_owned(), 0u);
    Solver solver(spatialSolverConfig<1>(in, MPI_COMM_WORLD));
    const Clock clock = runTimeLoop<1>(particles, solver, in.time, {}, MPI_COMM_WORLD);
    const auto result = gatherByGlobalId(particles, total_all, MPI_COMM_WORLD);
    if (rank != 0) return;

    EXPECT_EQ(clock.step, reference_steps);
    const char* names[kFields] = {"x", "v", "rho", "p", "eint"};
    for (int f = 0; f < kFields; ++f) {
        Real scale = 0;  // the field's magnitude in the tube
        for (std::size_t g = 0; g < total_all; ++g) scale = std::max(scale, std::abs(reference[g][f]));
        Real worst = 0;
        for (std::size_t g = 0; g < total_all; ++g)
            worst = std::max(worst, std::abs(result[g][f] - reference[g][f]) / scale);
        std::printf("%s on %d ranks vs 1: max |d%s| / max |%s| = %.3e\n", in.simulation.name.c_str(), size, names[f],
                    names[f], worst);
        EXPECT_LT(worst, 1e-10) << names[f];  // NaN fails too
    }
}

}  // namespace

namespace {

TEST(SodRanks, TheDensitySummationMatchesTheSingleRankOne) {
    // The initialiser's Newton loop refreshes the MPI halo every iteration and stops on the global
    // maximum change, so every rank takes the same iterations and the result is the single-rank one.
    using namespace sphiros;
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    input::SimulationInput in        = input::parseFile(std::string(SPHIROS_SOURCE_DIR) + "/examples/sod.yaml");
    in.solver.initial_density.method = input::InitialDensityMethod::summation;
    const auto global_max            = [](Real local) {
        Real global = 0;
        MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        return global;
    };

    std::vector<std::vector<Real>> reference;
    std::size_t total        = 0;
    int reference_iterations = 0;
    if (rank == 0) {
        Particles<1> alone = input::buildParticles<1>(in, nullptr);
        total              = alone.n_owned();
        sortByPartAndCell(alone);
        reference_iterations = initialiseDensity<1, Gaussian, kNumberDensity>(
            alone, spatialSolverConfig<1>(in, MPI_COMM_SELF), densitySummation(in));
        reference = gatherByGlobalId(alone, total, MPI_COMM_SELF);
    }
    unsigned long long total_all = total;
    MPI_Bcast(&total_all, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&reference_iterations, 1, MPI_INT, 0, MPI_COMM_WORLD);

    Particles<1> particles =
        rank == 0 ? input::buildParticles<1>(in, nullptr) : Particles<1>(0, input::particleOptions(in));
    partition(particles, MPI_COMM_WORLD);
    sortByPartAndCell(particles);
    const int iterations = initialiseDensity<1, Gaussian, kNumberDensity>(
        particles, spatialSolverConfig<1>(in, MPI_COMM_WORLD), densitySummation(in), global_max);
    EXPECT_EQ(iterations, reference_iterations);
    const auto result = gatherByGlobalId(particles, total_all, MPI_COMM_WORLD);
    if (rank != 0) return;
    Real worst_rho = 0, worst_eint = 0;
    for (std::size_t g = 0; g < total_all; ++g) {
        worst_rho  = std::max(worst_rho, std::abs(result[g][2] - reference[g][2]));
        worst_eint = std::max(worst_eint, std::abs(result[g][4] - reference[g][4]) / 2.5);
    }
    std::printf("Density summation on %d ranks vs 1: max |drho| = %.3e, |deint| = %.3e\n", size, worst_rho, worst_eint);
    EXPECT_LT(worst_rho, 1e-10);
    EXPECT_LT(worst_eint, 1e-10);
    // The summation changed ρ near the contact (else the comparison would be empty).
    EXPECT_GT(std::abs(reference[399][2] - 1.0), 1e-3);
}

}  // namespace
