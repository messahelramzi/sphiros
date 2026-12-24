// Sod regression against the Fortran (build ticket 09): the full pipeline (input, Particles, the
// (Part, cell) sort, the Spatial solver, Leapfrog and the time loop) on comp_sph_fortran's 400-Particle
// air/air shock tube, compared with the Fortran's final state in data/sod_air_air_400_fortran.dat.
//
// The two codes are not identical by design, so the comparison is a tolerance, not bit parity:
//  - the Gaussian is renormalised over its 3h support here (defect #4), the Fortran's is not;
//  - the Fortran writes the half-step ρ, u, v at t − dt/2, while observers here see the predicted
//    state at t (spec §6.2);
//  - the Fortran's initialize.f90 re-sums the initial density (rho_initial, a Newton solve for h and
//    a Shepard filter); here the lattice ρ is used as given, because `solver.initial_density:
//    summation` is parsed but not implemented by any build ticket yet. Most of the gap near the
//    contact comes from this; tighten the tolerances when summation lands.
// Each tolerance is about twice the difference measured when the test was written (2026-12-24).
#include <gtest/gtest.h>

#include <mpi.h>

#include <Kokkos_Core.hpp>

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "driver/solver_config.hpp"
#include "driver/time_loop.hpp"
#include "input/initial_particles.hpp"
#include "input/simulation_input.hpp"
#include "kernels/gaussian.hpp"
#include "particles/sort_by_part_and_cell.hpp"
#include "spatial_solvers/spatial_solver.hpp"

namespace {

using sphiros::Real;

// The Fortran case: γ = 5/3, ρ = 1, p = 1 (u = 1.5) on the left and ρ = 0.125, p = 0.1 (u = 1.2) on the
// right, both at spacing 2.5e-3, so the Particle masses are 2.5e-3 and 3.125e-4.
constexpr const char* kInput = R"(
simulation:       {name: sod_fortran, dimension: 1}
eos:              [ {name: gas, type: IdealGas, gamma: 1.6666666666666666667} ]
material_models:  [ {name: inviscid, type: Inviscid} ]
parts:            [ {name: left, eos: gas, material_model: inviscid}, {name: right, eos: gas, material_model: inviscid} ]
particles:
  lattice:
    - {part: left,  box: [[0.0], [0.5]], spacing: 0.0025, state: {rho: 1.0,   u: 1.5}}
    - {part: right, box: [[0.5], [1.0]], spacing: 0.0025, state: {rho: 0.125, u: 1.2}}
solver:           {discretisation: number_density, kernel: {type: gaussian, eta: 1.2}}
time_integration: {scheme: leapfrog, dt: 1.0e-4, end_time: 0.2001}
boundaries:
  mirror_planes:  [ {point: [0.0], normal: [-1.0], type: slip}, {point: [1.0], normal: [1.0], type: slip} ]
)";

struct Row {
    Real x, v, rho, p, u;
};

std::vector<Row> fortranReference() {
    std::ifstream in(std::string(SPHIROS_SOURCE_DIR) + "/tests/validation/data/sod_air_air_400_fortran.dat");
    std::vector<Row> rows;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream s(line);
        Real t;
        Row r;
        s >> t >> r.x >> r.v >> r.rho >> r.p >> r.u;
        rows.push_back(r);
    }
    return rows;
}

TEST(SodFortran, TheFinalProfileMatchesTheFortran) {
    using namespace sphiros;
    const std::vector<Row> ref = fortranReference();
    ASSERT_EQ(ref.size(), 400u);

    const input::SimulationInput in = input::parse(kInput, "sod_fortran.yaml");
    Particles<1> particles          = input::buildParticles<1>(in, nullptr);
    sortByPartAndCell(particles);
    SpatialSolver<1, Gaussian, Discretisation::number_density> solver(spatialSolverConfig<1>(in));
    const Clock clock = runTimeLoop<1>(particles, solver, in.time, {}, MPI_COMM_WORLD);
    EXPECT_EQ(clock.step, 2001);
    EXPECT_NEAR(clock.time, 0.2001, 1e-12);

    const auto x   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, particles.x);
    const auto v   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, particles.v);
    const auto rho = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, particles.rho);
    const auto p   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, particles.p);
    const auto u   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, particles.u);
    ASSERT_EQ(particles.n_owned(), 400u);
    Real dx_max = 0, l1_v = 0, l1_rho = 0, l1_p = 0, l1_u = 0;
    for (std::size_t i = 0; i < 400; ++i) {  // the lattice and the sort keep the Fortran's x order
        dx_max = std::max(dx_max, std::abs(x(i, 0) - ref[i].x));
        l1_v += std::abs(v(i, 0) - ref[i].v) / 400;
        l1_rho += std::abs(rho(i) - ref[i].rho) / 400;
        l1_p += std::abs(p(i) - ref[i].p) / 400;
        l1_u += std::abs(u(i) - ref[i].u) / 400;
    }
    std::printf("Sod vs Fortran: max |dx| %.3e, mean |dv| %.3e, |drho| %.3e, |dp| %.3e, |du| %.3e\n", dx_max, l1_v,
                l1_rho, l1_p, l1_u);
    // Measured 2026-12-24 (OpenMP): 2.9e-5, 3.7e-4, 1.0e-4, 2.2e-4, 5.9e-4.
    EXPECT_LT(dx_max, 6e-5);
    EXPECT_LT(l1_v, 8e-4);
    EXPECT_LT(l1_rho, 2e-4);
    EXPECT_LT(l1_p, 5e-4);
    EXPECT_LT(l1_u, 1.2e-3);
}

}  // namespace
