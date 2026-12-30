/// \file
/// From the parsed input to the Spatial solver's config: the one place `input` meets
/// `spatial_solvers`, so neither depends on the other.
#pragma once

#include <mpi.h>

#include <stdexcept>
#include <string>

#include "input/simulation_input.hpp"
#include "spatial_solvers/density_initialiser.hpp"
#include "spatial_solvers/spatial_solver.hpp"

namespace sphiros {

/// The Part → EOS and material-model maps, η, the dissipation coefficients and the mirror planes of
/// `in`, for the ranks of `comm`. Throws std::invalid_argument if D is not the input's dimension.
template <int D>
SpatialSolverConfig<D> spatialSolverConfig(const input::SimulationInput& in, MPI_Comm comm = MPI_COMM_SELF) {
    if (in.simulation.dimension != D)
        throw std::invalid_argument("spatialSolverConfig<" + std::to_string(D) + ">: the input is " +
                                    std::to_string(in.simulation.dimension) + "D");
    SpatialSolverConfig<D> cfg;
    cfg.comm            = comm;
    cfg.eos             = in.eos;
    cfg.material_models = in.material_models;
    for (const auto& part : in.parts) {
        cfg.part_eos.push_back(part.eos);
        cfg.part_material_model.push_back(part.material_model);
    }
    cfg.kernel_params = in.solver.kernel_params;
    cfg.eta           = in.solver.eta;
    cfg.dissipation   = in.solver.dissipation;
    for (const auto& plane : in.mirror_planes) {
        MirrorPlane<D> p;
        for (int k = 0; k < D; ++k) {
            p.point[k]  = plane.point[k];
            p.normal[k] = plane.normal[k];
        }
        p.type = plane.type;
        for (int k = 0; k < D && k < static_cast<int>(plane.velocity.size()); ++k) p.velocity[k] = plane.velocity[k];
        cfg.mirror_planes.push_back(p);
    }
    cfg.periodic = in.periodic;
    return cfg;
}

/// The density initialiser's options of `in` (meaningful when its method is summation).
inline DensitySummation densitySummation(const input::SimulationInput& in) {
    const auto& init = in.solver.initial_density;
    DensitySummation options;
    options.shepard        = init.shepard;
    options.tolerance      = init.tolerance;
    options.max_iterations = init.max_iterations;
    return options;
}

}  // namespace sphiros
