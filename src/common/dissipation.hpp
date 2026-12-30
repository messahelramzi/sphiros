/// \file
/// Price/Zisis dissipation coefficients: parsed by `input`, used by `spatial_solvers`.
#pragma once

#include <type_traits>

#include "common/real.hpp"

namespace sphiros {

/// The momentum dissipation's direction: `radial` projects it on r̂_ij, α_v v_sig v_r r̂, so
/// the ½ α_v v_sig v_r² heating returns exactly the kinetic energy it takes (total energy is conserved in
/// every D); `full` uses the full v_ij, which loses the shear part in 2D and 3D. The
/// two are identical in 1D. Default radial (Sedov 2D lost 24% of its energy).
enum class Viscosity { radial, full };

/// The coefficients of the Price/Zisis artificial dissipation: α sets each term's strength
/// and β the weight of the compression in its signal velocity. Trivially copyable: captured by value.
struct Dissipation {
    Real alpha_rho                 = 0.5;   ///< strength of the density diffusion (0 switches it off)
    Real beta_rho                  = 1.0;   ///< compression weight in the density diffusion's signal velocity
    Real alpha_v                   = 1.0;   ///< strength of the artificial viscosity
    Real beta_v                    = 2.0;   ///< compression weight in the viscosity's signal velocity
    Real alpha_eint                = 0.5;   ///< strength of the artificial conductivity
    Real beta_eint                 = 1.0;   ///< compression weight in the conductivity's signal velocity
    bool conductivity_across_parts = true;  ///< false drops the α_eint term for pairs whose part_id differs
    Viscosity viscosity            = Viscosity::radial;  ///< direction of the viscous force
};
static_assert(std::is_trivially_copyable_v<Dissipation>, "Dissipation is captured by value (DEV-02)");

}  // namespace sphiros
