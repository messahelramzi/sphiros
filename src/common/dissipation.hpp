// Price/Zisis dissipation coefficients (spec §7.4): parsed by `input`, used by `spatial_solvers`.
#pragma once

#include <type_traits>

#include "common/real.hpp"

namespace sphiros {

/// The momentum dissipation's direction (spec §7.4): `radial` projects it on r̂_ij, α_v v_sig v_r r̂, so
/// the ½ α_v v_sig v_r² heating returns exactly the kinetic energy it takes (total energy is conserved in
/// every D); `fortran` uses the full v_ij of art_visc.f90, which loses the shear part in 2D and 3D. The
/// two are identical in 1D. Default radial (user, 2026-12-25: Sedov 2D lost 24% of its energy).
enum class Viscosity { radial, fortran };

/// Defaults are the Fortran param.inc values (ADR 0006), but for `viscosity`. Trivially copyable:
/// captured by value.
struct Dissipation {
    Real alpha_rho = 0.5, beta_rho = 1.0;
    Real alpha_v = 1.0, beta_v = 2.0;
    Real alpha_u = 0.5, beta_u = 1.0;
    bool conductivity_across_parts = true;  ///< false drops the α_u term for pairs whose part_id differs
    Viscosity viscosity            = Viscosity::radial;
};
static_assert(std::is_trivially_copyable_v<Dissipation>, "Dissipation is captured by value (DEV-02)");

}  // namespace sphiros
