// Price/Zisis dissipation coefficients (spec §7.4): parsed by `input`, used by `spatial_solvers`.
#pragma once

#include <type_traits>

#include "common/real.hpp"

namespace sphiros {

/// Defaults are the Fortran param.inc values (ADR 0006). Trivially copyable: captured by value.
struct Dissipation {
    Real alpha_rho = 0.5, beta_rho = 1.0;
    Real alpha_v = 1.0, beta_v = 2.0;
    Real alpha_u = 0.5, beta_u = 1.0;
    bool conductivity_across_parts = true;  ///< false drops the α_u term for pairs whose part_id differs
};
static_assert(std::is_trivially_copyable_v<Dissipation>, "Dissipation is captured by value (DEV-02)");

}  // namespace sphiros
