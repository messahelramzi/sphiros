/// \file
/// The burn fraction of a detonation-products EOS (LS-DYNA's F₂, *MAT_HIGH_EXPLOSIVE_BURN): the
/// pressure is scaled by F = clamp((1 − V)/(1 − V_CJ), 0, 1) with V = ρ₀/ρ the relative volume, so the
/// explosive takes up pressure as it is compressed and is fully burnt at the Chapman–Jouguet volume. It is
/// stateless: F follows the current density, and an expanding Particle unburns (spec §4.1; ticket 18).
#pragma once

#include <Kokkos_Macros.hpp>
#include <Kokkos_MinMax.hpp>

#include "common/real.hpp"

namespace sphiros {

/// F and its density derivative at one point.
struct BurnValue {
    Real F;        ///< the burn fraction
    Real dF_drho;  ///< dF/dρ (0 where F is clamped)
};

/// The burn fraction for a Chapman–Jouguet relative volume V_CJ; V_CJ >= 1 (the default) turns it off,
/// F = 1. Branch-free: without a burn fraction the scale is 0 and the floor 1, so F = 1.
struct BurnFraction {
    Real scale = 0;  ///< 1/(1 − V_CJ), or 0 without a burn fraction
    Real floor = 1;  ///< the lowest F: 0, or 1 without a burn fraction

    BurnFraction() = default;  ///< no burn fraction
    /// The burn fraction of V_CJ, off for V_CJ >= 1.
    explicit BurnFraction(Real v_cj) : scale(v_cj < 1 ? 1 / (1 - v_cj) : 0), floor(v_cj < 1 ? 0 : 1) {}

    /// F and dF/dρ at relative volume v = ρ₀/ρ and density rho.
    KOKKOS_FUNCTION BurnValue at(Real v, Real rho) const {
        const Real raw    = (1 - v) * scale;
        const Real inside = Real(raw > floor) * Real(raw < 1);  // 1 where F is not clamped
        return {Kokkos::min(Kokkos::max(raw, floor), Real(1)), inside * scale * v / rho};
    }
};

}  // namespace sphiros
