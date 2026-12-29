/// \file
/// Mie–Grüneisen EOS with a cubic shock-velocity Hugoniot, in LS-DYNA's form (*EOS_GRUNEISEN).
#pragma once

#include <Kokkos_MathematicalFunctions.hpp>
#include <Kokkos_MinMax.hpp>

#include <array>

#include "eos/eos_base.hpp"

namespace sphiros {

/// The Mie–Grüneisen EOS, with μ = ρ/ρ₀ − 1 and k = ρ₀c₀²: p = f(μ) + (γ₀ + aμ)ρ₀ eint, where in compression
/// (μ > 0) f = kμ(1 + (1 − γ₀/2)μ − (a/2)μ²)/D², D = 1 − (S₁ − 1)μ − S₂μ²/(1 + μ) − S₃μ³/(1 + μ)², and in
/// tension f = kμ. c² = ∂p/∂ρ|_eint + (p/ρ²) ∂p/∂eint|_ρ = (f' + aρ₀ eint)/ρ₀ + p(γ₀ + aμ)ρ₀/ρ²,
/// clamped at 0.
///
/// Both branches meet at μ = 0 with f = 0 and f' = k, so they are evaluated branch-free: the compression
/// form at max(μ, 0) and the tension form at min(μ, 0), each 0 on the other side, and f' is the
/// compression form's derivative at max(μ, 0), which is k in tension.
struct MieGruneisen : EOSBase<MieGruneisen> {
    static constexpr const char* name = "MieGruneisen";  ///< the input's `type`
    /// The input keys: `rho0`, `c0`, `gamma0`, `S1`, and `S2`, `S3`, `a` (default 0).
    static constexpr std::array<Param, 7> params{{required("rho0"), required("c0"), required("gamma0"),
                                                  required("S1"), optional("S2", 0.0), optional("S3", 0.0),
                                                  optional("a", 0.0)}};

    Real rho0   = 0;  ///< the reference density ρ₀
    Real c0     = 0;  ///< the bulk sound speed c₀ (the intercept of the shock-velocity fit)
    Real gamma0 = 0;  ///< the Grüneisen coefficient γ₀
    Real S1     = 0;  ///< the first shock-velocity slope
    Real S2     = 0;  ///< the second shock-velocity coefficient
    Real S3     = 0;  ///< the third shock-velocity coefficient
    Real a      = 0;  ///< the first-order volume correction to γ₀

    MieGruneisen() = default;  ///< unset parameters (all 0)
    /// Values in the order of `params`.
    explicit MieGruneisen(const std::array<Real, params.size()>& values)
        : rho0(values[0]),
          c0(values[1]),
          gamma0(values[2]),
          S1(values[3]),
          S2(values[4]),
          S3(values[5]),
          a(values[6]) {}

    /// Pressure and speed of sound at density rho and specific internal energy eint.
    KOKKOS_FUNCTION PressureSound evalImpl(Real rho, Real eint) const {
        const Real mu       = rho / rho0 - 1;
        const Real gruneisen = gamma0 + a * mu;
        const Real p        = cold(mu) + gruneisen * rho0 * eint;
        const Real c2       = (coldSlope(mu) + a * rho0 * eint) / rho0 + p * gruneisen * rho0 / (rho * rho);
        return {p, Kokkos::sqrt(Kokkos::max(c2, Real(0)))};
    }
    /// The specific internal energy giving pressure p at density rho; where γ₀ + aμ = 0, p does not
    /// depend on the energy, and the current energy eint is kept.
    KOKKOS_FUNCTION Real energyFromPressureImpl(Real rho, Real p, Real eint) const {
        const Real mu        = rho / rho0 - 1;
        const Real gruneisen = gamma0 + a * mu;
        const Real depends   = Real(gruneisen != 0);
        return depends * (p - cold(mu)) / ((gruneisen + (1 - depends)) * rho0) + (1 - depends) * eint;
    }

   private:
    /// The cold part f(μ): the compression form at max(μ, 0) plus the tension form at min(μ, 0).
    KOKKOS_FUNCTION Real cold(Real mu) const {
        const Real k = rho0 * c0 * c0, mc = Kokkos::max(mu, Real(0));
        const Real d = denominator(mc);
        return k * mc * (1 + (1 - gamma0 / 2) * mc - a / 2 * mc * mc) / (d * d) + k * Kokkos::min(mu, Real(0));
    }
    /// df/dμ: the compression form's derivative at max(μ, 0), which is ρ₀c₀² at and below μ = 0.
    KOKKOS_FUNCTION Real coldSlope(Real mu) const {
        const Real k = rho0 * c0 * c0, m = Kokkos::max(mu, Real(0));
        const Real n  = k * m * (1 + (1 - gamma0 / 2) * m - a / 2 * m * m);
        const Real dn = k * (1 + (2 - gamma0) * m - Real(1.5) * a * m * m);
        const Real d  = denominator(m), q = 1 + m;
        const Real dd = -(S1 - 1) - S2 * m * (2 + m) / (q * q) - S3 * m * m * (3 + m) / (q * q * q);
        return dn / (d * d) - 2 * n * dd / (d * d * d);
    }
    /// D(μ) = 1 − (S₁ − 1)μ − S₂μ²/(1 + μ) − S₃μ³/(1 + μ)².
    KOKKOS_FUNCTION Real denominator(Real mu) const {
        const Real q = 1 + mu;
        return 1 - (S1 - 1) * mu - S2 * mu * mu / q - S3 * mu * mu * mu / (q * q);
    }
};

static_assert(EOSType<MieGruneisen>);

}  // namespace sphiros
