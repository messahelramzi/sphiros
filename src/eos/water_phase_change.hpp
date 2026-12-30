/// \file
/// The water phase-change EOS: liquid, liquid–vapour mixture at saturation, or vapour,
/// with the saturation curves of water. Stateless: T is solved at every evaluation.
#pragma once

#include <Kokkos_MathematicalFunctions.hpp>
#include <Kokkos_MinMax.hpp>

#include <array>

#include "eos/eos_base.hpp"

namespace sphiros {

namespace detail {

/// A value and its derivative along one variable (forward-mode differentiation), for Newton's slope.
struct Dual {
    Real v;  ///< the value
    Real d;  ///< its derivative
};
/// Sum.
KOKKOS_INLINE_FUNCTION Dual operator+(Dual a, Dual b) { return {a.v + b.v, a.d + b.d}; }
/// Difference.
KOKKOS_INLINE_FUNCTION Dual operator-(Dual a, Dual b) { return {a.v - b.v, a.d - b.d}; }
/// Product.
KOKKOS_INLINE_FUNCTION Dual operator*(Dual a, Dual b) { return {a.v * b.v, a.d * b.v + a.v * b.d}; }
/// Quotient.
KOKKOS_INLINE_FUNCTION Dual operator/(Dual a, Dual b) { return {a.v / b.v, (a.d * b.v - a.v * b.d) / (b.v * b.v)}; }
/// A constant.
KOKKOS_INLINE_FUNCTION Dual constant(Real c) { return {c, 0}; }
/// exp.
KOKKOS_INLINE_FUNCTION Dual exp(Dual a) {
    const Real e = Kokkos::exp(a.v);
    return {e, e * a.d};
}
/// a^n for a > 0 and a constant exponent n.
KOKKOS_INLINE_FUNCTION Dual pow(Dual a, Real n) {
    const Real an = Kokkos::pow(a.v, n);
    return {an, n * an / a.v * a.d};
}
/// a clamped to [0, 1]; the derivative is zero where the clamp holds.
KOKKOS_INLINE_FUNCTION Dual clamp01(Dual a) {
    return {Kokkos::min(Kokkos::max(a.v, Real(0)), Real(1)), a.d * Real(a.v > 0) * Real(a.v < 1)};
}
/// min(a, 1); the derivative is zero where the bound holds.
KOKKOS_INLINE_FUNCTION Dual min1(Dual a) { return {Kokkos::min(a.v, Real(1)), a.d * Real(a.v < 1)}; }

}  // namespace detail

/// Water as liquid, liquid–vapour mixture at saturation, or vapour, SI units.
///
/// With θ = 1 − T/T_c, the saturation curves are the Oldenbourg polynomials
/// ln(p_sat/p_c) = (T_c/T) Σ aᵢθ^mᵢ, ρ_l/ρ_c = 1 + Σ bᵢθ^nᵢ, ln(ρ_v/ρ_c) = Σ cᵢθ^kᵢ. The void fraction is
/// α = clamp((ρ − ρ_l)/(ρ_v − ρ_l), 0, 1) and the vapour mass fraction y = min(αρ_v/ρ, 1). T solves the
/// energy balance eint = (1 − y)e_l(T) + y e_v(T), e_l = C_l(T − T₀) + e_l0, e_v = C_v(T − T₀) + e_l0 + L_v,
/// exactly in a pure phase and by 8 + 8 Newton iterations in a mixture (temperature(); round-off over
/// 278–565 K; near the critical point the balance has two roots). Then
///   liquid  (α = 0): p = K₀((ρ/ρ_l)^γ_l − 1) + p_sat, c² = γ_l p̃/ρ + p/(ρ²C_l)(p_sat' − γ_l p̃ρ_l'/ρ_l),
///                    p̃ = K₀(ρ/ρ_l)^γ_l (the thermodynamic c²);
///   mixture:         p = p_sat, c from Wood's formula 1/(ρc²) = α/(ρ_v c_v²) + (1 − α)/(ρ_l c_l²) with
///                    each phase's c² at its saturation state;
///   vapour  (α = 1): p = (γ_v − 1)ρC_v T, c² = γ_v p/ρ.
/// The homogeneous equilibrium model of Saurel et al. (1999) as formulated by Messahel et al. (2018),
/// docs/references.rst, with one difference: the paper's liquid c² = γ_l(p + K₀)/ρ holds the saturation
/// state fixed, where this one differentiates p_sat and ρ_l along T. Its vapour p = ρRT is the one above,
/// (γ_v − 1)C_v = 461.3 J/(kg K). The vapour pressure jumps up from p_sat at the vapour boundary, 0.1 % at
/// 300 K, 15 % at 500 K, 31 % at 550 K: the ideal-gas vapour leaves the saturation curve as T rises.
struct WaterPhaseChange : EOSBase<WaterPhaseChange> {
    static constexpr const char* name = "WaterPhaseChange";  ///< the input's `type`
    /// The input keys, every one with a default for water: the vapour (`gamma_v`, `Lv0` the
    /// latent heat at T₀, `el0`, `cv_v`), the liquid (`K0`, `gamma_l`, `cv_l`), `T0`, the critical point
    /// (`pc`, `Tc`, `rhoc`), then the saturation polynomials' coefficients `psat_a1`–`6`, `rhol_b1`–`6`
    /// and `rhov_c1`–`6`. Their exponents, the form of the fits, are fixed: psat_m, rhol_n, rhov_k below
    /// (members, not static, as device code indexes them).
    static constexpr std::array<Param, 29> params{{
        optional("gamma_v", 1.327),    optional("Lv0", 2.5013e6),       optional("el0", 617.0),
        optional("cv_v", 1410.8),      optional("K0", 3.3e8),           optional("gamma_l", 7.5),
        optional("cv_l", 4186.0),      optional("T0", 273.15),          optional("pc", 2.2064e7),
        optional("Tc", 647.096),       optional("rhoc", 322.0),         optional("psat_a1", -7.85823),
        optional("psat_a2", 1.83991),  optional("psat_a3", -11.7811),   optional("psat_a4", 22.6705),
        optional("psat_a5", -15.9393), optional("psat_a6", 1.77516),    optional("rhol_b1", 1.99206),
        optional("rhol_b2", 1.10123),  optional("rhol_b3", -0.512506),  optional("rhol_b4", -1.75263),
        optional("rhol_b5", -45.4485), optional("rhol_b6", -6.75615e5), optional("rhov_c1", -2.02957),
        optional("rhov_c2", -2.68781), optional("rhov_c3", -5.38107),   optional("rhov_c4", -17.3151),
        optional("rhov_c5", -44.6384), optional("rhov_c6", -64.3486),
    }};
    static constexpr int kPsatA = 11;          ///< where psat_a1 is in `params`; then rhol_b1, rhov_c1, 6 apart
    static constexpr int kRholB = kPsatA + 6;  ///< where rhol_b1 is in `params`
    static constexpr int kRhovC = kRholB + 6;  ///< where rhov_c1 is in `params`
    static_assert(kRhovC + 6 == params.size());
    static constexpr int kNewtonIterations = 16;  ///< the temperature solve's evaluations: 8 + 8 Newton

    Real gamma_v = 0;                                 ///< the vapour's γ
    Real Lv0     = 0;                                 ///< the latent heat at T₀
    Real el0     = 0;                                 ///< the liquid's energy at T₀
    Real cv_v    = 0;                                 ///< the vapour's heat capacity
    Real K0      = 0;                                 ///< the liquid's stiffness
    Real gamma_l = 0;                                 ///< the liquid's exponent
    Real cv_l    = 0;                                 ///< the liquid's heat capacity
    Real T0      = 0;                                 ///< the reference temperature
    Real pc      = 0;                                 ///< the critical pressure
    Real Tc      = 0;                                 ///< the critical temperature
    Real rhoc    = 0;                                 ///< the critical density
    Real psat_a[6]{};                                 ///< p_sat's coefficients (`psat_a1`–`6`)
    Real rhol_b[6]{};                                 ///< ρ_l's coefficients (`rhol_b1`–`6`)
    Real rhov_c[6]{};                                 ///< ρ_v's coefficients (`rhov_c1`–`6`)
    Real psat_m[6] = {1.0, 1.5, 3.0, 3.5, 4.0, 7.5};  ///< p_sat's exponents
    Real rhol_n[6] = {1.0 / 3, 2.0 / 3, 5.0 / 3, 16.0 / 3, 43.0 / 3, 110.0 / 3};  ///< ρ_l's exponents
    Real rhov_k[6] = {2.0 / 6, 4.0 / 6, 8.0 / 6, 18.0 / 6, 37.0 / 6, 71.0 / 6};   ///< ρ_v's exponents

    WaterPhaseChange() = default;  ///< unset parameters (all 0)
    /// Values in the order of `params`.
    explicit WaterPhaseChange(const std::array<Real, params.size()>& values)
        : gamma_v(values[0]),
          Lv0(values[1]),
          el0(values[2]),
          cv_v(values[3]),
          K0(values[4]),
          gamma_l(values[5]),
          cv_l(values[6]),
          T0(values[7]),
          pc(values[8]),
          Tc(values[9]),
          rhoc(values[10]) {
        for (int i = 0; i < 6; ++i) {
            psat_a[i] = values[kPsatA + i];
            rhol_b[i] = values[kRholB + i];
            rhov_c[i] = values[kRhovC + i];
        }
    }

    /// p and c at (ρ, eint).
    KOKKOS_FUNCTION PressureSound evalImpl(Real rho, Real eint) const {
        const Real T = temperature(rho, eint);
        return pressureSound(rho, T);
    }

    /// eint giving pressure p at density ρ: bisection on T over [278 K, T_c), where p increases with T at
    /// fixed ρ (below ~277 K the liquid's density rises with T and its pressure falls; at the vapour
    /// boundary p jumps up, never down, the vapour's being above p_sat over 278–565 K), then eint(T).
    KOKKOS_FUNCTION Real energyFromPressureImpl(Real rho, Real p, Real /*eint*/) const {
        Real lo = 278.0, hi = upperT();
        for (int it = 0; it < 64; ++it) {
            const Real mid   = Real(0.5) * (lo + hi);
            const Real below = Real(pressureSound(rho, mid).p < p);
            lo               = below * mid + (1 - below) * lo;
            hi               = below * hi + (1 - below) * mid;
        }
        return energy(rho, detail::constant(Real(0.5) * (lo + hi))).v;
    }

    /// T and α at (ρ, eint).
    KOKKOS_FUNCTION ThermoState thermoStateImpl(Real rho, Real eint) const {
        const Real T       = temperature(rho, eint);
        const Saturation s = saturation(detail::constant(T));
        return {T, voidFraction(detail::constant(rho), s).v};
    }

   private:
    /// The saturation state at T, with derivatives along T.
    struct Saturation {
        detail::Dual psat;  ///< p_sat
        detail::Dual rhol;  ///< ρ_l,sat
        detail::Dual rhov;  ///< ρ_v,sat
    };

    /// The highest T the solves take: just below T_c, where θ = 0.
    KOKKOS_FUNCTION Real upperT() const { return Tc - Real(1e-3); }

    /// p_sat, ρ_l and ρ_v at T.
    KOKKOS_FUNCTION Saturation saturation(detail::Dual T) const {
        using detail::constant;
        const detail::Dual theta = constant(1) - T / constant(Tc);
        detail::Dual sp = constant(0), sl = constant(1), sv = constant(0);
        for (int i = 0; i < 6; ++i) {
            sp = sp + constant(psat_a[i]) * detail::pow(theta, psat_m[i]);
            sl = sl + constant(rhol_b[i]) * detail::pow(theta, rhol_n[i]);
            sv = sv + constant(rhov_c[i]) * detail::pow(theta, rhov_k[i]);
        }
        return {constant(pc) * detail::exp(constant(Tc) / T * sp), constant(rhoc) * sl,
                constant(rhoc) * detail::exp(sv)};
    }

    /// α = clamp((ρ − ρ_l)/(ρ_v − ρ_l), 0, 1) at the saturation state s.
    KOKKOS_FUNCTION static detail::Dual voidFraction(detail::Dual rho, const Saturation& s) {
        return detail::clamp01((rho - s.rhol) / (s.rhov - s.rhol));
    }

    /// The energy balance's eint(T) at density ρ.
    KOKKOS_FUNCTION detail::Dual energy(Real rho, detail::Dual T) const {
        using detail::constant;
        const Saturation s       = saturation(T);
        const detail::Dual alpha = voidFraction(constant(rho), s);
        const detail::Dual y     = detail::min1(alpha * s.rhov / constant(rho));
        const detail::Dual el    = constant(cv_l) * (T - constant(T0)) + constant(el0);
        const detail::Dual ev    = constant(cv_v) * (T - constant(T0)) + constant(el0 + Lv0);
        return el + y * (ev - el);
    }

    /// T at (ρ, eint), with round-off over 278–565 K. In a pure phase the balance is linear in T, so T is
    /// the liquid's T_l = T₀ + (eint − e_l0)/C_l or the vapour's T_v = T₀ + (eint − e_l0 − L_v)/C_v, taken
    /// when the state is that phase there (ρ ≥ ρ_l(T_l), ρ ≤ ρ_v(T_v)): the balance increases with T,
    /// so that root is the one. Otherwise the state is a mixture, whose balance is smooth and convex up
    /// to the phase boundary at ρ (ρ_v(T_k) = ρ below ρ_c, ρ_l(T_k) = ρ above) and kinked there: T_k by
    /// Newton on ln ρ_sat(T) − ln ρ, then Newton on the balance from just below T_k, which converges
    /// from that side without crossing the kink (a Newton started across it cycled). Each Newton runs a
    /// fixed kNewtonIterations / 2; the phases are selected by masks.
    KOKKOS_FUNCTION Real temperature(Real rho, Real eint) const {
        const Real T_v = T0 + (eint - el0 - Lv0) / cv_v, T_l = T0 + (eint - el0) / cv_l;
        const Real vapour = Real(rho <= saturation(detail::constant(clampT(T_v, 200))).rhov.v);
        const Real liquid =
            Real(rho >= saturation(detail::constant(clampT(T_l, 200))).rhol.v) * Real(T_l <= upperT()) * (1 - vapour);
        // The boundary at ρ; on the liquid side above 278 K, where ρ_l falls with T (it peaks near 277 K).
        const Real below_c = Real(rho < rhoc);
        const Real k_min   = below_c * 200 + (1 - below_c) * 278;
        Real T             = below_c * 500 + (1 - below_c) * upperT();
        for (int it = 0; it < kNewtonIterations / 2; ++it) {
            const Saturation s   = saturation({T, 1});
            const detail::Dual r = {below_c * s.rhov.v + (1 - below_c) * s.rhol.v,
                                    below_c * s.rhov.d + (1 - below_c) * s.rhol.d};
            T                    = clampT(T - (Kokkos::log(r.v) - Kokkos::log(rho)) * r.v / r.d, k_min);
        }
        const Real T_k = T, lo = Kokkos::max(T_v, Real(200));
        T = T_k * (1 - Real(1e-9));  // the mixture's side of the kink, and its derivative
        for (int it = 0; it < kNewtonIterations / 2; ++it) {
            const detail::Dual e = energy(rho, {T, 1});
            // e increases with T over the documented range (e.d > 0); the floor keeps the step finite.
            T = Kokkos::min(Kokkos::max(T - (e.v - eint) / Kokkos::max(e.d, Real(1e-300)), lo), T_k);
        }
        return liquid * T_l + vapour * T_v + (1 - liquid - vapour) * T;
    }

    /// T clamped into [t_min, upperT()].
    KOKKOS_FUNCTION Real clampT(Real T, Real t_min) const { return Kokkos::min(Kokkos::max(T, t_min), upperT()); }

    /// p and c at (ρ, T): the phase from α at T, selected by masks.
    KOKKOS_FUNCTION PressureSound pressureSound(Real rho, Real T) const {
        const Saturation s = saturation({T, 1});
        const Real psat = s.psat.v, rhol = s.rhol.v, rhov = s.rhov.v;
        const Real unclamped = (rho - rhol) / (rhov - rhol);
        const Real liquid = Real(unclamped <= 0), vapour = Real(unclamped >= 1), mixture = 1 - liquid - vapour;
        const Real alpha = voidFraction(detail::constant(rho), s).v;
        // Liquid: the thermodynamic c² of K₀((ρ/ρ_l(T))^γ_l − 1) + p_sat(T), T = T(eint) alone.
        const auto liquid_c2 = [&](Real r, Real p, Real stiff) {
            return gamma_l * stiff / r + p / (r * r * cv_l) * (s.psat.d - gamma_l * stiff / rhol * s.rhol.d);
        };
        const Real stiff_l = K0 * Kokkos::pow(rho / rhol, gamma_l);
        const Real p_l     = stiff_l - K0 + psat;
        const Real p_v     = (gamma_v - 1) * rho * cv_v * T;
        const Real c2_v    = gamma_v * (gamma_v - 1) * cv_v * T;  // = γ_v p_v/ρ, at any ρ
        const Real c2_lsat = liquid_c2(rhol, psat, K0);           // the liquid at its saturation state
        const Real c2_m    = 1 / (rho * (alpha / (rhov * c2_v) + (1 - alpha) / (rhol * c2_lsat)));
        const Real p       = liquid * p_l + mixture * psat + vapour * p_v;
        const Real c2      = liquid * liquid_c2(rho, p_l, stiff_l) + mixture * c2_m + vapour * c2_v;
        return {p, Kokkos::sqrt(Kokkos::max(c2, Real(0)))};
    }
};
static_assert(EOSType<WaterPhaseChange>);

}  // namespace sphiros
