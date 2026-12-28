# The water phase-change EOS

Type: build
Status: done
Blocked by: 19
Assignee: Claude

## Goal

Add the reference's water phase-change EOS (`eos_water_phase_change`, `int_force.f90:871-1153`) as `type: WaterPhaseChange`: liquid, liquid–vapour mixture at saturation, and vapour, with the saturation curves of water.

Spec: [spec.md](../../sphiros-architecture/spec.md) §4.1; ticket [18](18-eos-types.md) (which dropped it); ADR 0002, ADR 0004.

## The model

- Temperature T from the energy balance at the current (ρ, u), by fixed-point iteration (the reference's `iflag = 2`): T = [ρu − α(ρ_v,sat e_v,sat − ρ_l,sat e_l,sat)]/(ρ_l,sat C_v,l) + T₀ − e_l0/C_v,l, with the void fraction α = (ρ − ρ_l,sat)/(ρ_v,sat − ρ_l,sat) clamped to [0, 1].
- Saturation pressure, liquid and vapour densities from the Oldenbourg polynomials (the reference's a, b, c coefficients and exponents, critical point p_c, T_c, ρ_c).
- Liquid (α = 0): p = K₀((ρ/ρ_l,sat)^γ_l − 1) + p_sat(T). Mixture: p = p_sat(T), c from Wood's formula. Vapour (α = 1): p = (γ_v − 1)ρu.
- Every parameter (γ_v, L_v(T₀), e_l0, C_v,v, K₀, γ_l, C_v,l, T₀, the critical point, the polynomial coefficients) comes from the input, with the reference's values as documented defaults.

## Decisions (user, 2026-12-27)

- **Water only:** the two Schmidt cavitation models are not built.
- **Stateless:** every evaluation starts the iteration from T₀ and runs a fixed number of iterations, checked to converge to 1e-8 over the model's range. The EOS stays a pure p(ρ, u), with no per-Particle state; branches become masks or selects (G-02).

## Decisions (user, 2026-12-28, at the start)

- **Newton, not the fixed point.** From T₀ the reference's fixed-point iteration needs up to ~190
  iterations and does not reach 1e-8 in 200 for thin mixtures (α near 1), so it cannot be stateless.
  Newton on the same energy balance, from T₀, a fixed 16 iterations (14 reach 4.5e-9 over 275–570 K).
  Above ~580 K the reference's balance has two roots: the documented range stops below.
- **Three fixes to the reference, documented as differences:**
  1. Vapour p = (γ_v − 1)ρC_v,v T (the reference's (γ_v − 1)ρu counts the latent heat in u, and p
     jumps ×5–6 at the mixture/vapour boundary; this one meets p_sat there to ~0.1 %);
  2. Wood's sound speed with each phase's own density and c² (the reference uses the mixture density);
  3. the energy balance with the mass fractions: u = (1 − y)e_l(T) + y e_v(T), y = min(αρ_v,sat/ρ, 1),
     so a liquid's energy is u (the reference uses ρu/ρ_l,sat). The reference's liquid c² is the
     thermodynamic c² of this form, unchanged.
- **T and α are output fields:** an optional EOS hook gives them; `temperature` and `void_fraction` are
  selectable output fields computed when written (0 for an EOS without them). No per-Particle state.
- **Validation:** unit seams, plus a 1D cavitation case (water pulled apart into a mixture) against the
  general-EOS exact Riemann solver with an independent Python model of this EOS, gated like the 1D
  cases (regression mode in CI).

## Out of scope

- The Schmidt cavitation models.
- A per-Particle temperature state.

## Decisions made while building (2026-12-28)

- **Newton, safeguarded, from a bracket.** Plain Newton from T₀ stalled at the 200 K clamp in thin
  mixtures. As e_l(T) ≤ u ≤ e_v(T) in every phase, T lies between the vapour's and the liquid's
  temperature at u (each exact in its own phase): the bracket starts there, shrinks with the residual's
  sign, and a Newton step leaving it is replaced by the bisection. Still 16 iterations, a fixed count;
  12 already reach 2e-13 over 280–565 K in every phase. **Replaced (2026-12-28, found by the coverage
  build with GCC 13):** that Newton cycled between the two sides of the kink at the vapour boundary on
  12 of 812 grid states (up to 5 % off; GCC 15 escaped by one ulp on the sweep's state). Now: the
  pure phases exactly (T_l or T_v when self-consistent), the mixture by 8 Newton iterations for the
  boundary T_k (ln ρ_sat(T) = ln ρ) and 8 on the balance from just below it, round-off (≤ 6e-16) on
  8064 states over 278–565 K, compressed liquid to 1.5 ρ_l included; the hard states are in the
  sweep test. `energyFromPressure` bisects on T over
  [278 K, T_c): below ~277 K the liquid's density rises with T and its pressure falls.
- **The vapour meets p_sat only at low T:** its pressure is above p_sat at the boundary by 0.1 % at
  300 K, 0.8 % at 350 K, 15 % at 500 K, 31 % at 550 K (the decision's "~0.1 %" held near 300 K only):
  the ideal-gas vapour with a constant C_v leaves the saturation curve. Always above, so p(T) at fixed
  ρ still increases and `energyFromPressure`'s bisection holds.
- **A fourth difference, found in review:** the reference's dρ_l/dT carries a spurious ρ_c/(T − T_c)
  (its sum starts at 1); the derivatives here are exact (forward-mode `Dual`), 2e-7 to 1.3 % in the
  liquid's c² over 278–565 K. The range is documented as 278–565 K, what the tests sweep.
- **The polynomial exponents are fixed**, the 18 coefficients input keys (`psat_a1`–`6`, `rhol_b1`–`6`,
  `rhov_c1`–`6`): the exponents are the form of the fits. 29 keys in all.
- **`temperature` and `void_fraction` are Derived fields of their own group, `Thermo`**, allocated only
  when the output selects them and some Part's EOS knows them (`hasThermoState`; user: "allocate T and
  volume fraction only if needed", "I don't want extra allocation with zeroes"); selected without such
  an EOS, the writer leaves them out of the files with a notice. Never
  haloed nor checkpointed, filled by `SpatialSolver::fillThermoState` just before each write
  (`OutputWriter::beforeEachWrite`), from the EOS hook `thermoStateImpl` ({0, 0} for the others).
- **Case 07, hot water pulled apart** (550 K, p_sat + 1 MPa, ±10 m/s): the exact solution takes the
  mixture's thermodynamic (homogeneous equilibrium) sound speed, which sets the characteristics, not
  Wood's (`eos_models.WaterPhaseChange.c_equilibrium`); measured in |x| ≤ 0.05 m (`Case1D.window`),
  which the walls' waves reach only after 5.2e-4 s. Ladder 1000–8000 Particles (the coarsest
  rung, CI's regression run, ~8 s); orders ρ 0.54, p 0.51. `riemann_eos.star` brackets
  by steps of 10 % down, not halving, so a rarefaction's isentrope is not integrated far past p*.
- **The EOS table** grows to 5.2 KB (8 slots of the water's 47 Reals); Kokkos CUDA passes functors over
  4 KB through constant memory.
