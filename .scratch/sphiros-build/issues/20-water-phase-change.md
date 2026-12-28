# The water phase-change EOS

Type: build
Status: ready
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

## To decide when the ticket starts

- Whether T and α are written as output fields, and how an EOS exposes them.
- The validation: unit seams only, or also a 1D cavitation case (and its reference).

## Out of scope

- The Schmidt cavitation models.
- A per-Particle temperature state.
