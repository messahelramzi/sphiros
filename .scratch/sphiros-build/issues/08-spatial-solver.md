# Rate evaluation for Inviscid, `number_density`

Type: build
Status: open
Blocked by: 03, 04, 06, 07

## Goal

`computeRates(Particles<D>&)` running the nine stages of spec §6.3 for the Euler case.

Spec: [spec.md](../../sphiros-architecture/spec.md) §6.3, §7.

## Scope

- Stages 1–9 of spec §6.3: h, EOS, ghost refresh (mirror), BVH build, pass A (Ω sums, continuity dρ/dt), finish Ω + halo point 2, material model (Inviscid, owned + ghost), pass B (momentum with σ, energy, Price/Zisis dissipation, local min h/v_sig), assembly.
- Equations of spec §7.1–§7.4 for `number_density`; dissipation coefficients and `conductivity_across_parts` from input; PdV uses dρ/dt before artificial diffusion.
- `RateStats` with the local CFL minimum; a `project(Particles&, mode)` that does nothing for Inviscid.
- Pure-Euler run skips ∇v and allocates no optional group.

## Acceptance criteria

- [ ] A uniform-state lattice stays at rest (rates ≈ 0 to round-off) in D = 1, 2, 3.
- [ ] Pair terms are antisymmetric where expected: total momentum and total energy rates sum to ≈ 0 on a periodic-like interior test.
- [ ] Results match between OpenMP and the brute-force neighbour backend.

## Out of scope

- `mass`/`volume` discretisations, density initialiser, non-Inviscid material models (after Sod).
