# Rate evaluation for Inviscid, `number_density`

Type: build
Status: done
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

- [x] A uniform-state lattice stays at rest (rates ≈ 0 to round-off) in D = 1, 2, 3.
- [x] Pair terms are antisymmetric where expected: total momentum and total energy rates sum to ≈ 0 on a periodic-like interior test. (Energy: in 1D, and in 2D/3D with α_v = 0, because of the reference Fortran code's full-v_ij momentum dissipation; user decision, spec §7.4.)
- [x] Results match between OpenMP and the brute-force neighbour backend.

## Out of scope

- `mass`/`volume` discretisations, density initialiser, non-Inviscid material models (after Sod).

## Done

- `src/spatial_solvers/spatial_solver.hpp`: `SpatialSolver<D, Kernel, Disc, Search = BVHSearch>` with `computeRates` (stages 1–9 for Inviscid, `number_density`) and a no-op `project`; `SpatialSolverConfig<D>` (EOS and material-model tables, Part maps, η, `Dissipation`, mirror planes) and `RateStats{min_h_over_vsig}`. Pair functors gather into i, masks instead of branches (approaching pairs, cross-Part conduction, the self pair's r = 0).
- `src/driver/solver_config.hpp`: `spatialSolverConfig<D>(SimulationInput)`. `Dissipation` moved to `common/dissipation.hpp`.
- A store with the gradient group (non-Inviscid models) is refused with `std::logic_error`; Euler allocates no optional group, so stage 7 and ∇v are skipped. No external forces yet (gravity is off everywhere).
- Decisions (user, 2026-12-24): the reference Fortran code's full-v_ij momentum dissipation kept (energy exact in 1D, or with α_v = 0); CFL v_sig = max over pairs of v_sig,v. Both in spec §7.4.
- Superseded (user, 2026-12-25, build ticket 14): the default momentum dissipation is now radial, v_r r̂, which conserves energy in every D; the reference Fortran code's full v_ij is `viscosity: full`. The 2D Sedov case lost 24% of its energy with it (spec §7.4).
- Tests (`tests/spatial_solvers/rates.cpp`, 22, OpenMP and CUDA): two Particles against `two_particles.py` (an independent transcription of the reference formulas) in 1D, 2D (oblique v_ij), receding, and without cross-Part conduction; a uniform lattice in a slip mirror box at rest for both kernels × D = 1, 2, 3 with v_sig = 2c; momentum conserved in every D with full dissipation, energy in 1D and with α_v = 0; BVH and brute force agree with mirror ghosts. `tests/driver/solver_config.cpp`. Fifteen mutations all caught. Review fixes: config-level refusal of non-Inviscid Parts, a host part_id range check, `Dissipation` trivially-copyable assert.
