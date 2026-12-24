# Liu leapfrog and the Driver loop

Type: build
Status: done
Blocked by: 05, 08

## Goal

Advance a Simulation in time.

Spec: [spec.md](../../sphiros-architecture/spec.md) §6.1, §6.2, §4.5.

## Scope

- `TimeIntegrator` extension point with `Leapfrog`: predict → `project(predict)` → evaluate → observe → update → `project(update)` → drift, with the variable-dt generalisation and the first-step form (spec §6.2).
- Cross-step fields (half-step ρ, u, v; previous rates; dt_{n−1}) registered in `Particles`.
- Driver: cold start (create Particles, sort the Owned Particles by (Part, space-filling-curve cell) once, one rate evaluation at t⁰), the loop to `end_time`/`max_steps`, fixed `dt` or `cfl` × the `MPI_Allreduce` min of `RateStats`, observer hook.

## Acceptance criteria

- [x] At fixed dt, a 1D test reproduces the Fortran `HALF_STEP`/`LEAP_FROG` update formulas exactly on a hand-made rate function.
- [x] With CFL, dt follows the estimate of the previous evaluation.
- [x] Observers see every field at the same tⁿ.

## Out of scope

- Restart (ticket 13).

## Done

- `src/time_integrators/leapfrog.hpp`: `Leapfrog<D>` (`start`, `evaluate`, `advance`) behind the `RateEvaluation` concept (computeRates + project), and `Clock{time, step, dt_previous}`. The cold start sets f^{−½} = f⁰ and dt₋₁ = 0, so the first update is the Fortran first step. After the update the state fields hold f^{n+½} (the Fortran's copies back); project(update) acts on them and is kept in the half fields. Evolved stress is refused for now. `ProjectionMode` moved to `common/choices.hpp`.
- `src/driver/time_loop.hpp`: `runTimeLoop<D>(particles, solver, TimeIntegration, observers, comm)`: dt fixed or cfl × MPI_Allreduce min of the evaluation at tⁿ, the last dt clamped onto end_time, max_steps, observers after every evaluation including t⁰ and the final state.
- `src/particles/sort_by_part_and_cell.hpp`: the start-up sort by (part_id, Morton code in a 2²¹-per-axis grid over the Owned bounding box), stable, through `Particles::permute`.
- `src/sphiros.cpp` runs the loop (progress every 500 steps). `examples/sod.yaml` reaches t = 0.2 in 1112 CFL steps (2.4 s, OpenMP), the same on 2 ranks. Discretisations other than number_density are an InputError at start-up.
- Decisions (user, 2026-12-24, spec §6.1): dt_n from the evaluation at tⁿ; clamp + final evaluation; the Clock in the Driver; a Sod regression against the Fortran in this ticket.
- Sod regression (`tests/validation/sod_fortran.cpp`): the Fortran 400-Particle air/air case (γ = 5/3, fixed dt 1e-4, 2001 steps) rerun from a scratch copy of comp_sph_fortran (gfortran 15, Open MPI 5.0.10; three edits that do not touch the numerics, listed in the data file header) and checked against the archived result; the final profile is stored in `tests/validation/data/sod_air_air_400_fortran.dat`. SPHiros matches it to max |Δx| 2.9e-5, mean |Δρ| 1.0e-4, |Δp| 2.2e-4 (renormalised Gaussian and half-step output explain the rest); tolerances about 2×. α_v = 0.9, a 1% PdV change or one step fewer all fail it.
- Tests: `leapfrog` (5: the Fortran loop bit for bit in 1D and 2D, exact constant-rate solutions at a variable dt, project order, evolved stress refused), `time_loop` (5), `sort_by_part_and_cell` (3), `sod_fortran` (1), on OpenMP and CUDA. Mutation checks on all three seams caught. New `sphiros_mpi_gtest_main` for tests that need MPI.
- Review follow-ups (2026-12-24):
  - Not done here: `solver.initial_density: summation` is parsed but not implemented, and no build ticket owns it; (correction, ticket 11: the Fortran re-sums ρ⁰ only when `init_reg` is true, false in this case, so the Sod regression has no such difference; ticket 11 implements the summation anyway). The `TimeIntegrator` extension point is concrete `Leapfrog<D>` selected by the dispatch's Integrator tag; a concept comes with a second scheme. Evolved stress (s) is refused until the solids tickets.
  - A failure inside the time loop now prints the rank and calls MPI_Abort (other ranks may be in a collective). A dt that no longer advances t throws. The sort refuses non-finite positions. The Driver, not Leapfrog, moves time and step on.
