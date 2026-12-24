# Liu leapfrog and the Driver loop

Type: build
Status: open
Blocked by: 05, 08

## Goal

Advance a Simulation in time.

Spec: [spec.md](../../sphiros-architecture/spec.md) §6.1, §6.2, §4.5.

## Scope

- `TimeIntegrator` extension point with `Leapfrog`: predict → `project(predict)` → evaluate → observe → update → `project(update)` → drift, with the variable-dt generalisation and the first-step form (spec §6.2).
- Cross-step fields (half-step ρ, u, v; previous rates; dt_{n−1}) registered in `Particles`.
- Driver: cold start (create Particles, sort the Owned Particles by (Part, space-filling-curve cell) once, one rate evaluation at t⁰), the loop to `end_time`/`max_steps`, fixed `dt` or `cfl` × the `MPI_Allreduce` min of `RateStats`, observer hook.

## Acceptance criteria

- [ ] At fixed dt, a 1D test reproduces the Fortran `HALF_STEP`/`LEAP_FROG` update formulas exactly on a hand-made rate function.
- [ ] With CFL, dt follows the estimate of the previous evaluation.
- [ ] Observers see every field at the same tⁿ.

## Out of scope

- Restart (ticket 13).
