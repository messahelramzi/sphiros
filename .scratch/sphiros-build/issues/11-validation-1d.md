# 1D validation tooling and gates

Type: build
Status: open
Blocked by: 10

## Goal

Prove the 1D results against exact solutions.

Spec: [spec.md](../../sphiros-architecture/spec.md) §12.

## Scope

- `tests/validation/` (numpy, h5py, pytest): exact Riemann solvers for ideal and stiffened gas.
- Cases: `examples/sod.yaml` (γ = 1.4) and Fortran 1D cases 01 (γ = 5/3, dt = 1e-4, t_end = 0.2), 02, 03 converted to the schema.
- Gates from spec §12: L1 of ρ, v, p, u at t_end on the 400/800/1600/3200 ladder; convergence order ≥ 0.5 for ρ and p; pressure L1 ≤ Fortran + 10% on 01–03; stored SPHiros values with a > 5% regression failure.
- Run cases 02–03 with `conductivity_across_parts` true and false and record the recommendation.

## Acceptance criteria

- [ ] All gates pass in CI (OpenMP); the recommendation for `conductivity_across_parts` is written down.

## Out of scope

- 2D cases (ticket 14).
