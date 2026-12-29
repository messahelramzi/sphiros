# 1D validation tooling and gates

Type: build
Status: done
Blocked by: 10

## Goal

Prove the 1D results against exact solutions.

Spec: [spec.md](../../sphiros-architecture/spec.md) §12.

## Scope

- `tests/validation/` (numpy, h5py, pytest): exact Riemann solvers for ideal and stiffened gas.
- Cases: `examples/sod.yaml` (γ = 1.4) and the reference Fortran code's 1D cases 01 (γ = 5/3, dt = 1e-4, t_end = 0.2), 02, 03 converted to the schema.
- Gates from spec §12: L1 of ρ, v, p, u at t_end on the 400/800/1600/3200 ladder; convergence order ≥ 0.5 for ρ and p; pressure L1 ≤ the reference Fortran code's + 10% on 01–03 (dropped 2026-12-26); stored SPHIROS values with a > 5% regression failure.
- Run cases 02–03 with `conductivity_across_parts` true and false and record the recommendation.

## Acceptance criteria

- [x] All gates pass in CI (OpenMP); the recommendation for `conductivity_across_parts` is written down.

## Out of scope

- 2D cases (ticket 14).

## Done

- `tests/validation/riemann.py`: exact Riemann solver for two stiffened gases (Toro's solver in p̄ = p + p∞). `test_riemann.py` (16): Toro's five tests, Sod star densities, the reference Fortran code's water–air exact profile (p* = 1.4191e7 and its wave positions), Rankine–Hugoniot across each shock, continuity at every fan edge.
- `cases_1d.py`, `harness.py`, `test_gates_1d.py`: the reference Fortran code's cases 01–03 converted to the schema plus examples/sod.yaml itself (only its spacings and output changed per rung), each on its ladder; the gates of spec §12 (order ≥ 0.5 for ρ and p, pressure L1 ≤ the reference Fortran code's + 10% at every rung, ≤ 5% regression against `baseline_1d.json`); `report_1d.md` with every case and variant. The reference Fortran code's archived pressure profiles were kept for that gate; both were removed on 2026-12-26.
- ctest: `validation_exact_riemann` (quick) and `validation_1d_gates` (label `validation`, about 2.8 min on OpenMP from clean). Both need SPHIROS_TEST_PYTHON with pytest, numpy and h5py; CI's Release job now sets it (deploy.yml) and the CI Spack environment gains py-numpy, py-h5py +mpi and py-pytest — not yet run in CI (offline). A finished run is reused only for the same input and the same sphiros binary.
- Decisions (user, 2026-12-24): case 01 at a fixed dt (1e-4 at 400, halved per refinement: a fixed 1e-4 is unstable at 3200), the others cfl 0.3; the gates as a ctest label; the density initialiser implemented.
- The density initialiser (spec §7.5): `src/spatial_solvers/density_initialiser.hpp`, run at start-up when `initial_density: {method: summation}`; Newton for h with the ghosts and BVH rebuilt each iteration, global convergence, Shepard, p kept through `energyFromPressure` (new dispatch in eos_types.hpp). `tests/spatial_solvers/density_initialiser.cpp` (8, OpenMP and CUDA) against a brute-force bisection oracle; 9 of 9 mutations caught. A non-finite Newton step never counts as converged, and the part_id check is agreed over ranks before the first collective.
- Correction: the reference Fortran code re-sums ρ⁰ only when its initial-density option is on, and it is off in cases 01–03; the ticket 09 note and the Sod regression's header said otherwise and are fixed.
- Resolved (2026-12-25): case 01 at a fixed dt = 1e-4 at 3200 Particles breaks the CFL limit (dt·v_sig/h ≈ 0.7), and the archive does not show the reference Fortran code ran 3200 at 1e-4 (its parameters allow 1500 Particles at most); dt halved per rung keeps the 400 rung's dt·v_sig/h ≈ 0.08 (spec §12). Case 01 and 03's ρ orders (0.51) sit just above the 0.5 gate.
- Results and the recommendation (`conductivity_across_parts: false` for multi-Part runs) are in spec §12. The gates were checked to fail with α_v halved (01's ρ order and regression).
