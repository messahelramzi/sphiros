# 2D planar Sod and Sedov

Type: build
Status: done
Blocked by: 11

## Goal

Extend validation to 2D.

Spec: [spec.md](../../sphiros-architecture/spec.md) §12.

## Scope

- Planar Sod on a 2D lattice with mirror planes (corners exercised), exact reference from the 1D Riemann solver.
- Sedov–Taylor in 2D (cylindrical) with the exact self-similar solution added to the tooling.
- Equivalent resolution ladder and the same gates.

## Acceptance criteria

- [x] Both 2D cases pass their gates in CI (OpenMP): `ctest -L validation` runs `validation_2d_gates`.

## Out of scope

- The reference Fortran code's 2D cases.

## Decisions

- (user, 2026-12-25) Planar Sod on the strip [0, 1] × [0, 0.05] with mirror planes on all four sides, equal spacing on both sides, n = 100–800 per unit length. Sedov on the quarter domain with symmetry planes, E/4 in the 2 × 2 corner Particles, n = 25–200. Orders against the linear resolution; L1 weighted by m/ρ; the same 0.5 order and 5% regression gates; Sedov's u reported, not gated.
- (user, 2026-12-25) The default momentum dissipation is now radial (v_r r̂), which conserves energy in every D; `solver.dissipation.viscosity: full` keeps the reference Fortran code's full v_ij. Supersedes ticket 08's parity decision: Sedov lost 24% of its energy with it.
- (user, 2026-12-25) Sedov runs at `alpha_rho: 0`; the default stays 0.5. Density diffusion drained the blast's interior pressure.
- Planarity is gated at round-off up to n = 400 and at 1e-2 max |v_x| at n = 800, where the radial form lets round-off grow at the contact (spec §12).

## Done

- `tests/validation/sedov.py`: the exact Sedov–Taylor solution for ν = 1, 2, 3; `test_sedov.py` (ctest `validation_exact_sedov`) checks α against Kamm & Timmes, the swept mass, the strong-shock jump and the ambient gas. Four mutations, all caught.
- `cases_2d.py`, `test_gates_2d.py`, `baseline_2d.json`, ctest `validation_2d_gates` (label `validation`, its own work directory `runs_2d`); `harness.py` returns the whole point and velocity arrays and gives `errors_2d`. Gate mutations: the Sod interface, Sedov's radial velocity, the volume weight and the planarity bound were caught; a 5% error in Sedov's energy is not (−5% and +10% are).
- `Viscosity` in `src/common/dissipation.hpp`, the `viscosity` key, and PassB's blend (branch-free). Tests: the 2D pair in both forms against `two_particles.py`; energy conserved in every D by default; the full form loses energy in 2D and 3D and conserves it in 1D or with α_v = 0; the key parsed and refused. Mutations: three of four caught; the survivor (the parser's duplicate default) was removed.
- Results in spec §12; §7.4 updated; glossary: Artificial viscosity. OpenMP and CUDA (rates, the Sod regression, sod_ranks and mpi_halo on 2 and 4 ranks).
- The 2D/3D restart check left from ticket 13 is ticket 15.
