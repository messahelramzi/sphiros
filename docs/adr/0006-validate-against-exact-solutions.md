# SPHiros is validated against exact solutions, not against the reference Fortran code

Status: accepted

SPHiros does **not** aim to reproduce the results of the reference Fortran code (Messahel & Zisis, *Smoothed particle hydrodynamics modeling of shocks*, chapters 10–13 of Khawaja & Moatamedi (eds.), *Multiphysics Modelling of Fluid-Particulate Systems*, Academic Press, 2020, pp. 285–356, ISBN 9780128183458; methodology: https://doi.org/10.1016/B978-0-12-818345-8.00011-1, validation: https://doi.org/10.1016/B978-0-12-818345-8.00012-3). Every known defect of that code is fixed and none is reproduced for parity. A result is accepted only against **exact solutions**:
- exact Riemann solutions for 1D tubes and for planar Sod in 2D;
- the self-similar Sedov–Taylor solution for the 2D blast.

Its archived pressure profiles were used only as a secondary "no worse than" check (dropped on 2026-12-26). We chose this because parity with it cannot be defined:
- it is unknown which source state produced the shipped results;
- some cases carry their own modified sources;
- 12 defects were found in it (the spec's list of defects).

## Considered options

- **Match the reference Fortran code's results within a tolerance.** Rejected: there is no trustworthy baseline, and it would mean reproducing known bugs.
- **Reproduce the defects behind a "compatibility" switch.** Rejected: it doubles the code paths for no physical value.

## Consequences

- **Formulation scope.** The fully compressible formulation is ported with its momentum discretisations `mass`, `volume` and `number_density`, and with the Gaussian and cubic-spline kernels. Its inverse-volume discretisation is broken and its intent is unknown, so it is dropped. The weakly compressible path is out of scope.
- **Results will differ from the reference Fortran code's.** The truncated Gaussian is renormalised over its 3h support (defect #4), so SPHiros's Sod profiles will differ slightly from its archived ones.
- **The first validation suite:**
  - the reference Fortran code's 1D cases 01 (at its own γ = 5/3), 02 and 03;
  - `examples/sod.yaml` (γ = 1.4);
  - planar Sod in 2D;
  - Sedov–Taylor in 2D.
- **Gates**, held in the test tooling (`tests/validation/`, Python):
  - L1 error of ρ, v, p and u against the exact solution at t_end, over a resolution ladder;
  - an observed convergence order of at least 0.5 for ρ and p;
  - pressure L1 no worse than the reference Fortran code's + 10% on cases 01–03 (dropped 2026-12-26);
  - CI fails on more than 5% regression against stored SPHiros values.
- **Dissipation** keeps the reference Fortran code's Price/Zisis signal-velocity form, with input coefficients that default to its values. It needs no term-by-term parity.
- **No LS-DYNA output.** There is no d3plot output and no converter. Output is VTKHDF through PDI.
