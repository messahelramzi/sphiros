# Reference parity and validation policy

Type: grilling
Status: resolved
Blocked by: 02
Assignee: Ramzi MESSAHEL

## Question

What is SPHiros's relationship to the Fortran reference results? Which formulation is the first target: only `pa_sph=4` grad-h with the Gaussian kernel, or all `pa_sph` variants, and is the weak-compressible path in scope? For each defect in §15 of the *Fortran algorithm inventory*, is it reproduced for parity or fixed, and what tolerance counts as matching the shipped results or the exact solutions? Is LS-DYNA d3plot output parity required, or a new format plus a converter? Do the dissipation terms need exact parity?

## Answer

Resolved by grilling on 2026-12-24. The ADR is `docs/adr/0006-validate-against-exact-solutions.md`.

- **Relationship to the Fortran.** Exact solutions are the acceptance criterion, and the shipped Fortran pressure profiles are only a secondary "no worse than" check. There is no attempt at Fortran parity. The reasons:
  - the source state behind the results is unknown;
  - some cases carry their own sources (for example `1D_examples/01_air_air_stiff_stiff/art_visc.f90`);
  - 12 defects are known;
  - the shipped `results/` hold only SPH **pressure** profiles, plus exact and LS-DYNA ALE profiles.
- **Formulation scope.** The fully compressible formulation (`sph_sol=2`) in full:
  - momentum discretisations `pa_sph` 1 (standard grad-h, m_j/ρ²), 2 (1/ρ_i Σ V_j) and 4 (V², used by every example), as options;
  - Gaussian and cubic-spline kernels.

  `pa_sph=3` is broken (it divides by velocity, `int_force.f90:155`) and its intent is unknown, so it is dropped. The weakly compressible path is out of scope.
- **Defects (§15 of the inventory).** All are fixed and none is reproduced:

  | defect | what happens to it |
  |---|---|
  | #1 | dropped together with `pa_sph=3` |
  | #4 | the truncated Gaussian is renormalised over its 3h support; the only fix that changes Sod results |
  | #7 | input velocities are honoured |
  | #12 | the compressible path's PdV ordering (dρ/dt before artificial diffusion) is kept |
  | #3 | goes to *Kernel and smoothing-length interface* |
  | #2, #5, #11 | in paths that are not ported |
  | #6 | in the XSPH option (compressible path, but off in every example), which is out of scope (*Rate-evaluation interface*) |
  | #8, #9, #10 | go away by design (ADR 0004, VTKHDF output, ADR 0001) |

- **Dissipation.** The same Price/Zisis signal-velocity model on ρ, v and u, for approaching pairs only. Its coefficients are input parameters that default to the Fortran values. There is no term-by-term parity.
- **Output.** VTKHDF only, written through PDI's HDF5 plugin. There is no LS-DYNA d3plot, no converter and no XDMF.
- **First validation suite.**
  - 1D: Fortran cases 01 (air–air, at its own γ = 5/3, dt = 1e-4, t_end = 0.2), 02 and 03 (stiffened gas), plus `examples/sod.yaml` (γ = 1.4).
  - 2D: planar Sod on a 2D lattice, with its exact reference from the 1D Riemann solver, and the Sedov–Taylor blast in 2D (cylindrical), with the exact self-similar solution.
  - Later, not part of the first suite: cases 04–06, which need JWL, Tait and Grüneisen EOS types, and the 2D Fortran cases, which have no exact solution.
  - Out of scope: case 07 (phase change).
- **Test tooling** lives in `tests/validation/` (Python: numpy, h5py reading the VTKHDF output, pytest), separate from the C++ unit tests. It contains:
  - exact Riemann solvers for ideal and stiffened gas;
  - an exact Sedov solution;
  - L1 error of ρ, v, p and u at t_end over a resolution ladder (400/800/1600/3200 in 1D, an equivalent ladder in 2D);
  - observed convergence order of at least 0.5 for ρ and p;
  - pressure L1 no worse than the Fortran's + 10% on cases 01–03;
  - CI that fails on more than 5% L1 regression against stored SPHiros values.

  All tolerances live in the tooling.
