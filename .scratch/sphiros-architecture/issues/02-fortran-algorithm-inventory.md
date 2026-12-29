# Reference Fortran code algorithm inventory

Type: research
Status: resolved
Blocked by: 

## Question

Which SPH formulation does the reference Fortran code actually implement? Cover: density scheme (summation vs. continuity), kernel function(s) and smoothing length handling, artificial viscosity form, internal-force discretisation, external forces, time integration scheme, neighbour search (kdtree2), Particle fields carried, and output formats.

## Answer

The reference Fortran code is not distributed with SPHiros; its method and validation are published in Messahel & Zisis, *Smoothed particle hydrodynamics modeling of shocks*, chapters 10–13 of Khawaja & Moatamedi (eds.), *Multiphysics Modelling of Fluid-Particulate Systems*, Academic Press, 2020, pp. 285–356, ISBN 9780128183458; methodology: https://doi.org/10.1016/B978-0-12-818345-8.00011-1, validation: https://doi.org/10.1016/B978-0-12-818345-8.00012-3.

The reference Fortran code is explicit, fully compressible, variable-h **grad-h SPH**. Every example runs the compressible solver with the number-density discretisation and the Gaussian kernel.

- **Density**: continuity equation in number-density form, dρ_i/dt = (m_i/Ω_i) Σ v_ij·∇W(h_i), with the Ω grad-h correction. Summation density is used only for an optional initialisation.
- **Kernel and h**: Gaussian truncated at 3h, not renormalised. A cubic spline is also available. h = 1.2(m/ρ)^{1/d} is recomputed from the evolved ρ every step.
- **Momentum**: −(1/m_i) Σ [P_i V_i²/Ω_i ∇W(h_i) + P_j V_j²/Ω_j ∇W(h_j)].
- **Energy**: du = (P/ρ²)·dρ/dt + dissipation.
- **Dissipation**: Price/Zisis signal-velocity terms on ρ, v and u, for approaching pairs only.
- **External force**: gravity only, off in all examples.
- **Time integration**: Liu-style leapfrog with fixed dt and no CFL condition.
- **Neighbours**: kdtree2 fixed-radius search, rebuilt every step, symmetric test (d < κh_i or d < κh_j).
- **Boundaries**: mirror ghosts on planes.
- **MPI**: replicated data plus `MPI_ALLREDUCE`.
- **EOS**: hard-wired by material type (JWL or stiffened gas).
- **Output**: LS-DYNA d3plot using Intel-only `FORM='BINARY'`.

**Defects**: 12 were found (spec §12), for example its inverse-volume discretisation divides by velocity, input velocities are zeroed after reading, and the Monaghan energy term is missing its ½ factor. It is unknown which source state produced its archived results.

**Validation** (the citation's chapter 12): SPH result profiles, exact solutions, LS-DYNA ALE reference runs.

