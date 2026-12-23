# Fortran algorithm inventory

Type: research
Status: resolved
Blocked by: 

## Question

Which SPH formulation does `/home/rawg/workspace/sphiros/comp_sph_fortran/source` actually implement? Cover: density scheme (summation vs. continuity), kernel function(s) and smoothing length handling, artificial viscosity form, internal-force discretisation, external forces, time integration scheme, neighbour search (kdtree2), Particle fields carried, and output formats. Cite file:line for each.

## Answer

Full note: `research/fortran-algorithm-inventory.md` on local branch `research/fortran-algorithm-inventory` (commit a355000). It is never merged. `param.inc` and the reference data are in `comp_sph_fortran/run_directory.tar.gz`.

The Fortran code is explicit, fully compressible, variable-h **grad-h SPH**. Every shipped example runs `sph_sol=2, pa_sph=4, skf=1, kd_coupling=.true.`.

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
- **EOS**: hard-wired by itype (1 = JWL, 2 = stiffened gas).
- **Output**: LS-DYNA d3plot using Intel-only `FORM='BINARY'`.

**Defects**: the note's §15 lists 12, for example `pa_sph=3` divides by velocity, input velocities are zeroed after reading, and the Monaghan energy term is missing its ½ factor. It is unknown which source state produced the shipped results.

**Validation assets** in the tarball: SPH result profiles, exact solutions, LS-DYNA ALE reference runs.

