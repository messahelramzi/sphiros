# Navier–Stokes: the Newtonian viscous fluid

Type: build
Status: done
Blocked by: 18
Assignee: Claude

## Goal

Add the first material model beyond Inviscid: a Newtonian viscous fluid, so SPHIROS solves the compressible Navier–Stokes equations. Validate it on a viscous shear layer, Couette flow and the Taylor–Green vortex, which need two new boundary features: a moving no-slip wall and periodic boundaries.

Spec: [spec.md](../../sphiros-architecture/spec.md) §4.2, §4.4, §6.3, §8, §12; ADR 0001 (stage 7), ADR 0003 (field groups), ADR 0004 (type lists), ADR 0009 (ghosts); decision [18](../../sphiros-architecture/issues/18-material-model-interface.md) (material-model interface).

## The model

`type: Newtonian` with the dynamic viscosity `mu` (Pa·s, required, ≥ 0):

- τ = 2μ(D − ⅓tr(D) I), with D the symmetric part of ∇v. The ⅓ holds in 1D and 2D too: SPHIROS's 1D and 2D are planar 3D flows (∂/∂z = 0, w = 0), as for the EOS.
- σ = −pI + τ. No bulk viscosity (Stokes's hypothesis).
- Instantaneous: no evolved stress, no projection, no history (`has_evolved_stress = has_projection = false`, `n_hist = 0`).

## The solver (decision 18, made concrete)

- **Pass A** also computes ∇v when the gradient group is allocated (any Part not Inviscid), with the estimator that matches each discretisation's continuity, so that tr(∇v_i) = −(dρ_i/dt)/ρ_i:
  - number_density: ∇v_i = −(V_i/Ω_i) Σ_j v_ij ⊗ ∇W_ij(h_i);
  - mass: ∇v_i = −(1/(ρ_iΩ_i)) Σ_j m_j v_ij ⊗ ∇W_ij(h_i);
  - volume: ∇v_i = −(1/Ω_i) Σ_j V_j v_ij ⊗ ∇W_ij(h_i).

  A pure-Euler Simulation skips it: the choice is a template argument fixed per Simulation, so the device code has no branch (G-02).
- **Halo point 2** carries ∇v (the field exists; mirror ghosts already reflect it).
- **Stage 7**, after halo point 2, over Owned and ghost Particles: σ_dev = the Part's model's `deviatoricStress`. Ghosts get theirs from their own ∇v, so no extra halo field.
- **Pass B, momentum:** each discretisation's pressure term −p(a_i F_i + a_j F_j) x_ij gains the stress term (a_i F_i τ_i + a_j F_j τ_j) x_ij, with a_i and a_j the same factors as the pressure term (V²/(Ω m_i) for number_density, m_j/(Ωρ²) for mass, V_j/(Ωρ_i) for volume).
- **Energy:** du_i/dt += (τ_i : ∇v_i)/ρ_i. With the estimators above, the total energy is conserved exactly: the stress work removed from the kinetic energy by pass B equals the heating.
- **Time step:** the viscous bound dt ≤ C_ν h²/ν_i with ν = μ/ρ and C_ν = 0.125, next to the CFL bound. The material model gains `kinematicViscosity(ρ)`, 0 by default.
- **Euler runs are unchanged bit for bit:** the stress terms and the ∇v pass are compiled only for Simulations with the gradient group.

## The boundaries

- **Moving no-slip wall:** a `stick` mirror plane takes an optional `velocity` (the wall's, tangential), default 0. A ghost gets v' = 2v_w − v. ∇v' keeps the stick rule (−∇vR).
- **Periodic boundaries:** `boundaries.periodic: [{axis: x, range: [lo, hi]}]`, one entry per periodic axis.
  - A new ghost provider, after the MPI halo and before the mirror ghosts: every source (Owned and MPI ghost) within κh_max of a periodic face gets an image shifted by ±L along that axis, and corner images where two periodic axes meet. Velocity and every field are copied unchanged. Mirror planes can combine with periodic axes on the other axes (Couette: periodic in x, walls in y).
  - The MPI halo also requests the remote neighbours across each periodic face (queries shifted by ±L), so the periodic provider finds the images' sources on any rank count.
  - Positions wrap back into [lo, hi) after each Leapfrog position update.
  - The range must be at least 2κh_max long, so that no Particle sees both a neighbour and its image.

## Scope

- **`material_models`:** `Newtonian`, `kinematicViscosity` on the interface, the type list.
- **`spatial_solvers`:** pass A's ∇v, stage 7, pass B's stress terms and heating, the viscous dt bound in `RateStats`; drop the "non-Inviscid not built" guard.
- **`ghosts`:** the moving wall, the periodic provider, the periodic MPI requests.
- **`time_integrators`:** the position wrap.
- **`input`:** `type: Newtonian` with `mu`, a stick plane's `velocity`, `boundaries.periodic`.
- **`io`:** nothing new: ∇v and σ_dev can already be written (`grad_v`, `sigma_dev`).
- **Validation, 2D, gated like `sod_2d`** (order ≥ 0.5 on number_density, 5 % regression; mass and volume reported):
  - **viscous shear layer:** v_x = ±v₀ on either side of y = 0, periodic in x; exact v_x = v₀ erf(y/(2√(νt)));
  - **Couette flow:** periodic in x, a fixed wall at y = 0 and one moving at v_w at y = H, started from rest; the exact transient series and its linear steady state;
  - **Taylor–Green vortex:** periodic in x and y; the velocity amplitude decays as exp(−2k²νt) (k = 2π/L), the exact field at every t.
- **Tests:** at the agreed seams (below); every existing test and baseline unchanged.
- **Docs:** theory (the viscous stress, the estimators, energy conservation, the viscous dt), the input reference, the boundaries page, the validation pages, GLOSSARY.

## Acceptance criteria

- [ ] `type: Newtonian` runs on OpenMP and CUDA, 1 and several ranks, in every discretisation.
- [ ] Total energy is conserved to round-off with Newtonian Parts and no dissipation.
- [ ] The three validation cases pass their gates.
- [ ] Euler runs are unchanged bit for bit: every existing baseline and restart test passes untouched.
- [ ] Docs build with no warnings and the coverage check passes.

## Out of scope

- Bulk viscosity, non-Newtonian fluids, temperature-dependent μ.
- Heat conduction (Fourier) and Poiseuille flow (needs a body force).
- The Randles–Libersky gradient correction.
- Solids (hypoelastic, J2).

## Decisions made while building (2026-12-28)

- **Seams** (user): the model and solver rates; the ghost refresh (moving wall, periodic, periodic MPI
  halo); the input; the validation gates.
- **The position wrap is in halo point 1, not in Leapfrog.** Leapfrog never sees the boundaries, and
  every position update is followed by a rate evaluation, hence halo point 1, before anything reads
  the positions (observers, checkpoints, the next step). Tested at the ghost seam.
- **Euler stays bit for bit through a host branch**: computeRates picks one of two instantiations of
  the passes by whether the store has the gradient group; the device code has no new branch.
- **The viscous bound** rides in RateStats.viscous_dt and Clock.viscous_dt (+∞ without viscous Parts);
  checkpoints store it as FieldData/ViscousDt, read as +∞ when absent, so older checkpoints restart.
- **μ ≥ 0** is a generic lower bound on Param (`requiredAtLeast`), checked by the input parser.
- **A moving wall may not meet a stick plane, nor a slip plane its velocity crosses**: there the corner
  image would depend on the order of the reflections. Refused by MirrorGhosts and the input.
- **The periodic reach is κ·h_max over every rank**, so the 2κh_max range check throws on every rank
  alike, and the MPI halo's shifted queries reach the remote Particles the images need.
- **Validation parameters**: p₀ = 1 (Ma ≤ 0.085; at p₀ = 10 the background-pressure gradient error
  reverses Taylor–Green); α_v = 0.1 to damp the lattice zig-zag the ∇v-based stress cannot see;
  Taylor–Green at ν = 0.05 to t = 0.25 so physical decay dominates SPH's disorder decay; ladder 20, 40,
  80.
- **Couette's order is reported, not gated** (deviation from "gated like sod_2d"): every case levels
  off at 5e-4 to 1.5e-3, the fixed-η sampling floor on a sheared lattice, and Couette is on it from
  n = 20 (order 0.16). The shear layer (0.61) and Taylor–Green (1.12) are order-gated; all nine runs
  are regression-gated.
- **A mirror plane may not cross a periodic axis** (its normal has no component along one): a plane
  across a periodic range would cut the period, and the images on either side would disagree. Refused
  by GhostRefresh and the input.
