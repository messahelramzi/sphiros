# The gradient group and the Newtonian viscous fluid

Type: build
Status: ready
Blocked by: 17

## Goal

Run the first material model beyond Inviscid: a Newtonian viscous fluid, τ = 2μ(D − ⅓tr(D)I). This builds the parts of the rate evaluation that every non-Inviscid model needs (spec §6.3 stages 5–8): the velocity gradient in pass A, its ghost refresh, the material-model stage, and σ = −pI + σ_dev in the momentum and energy equations of the three discretisations. Hypoelastic and J2 solids (evolved stress, projection, history) come after, on the same path.

Spec: [spec.md](../../sphiros-architecture/spec.md) §4.2, §6.3, §7.3; decision [18](../../sphiros-architecture/issues/18-material-model-interface.md); ADR 0003 (field groups), ADR 0004 (type lists and traits).

## What exists

- **Fields:** the gradient field group (`grad_v`, `sigma_dev`). It is allocated when any Part's model is not Inviscid, and `grad_v` is refreshed at halo point 2.
- **Mirror ghosts:** `MirrorGhosts` reflects ∇v at the planes (slip R∇vR, stick −∇vR).
- **Material models:** `MaterialModelBase` with `deviatoricStress`, `effectiveSoundSpeed` and the traits; `Inviscid` is the only type.
- **What refuses:** `SpatialSolver` rejects every non-Inviscid model and any store with the gradient group ("not built yet (after Sod)").

## Scope

- **`material_models`:**
  - `Newtonian` with one parameter, the dynamic viscosity `mu` (> 0). `deviatoricStressImpl` returns τ = 2μ(D − ⅓tr(D)I), with D the symmetric part of ∇v. `has_evolved_stress = false`, `has_projection = false`, `n_hist = 0`, and `effectiveSoundSpeed` keeps the default c_eos.
  - `Newtonian` is added to `MaterialModelTypes`, and the input accepts `{type: Newtonian, mu: …}`.
- **`spatial_solvers`:**
  - **Pass A** also gathers ∇v_i = Σ_j V_j (v_j − v_i) ⊗ ∇W_ij(h_i) when the gradient group is allocated. This is one runtime choice per Simulation, made on the host by launching another functor, with no device branch (G-02).
  - **Halo point 2** refreshes ∇v on MPI ghosts, then on mirror ghosts (already wired).
  - **Stage 7**, over Owned and Ghost Particles: σ_dev = `deviatoricStress(state, ∇v)` from each Particle's Part model. This is tag dispatch, as for the EOS.
  - **Pass B:** −pI becomes σ = −pI + σ_dev in the momentum of each discretisation. For `number_density`: dv_i/dt = (1/m_i) Σ_j [σ_i V_i²/Ω_i ∇W_i + σ_j V_j²/Ω_j ∇W_j]. The energy equation gets the matching work term (question 1).
  - **Refusals:** the "non-Inviscid not built yet" refusals go; evolved stress is still refused (solids).
- **`io`:** `sigma_dev`, and `grad_v` if wanted, become selectable output fields. The checkpoint needs nothing new, since both are derived fields recomputed at the first rate evaluation.
- **Tests:**
  - **Two Particles:** independent reference values for the three discretisations in 2D with `Newtonian`.
  - **Conservation:** momentum and total energy conserved to round-off with `Newtonian` Parts, also mixed with Inviscid Parts.
  - **∇v estimator:** on a linear velocity field it matches the exact gradient in the interior of a uniform lattice, in 1D, 2D and 3D.
  - **A uniform lattice at rest** stays at rest.
  - **Plumbing:** the stick and slip mirror images of ∇v and σ_dev, and the MPI halo of ∇v on 2 and 4 ranks.
  - **Seams:** BVH and brute force agree.
- **Validation:** a viscous case with an exact solution, gated like the others (question 2).
- **Docs:** the theory page (σ in the momentum and energy, the ∇v estimator), the input reference (`Newtonian`, `mu`), the validation page, and GLOSSARY (Material model: the families built). Every new entity is documented (`check_doc_coverage.py`).

## Acceptance criteria

- [ ] A Simulation with `Newtonian` Parts runs on OpenMP and CUDA, on 1 and several ranks, with any discretisation.
- [ ] The rates match independent two-Particle values; momentum and energy are conserved to round-off.
- [ ] ∇v is exact for a linear field in the lattice interior.
- [ ] The viscous validation case passes its gates.
- [ ] Inviscid-only runs are unchanged bit for bit (no gradient group is allocated; the existing baselines and restart tests pass untouched).
- [ ] Docs build with no warnings and the coverage check passes.

## Questions to settle before starting

1. **The energy work term.** Spec §7.3 writes it as (1/ρ_i) s_i : D_i, with D_i from pass A's ∇v. That is the continuum form, and it conserves total energy only approximately. The alternative is the pairwise form matched to the momentum equation, the way the PdV term matches continuity, which conserves energy to round-off. For `number_density` that is du_i/dt = −(1/m_i) Σ_j (σ_dev,i V_i²/Ω_i) : (v_ij ⊗ ∇W_i). Which one?
2. **The validation case.** Proposed: a decaying shear wave in 2D. v_x = A cos(πy/H) e^{−ν(π/H)²t} on [0, L] × [0, H] with slip planes on all sides; slip walls give the wave's zero shear stress there, and ∂v_x/∂x = 0 keeps the flow incompressible. The gates would be the decay rate against ν(π/H)² over a resolution ladder, and the amplitude's L1 error. External forces, which Poiseuille flow needs, are not built.
3. **The artificial viscosity in the viscous case.** Run the validation case with α_v = 0, so that the physical viscosity alone is measured, or with the defaults, which add a resolution-dependent shear dissipation?
4. **Output.** Write `grad_v` as well as `sigma_dev`, or `sigma_dev` only?

## Out of scope

- Evolved stress, the Jaumann rate, projection and history (hypoelastic, J2), and the artificial stress for the tensile instability.
- The Randles–Libersky gradient correction (a later option behind the same field).
- External forces, periodic boundaries, and moving walls.
- New EOS types.
