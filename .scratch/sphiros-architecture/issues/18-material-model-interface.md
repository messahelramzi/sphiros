# Material-model interface for solids

Type: grilling
Status: resolved
Blocked by: 
Assignee: Ramzi MESSAHEL

## Question

What does the material-model extension point require, so that elastic and elasto-plastic solids fit the pipeline (ADR 0001 stage 7) without changing it? Decide:
- **Inputs**: ∇v from pass A, the EOS pressure, the current deviatoric stress s, history variables, and the material parameters.
- **Outputs**: σ = −pI + s for pass B, ds/dt as a rate field, and history updates. Are history variables evolved through rates by `Leapfrog`, or updated directly in stage 7?
- **Objective stress rate**: Jaumann or another, and where rotation enters, since ∇v is stored as a full D×D.
- **Tensile instability**: whether an artificial-stress correction (Monaghan/Gray) is part of the interface, an option, or out of scope.
- **The Euler case** (`Inviscid`): σ = −pI only, with no solid field group allocated (ADR 0003).
- How the per-type history count `n_hist` is declared (ADR 0004 traits).

## Answer

Resolved by grilling on 2026-12-24. No new ADR was written; ADR 0003 was amended. The reference Fortran code has no solid model (its EOS routine gives only p and c, and its stress is zeroed every step), so this is designed from scratch.

- **Families the interface must fit:**
  - **Inviscid** (Euler, σ = −pI), the only one built first;
  - **Newtonian viscous** (τ = 2μ(D − ⅓tr(D)I), instantaneous);
  - **hypoelastic** (evolved s);
  - **J2 elasto-plastic** (hypoelastic plus radial return, with history: εₚ and possibly temperature for Johnson–Cook).
- **∇v** is computed in pass A with the standard estimator ∇v_i = Σ_j V_j (v_j − v_i) ⊗ ∇W_ij(h_i), as a full D×D (ADR 0005). The Randles–Libersky kernel-gradient correction is a later option behind the same field.
- **Objective rate.** Jaumann: ds/dt = 2G(D − ⅓tr(D)I) + s·Ωᵀ + Ω·s, with the spin Ω taken from the antisymmetric part of ∇v.
- **Per-point interface** (CRTP, `KOKKOS_FUNCTION`, enforced by the `MaterialModelType` concept):
  - `deviatoricStress(state_i, ∇v_i) → SymTensor`, always required. Inviscid returns 0, Newtonian τ(D), solids their current s.
  - `deviatoricRate(state_i, ∇v_i) → SymTensor` (Jaumann ds/dt), required when the trait `has_evolved_stress` is true.
  - `project(state_i, mode)`, for example J2 radial return, required when `has_projection` is true.
  - `effectiveSoundSpeed(c_eos, ρ)`, defaulting to c_eos; a solid returns √(c² + 4G/(3ρ)). It is used by the CFL estimate and by the dissipation's signal speed.
  - Traits also declare `n_hist` (ADR 0004).
- **Stage 7** (per Particle, after the second ghost refresh) writes σ = −pI + s_dev as a derived field, and ds/dt as a rate field.
- **Momentum and energy.** Each discretisation (`mass`, `volume`, `number_density`) replaces −P·I with σ. Number density, for example, becomes dv_i/dt = (1/m_i) Σ [σ_i V_i²/Ω_i ∇W(h_i) + σ_j V_j²/Ω_j ∇W(h_j)]. The energy equation gets the matching σ : D work term. For Inviscid both reduce exactly to the pressure forms.
- **Plasticity inside Liu's leapfrog.** The rate-evaluation seam gains one SPH-agnostic hook, `project(Particles&, mode)`.
  - `Leapfrog` calls it after the predictor (`mode = predict`: clamp the predicted s to the yield surface only) and after the update (`mode = update`: clamp s^{n+½} and increment history).
  - The Spatial solver calls each Part's material `project`. For Inviscid and Newtonian it does nothing.
- **History variables** change only in `mode = update`, along the half-step chain. They have no rate fields, are cross-step state in `Particles`, are permuted on reorder, and are written to checkpoints.
- **Field groups (amends ADR 0003):**
  - the **gradient group** (∇v, σ_dev) is allocated when any Part's model is not Inviscid;
  - the **evolved-stress group** (s, ds/dt, history up to n_hist_max) is allocated when any model has `has_evolved_stress`.

  A pure-Euler run skips ∇v in pass A (one runtime branch per Simulation).
- **Tensile instability.** The Monaghan/Gray artificial stress is designed as an optional extra pass-B pair term scaled by (W_ij/W(Δp))ⁿ. It is off by default, an option of the solid formulation, and implemented after the first elastic case.
