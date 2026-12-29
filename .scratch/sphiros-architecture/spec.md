# SPHIROS architecture spec

Status: complete, 2026-12-24. This is the destination of the wayfinder map [map.md](map.md).

It collects decisions recorded elsewhere and makes none of its own. Each section links the ticket (`issues/NN-*.md`) or ADR (`docs/adr/NNNN-*.md`) that holds the reasoning. Where a later ticket amended an earlier one, this spec states the amended form. Vocabulary follows `GLOSSARY.md`: Simulation, Part, Particle, Owned Particle, Ghost Particle, EOS, Material model, Kernel, Smoothing length, Pair interaction, Time step.

The first target is the **Sod shock tube** (§15). The spec is meant to be sliced with `/to-spec` → `/to-tickets`.

---

## 1. Scope

**In scope:**
- An explicit, fully compressible, variable-h grad-h SPH hydrocode in C++20.
- On-node parallelism through Kokkos on OpenMP, CUDA and HIP. The code stays SYCL-safe.
- Distributed memory through MPI.
- Dimensions D = 1, 2, 3, chosen at compile time and all instantiated.
- Fluids are built first: Euler. The interfaces also fit Navier–Stokes, hypoelastic and J2 elasto-plastic solids.
- Several Parts, each with its own EOS and material model. Parts may share an EOS instance.

**Out of scope** (see the map's *Out of scope* section):
- load balancing and migration;
- multi-stage integrators;
- 2D axisymmetric (r–z);
- the weakly compressible path and the inverse-volume discretisation;
- phase change (the reference Fortran code's case 07);
- XSPH;
- boundary conditions other than mirror planes;
- contact algorithms between bodies;
- running SYCL on Intel GPUs;
- GPU performance tuning;
- parity with the reference Fortran code.

**Reference:** the reference Fortran code, Messahel & Zisis, *Smoothed particle hydrodynamics modeling of shocks*, chapters 10–13 of Khawaja & Moatamedi (eds.), *Multiphysics Modelling of Fluid-Particulate Systems*, Academic Press, 2020, pp. 285–356, ISBN 9780128183458; methodology: https://doi.org/10.1016/B978-0-12-818345-8.00011-1, validation: https://doi.org/10.1016/B978-0-12-818345-8.00012-3, serves as a reference for algorithms and validation only ([02](issues/02-fortran-algorithm-inventory.md), [ADR 0006](../../docs/adr/0006-validate-against-exact-solutions.md)).

---

## 2. Modules and dependencies

Source: [01](issues/01-time-step-pipeline.md), [ADR 0001](../../docs/adr/0001-two-pass-callback-pipeline.md).

| module | owns | depends on |
|---|---|---|
| `common` | `Real`, small tensor values (`SymTensor<D>`, `Tensor<D>`), `TypeList`, `TypeTable`, parameter declarations | Kokkos |
| `particles` | `Particles<D>`, field descriptors, capacity, `PointCloud` (the host arrays `io` reads and `input` turns into Particles, ADR 0010) | Kokkos, `common` |
| `eos` | EOS types, the EOS type list | Kokkos |
| `material_models` | material-model types, their type list | Kokkos, `eos` (for p) |
| `kernels` | kernel types, their type list | Kokkos |
| `neighbour_search` | BVH, `DistributedTree`, `SymmetricSphere`, the brute-force backend | Kokkos, ArborX, `particles` |
| `ghosts` | the ghost-refresh seam: MPI halo and mirror providers, the `Decomposition` seam | `particles`, `neighbour_search`, MPI |
| `spatial_solvers` | rate evaluation, the formulation, the density initialiser, `project` | `eos`, `material_models`, `kernels`, `neighbour_search`, `ghosts`, `particles` |
| `time_integrators` | the `TimeIntegrator` extension point and `Leapfrog` | `particles` and the rate-evaluation interface only |
| `io` | VTKHDF output, checkpoints and initial-Particle files (ADR 0010), host staging | `particles`, PDI, HDF5 |
| `input` | YAML parsing, validation, the name → (tag, slot) mapping | yaml-cpp, the type lists |
| `driver` | the time loop, dt, observers, the CLI (CLI11), the start-up `switch` | everything |

**Dependency rules:**
- Dependencies point inward. Every module may use `common` (added in build ticket 03, 2026-12-24); it is listed once here, not in each row.
- No device-side module includes `io` or `input`.
- `common` and the extension-type headers (`eos`, `kernels`, `material_models`) never include yaml-cpp, `input` or ArborX. CMake target links enforce this (DEV-07).
- Only `neighbour_search` includes ArborX.

---

## 3. Particle data model

Sources: [07](issues/07-particle-data-model.md), [ADR 0003](../../docs/adr/0003-single-particle-store.md), amended by [16](issues/16-rate-evaluation-interface.md) and [18](issues/18-material-model-interface.md).

**Layout:**
- **One store, `Particles<D>`.** It's a fixed struct with one named Kokkos View per field (struct of arrays), all in the default device memory space. There is no UVM, no `SharedSpace` and no host mirror in the core.
- **Vectors** are `View<Real*[D]>`, using each backend's default layout (LayoutLeft on GPU).
- **Symmetric tensors** are `View<Real*[NSym(D)]>`, with NSym = 1, 3, 6 in a fixed Voigt-like order.
- **∇v** is stored as a full `[D][D]` tensor.
- **`using Real = double;`** is set at build time and is not a template parameter.

**Slots:**
- Owned Particles occupy `[0, n_owned)`.
- Ghost Particles are appended after them, in `[n_owned, n_owned + n_ghost)`. MPI ghosts come first, then mirror ghosts.
- A neighbour index ≥ n_owned identifies a Ghost Particle, so no flag is needed.

**Capacity:**
- Capacity is larger than size. `ensureCapacity(n)` grows every field together, by a factor such as 1.25×.
- Growth happens only at the start of a ghost refresh or at a step boundary, never inside a kernel.

**Identity:**
- Each Particle has an `int64` global id. It is assigned once when the initial Particles are created (rank offset + local index) and never changes.
- No array index survives a step.

**Part membership:**
- Each Particle carries a `part_id`.
- Its EOS and material model come from captured Part → (EOS tag, slot) and Part → (material tag, slot) tables.
- Owned Particles are sorted by the key (Part, space-filling-curve cell), so each Part is a contiguous, spatially ordered range. This keeps the per-Particle tag dispatch (ADR 0002) from diverging, except in the few warps that straddle a Part boundary.
- The sort runs only at start-up and after a restart, right after the one-time partition. `part_id` never changes and Particles never migrate, so the Part grouping holds for the whole run. Ghost Particles are not sorted; they never evaluate an EOS.

**Field classes.** Each field has exactly one class:

| class | fields | slots | in a halo | in checkpoints |
|---|---|---|---|---|
| constant | m, `part_id`, global id | owned + ghost | halo point 1 | yes |
| evolved state | x, v, ρ, u (+ s and history for solids) | owned + ghost | halo point 1 | yes |
| leapfrog cross-step | half-step ρ, u, v (+ s); previous rates; dt_{n−1} | owned | no | yes |
| derived per step | h, p, c, Ω (+ ∇v, σ_dev) | owned + ghost | h, p, c at point 1; Ω (and ∇v) at point 2 | no |
| rates | dv/dt, dρ/dt, du/dt (+ ds/dt) | owned | no | yes, as the previous rates |
| intra-step temporaries | private to `Leapfrog` | owned | no | no |

**Optional field groups.** Each is allocated for every Particle or for none:
- the **gradient group** (∇v, σ_dev), when any Part's material model is not Inviscid;
- the **evolved-stress group** (s, ds/dt, history `View<Real**>(n, n_hist_max)`), when any model has `has_evolved_stress`.

A pure-Euler run allocates neither group, and pass A then skips ∇v.

**Field descriptors.** A host-side list holds, for each field, its name, View, class, halo point and output flag. It drives the halo exchange, output and restart, so none of them hard-codes field names.

**Reordering.** Particles may be permuted at a step boundary, for example sorted along a space-filling curve. Every field is permuted together, including the cross-step fields. How often to do it is performance tuning. Any re-sort uses the same (Part, cell) key, so Parts stay contiguous.

---

## 4. Static polymorphism (CRTP) scheme

Sources: [03](issues/03-polymorphism-on-device.md), [06](issues/06-crtp-dispatch-granularity.md), [08](issues/08-from-input-to-types.md), [15](issues/15-crtp-coding-rules.md), [ADR 0002](../../docs/adr/0002-per-point-extension-points-single-kernel.md), [ADR 0004](../../docs/adr/0004-closed-type-lists-from-input.md).

**Shape of every extension point:**
- A CRTP base `Base<Impl>` with `KOKKOS_FUNCTION` forwarders to public `Impl` methods.
- It exposes **per-point or per-pair** device functions only. No extension point launches a kernel; only the Spatial solver does (DEV-03).
- Types are trivially copyable and are captured by value.
- Device code uses no virtuals, function pointers, `std::variant`, `std::tuple` or recursion (DEV-01). It also uses no exceptions, RTTI, `std::cout` or `long double` (DEV-08).

**Two kinds of choice:**

| kind | families | mechanism |
|---|---|---|
| mixed per Particle | EOS, material model | Each family has a compile-time `TypeList<…>`. The tag is the index in the list. Inside the kernel, a tag + `switch` is generated by a fold over the indices. Each type has a fixed-capacity `Kokkos::Array` parameter table (for example 8 instances), captured by value. |
| one per Simulation | kernel, formulation/discretisation, integrator, external forces, dimension D | A host runtime `switch` at start-up calls a Spatial solver template already instantiated for that combination. All combinations are instantiated, and CMake options trim them (`SPHIROS_KERNELS`, `SPHIROS_DIMENSIONS`, …). |

**Type requirements:**
- Each type declares `static constexpr const char* name` and its scalar parameters by name, with optional defaults. It is constructible from them.
- Types that need more than scalars get a specialised parser in `input`.
- Large data, such as a tabulated EOS, goes in View members, so the object stays trivially copyable.

**Enforcement:**
- A C++20 concept per family (`EOSType`, `KernelType`, `MaterialModelType`, …) is required when a type is added to its list. The concept includes `static_assert(std::is_trivially_copyable_v<…>)` (DEV-02, DEV-04).
- Compile-time traits declare the combinations a type needs, and `input` checks them at start-up.

### 4.1 EOS
- **`eval(state) → (p, c)`:** a per-point function that takes ρ, u and the type's parameters.
- **`energyFromPressure(ρ, p, u) → u`:** mandatory. It's used by the density initialiser. Where p does not depend on the energy (a Barotropic EOS, a JWL with burn fraction 0) it returns the current u unchanged ([build 18](../sphiros-build/issues/18-eos-types.md)). Input never gives pressure: every state is density and internal energy, and the EOS computes p (user, 2026-12-24).
- **Types:**
  - `IdealGas`: p = (γ−1)ρu, with a `pcutoff`. It replaces the current name `EOSLinearGas`.
  - `StiffenedGas`: with `pinf`.
  - `Tait` (barotropic, with a `pcutoff`), `JWL`, `JWLIsentropic` (barotropic) and `MieGruneisen` (LS-DYNA's form): build ticket 18. Every parameter comes from the input; the reference parameter sets are documented, not built in.
  - **Burn fraction:** an option of `JWL` and `JWLIsentropic` (`v_cj`, off by default), stateless: F = clamp((1 − V)/(1 − V_CJ), 0, 1) from the current density (user, 2026-12-26). The irreversible form (the largest F reached) needs a per-Particle history and is not built.
- **Not built:** the reference code's phase-change models (Schmidt cavitation, water with temperature), dropped from build 18 (user, 2026-12-26).
- **Stage:** one kernel over the Owned Particles, with mixed types dispatched per Particle. Ghost Particles never evaluate an EOS.

### 4.2 Material model ([18](issues/18-material-model-interface.md))
- `deviatoricStress(state_i, ∇v_i) → SymTensor`: always required. Inviscid returns 0, Newtonian returns τ = 2μ(D − ⅓tr D·I), and solids return their evolved s.
- `deviatoricRate(state_i, ∇v_i) → SymTensor`: the Jaumann rate ds/dt = 2G(D − ⅓tr D·I) + s·Ωᵀ + Ω·s, where Ω is the spin (the antisymmetric part of ∇v). Required when `has_evolved_stress`.
- `project(state_i, mode)`: for example a J2 radial return. Required when `has_projection`. History changes only in `mode = update`.
- `effectiveSoundSpeed(c_eos, ρ)`: defaults to c_eos. A solid returns √(c² + 4G/(3ρ)). It feeds the CFL estimate and v_sig.
- **Traits:** `has_evolved_stress`, `has_projection`, `n_hist`.
- **Families the interface fits:** Inviscid (built first), Newtonian viscous, hypoelastic, J2 elasto-plastic.
- **Tensile instability:** the Monaghan/Gray artificial stress is designed in as an optional pass-B pair term, off by default, and built after the first elastic case.

### 4.3 Kernel ([11](issues/11-kernel-and-smoothing-length.md))
- **Functions:** `W(r, h)`, `gradWFactor(r, h)` (∇W = F · r_ij) and `dWdh(r, h)`.
- **Constants:** a `constexpr` support factor κ and a normalisation σ_D for each D.
- **All three return exactly 0 for r ≥ κh** (DEV-05). Symmetric pairs reach functors with κh_i ≤ d < κh_j.
- **Types:**
  - Gaussian: κ = 3, renormalised over its 3h support (fixes defect #4);
  - cubic spline: κ = 2.

### 4.4 Spatial solver and formulation
- One formulation, `compressible`, with a **discretisation** option, one per Simulation:

  | option | status |
  |---|---|
  | `mass` | option (built, ticket 17) |
  | `volume` | option (built, ticket 17) |
  | `number_density` | default |

  The discretisation selects the matched density equation, momentum equation and Ω mass factor together (§7.1–7.3); it is a template argument of the Spatial solver and the density initialiser, so device code has no branch on it.
- **Rate evaluation:** `RateStats SpatialSolver<D, …>::computeRates(Particles<D>&)` works in place (§6).
- **Projection:** `project(Particles<D>&, mode)` forwards to each Part's material model.
- **Density initialiser** (§7.5).

### 4.5 Time integrator ([16](issues/16-rate-evaluation-interface.md))
- The `TimeIntegrator` extension point has one implementation, `Leapfrog`.
- It sees only `particles` and the rate-evaluation interface (`computeRates`, `project`). It knows nothing about SPH or plasticity.

### 4.6 Other seams
- **External forces:** a one-per-Simulation per-point term in stage 9. Gravity is the only candidate, and it's off in every example.
- **Neighbour-search backends:** the ArborX BVH (production) and an O(N²) brute force (tests).
- **Ghost providers:** the MPI halo and mirror planes, behind one ghost-refresh seam.
- **`Decomposition`:** a one-time space-filling-curve partition. Load balancing comes later behind the same seam.

---

## 5. Neighbour search

Sources: [04](issues/04-arborx-neighbour-search.md), [13](issues/13-neighbour-search-interface.md), [ADR 0008](../../docs/adr/0008-exact-symmetric-neighbours-via-custom-arborx-predicate.md).

**Interface:**
- `build(Particles<D>, κ)` runs once per step.
- `forEachPair(functor)` calls `functor(i, j, x_ij[D], r²)` for every pair, through ArborX **pure callbacks**. **No neighbour list is stored.**
- A pair functor writes only to i (gather, no atomics).

**The neighbour criterion** is the same everywhere: **d < max(κh_i, κh_j), self included.** It applies to pass A, pass B, the density initialiser and the MPI send-lists.

**Implementation:**
- Leaves are `Sphere{x_j, κh_j}`, holding only an index through an `IndexableGetter` over `Particles`.
- The query predicate is the custom geometry `SymmetricSphere{x_i, κh_i}`:
  - a sphere–box test at internal nodes;
  - the exact max test at leaves;
  - registered through `GeometryTraits` as a sphere.

  Its `intersects` overloads are found by ADL. ArborX 2.1 still calls `intersects` unqualified.
- Queries cover only `[0, n_owned)`. The coordinate type is `Real`.

**Guarantees and their guards:**
- Each match produces exactly one callback, and the self pair is delivered exactly once.
- The guards: no `early_exit`, a pinned ArborX version, and a counting test.
- If they ever fail, the fallback is a CRS list feeding the same functors.

**Rebuilds:**
- The BVH is built after h is updated (stage 1), so leaf radii match the queries.
- The density initialiser rebuilds the BVH on every Newton iteration.

**Tests** (`tests/neighbour_search/`, on every backend, for D = 1, 2, 3 with a jump in h):
- each Particle's neighbour set matches brute force;
- the self pair arrives exactly once;
- callback calls = pairs + N;
- a multi-rank case checks ghost sets and pair sets against a gathered brute force.

---

## 6. Time step pipeline

Sources: [01](issues/01-time-step-pipeline.md), [16](issues/16-rate-evaluation-interface.md), [14](issues/14-mpi-ownership-and-halo.md), [18](issues/18-material-model-interface.md), [ADR 0001](../../docs/adr/0001-two-pass-callback-pipeline.md), [ADR 0009](../../docs/adr/0009-fixed-ownership-distributedtree-ghosts.md).

### 6.1 Driver
- The Driver owns the time loop, time, termination (`end_time`, optional `max_steps`), dt and observers.
- **The dt_min stop** (user, 2026-12-25): a dt_n below `time_integration.dt_min` (default 1e-30, so only a collapsed dt), NaN or infinite stops the run after the observers at tⁿ. Every rank meets it at the same step, since dt is global. They write a checkpoint of the state at tⁿ together, to restart from and debug, and the run exits with an error naming it. Without a `checkpoint` section the prefix is `<simulation.name>_checkpoint`.
- **dt** is either the fixed `dt`, or `cfl` × the global minimum of h/v_sig. That global minimum is the `MPI_Allreduce` (min) of the local `RateStats` value from the previous rate evaluation: dt_n comes from the evaluation at tⁿ, the latest one before step n's update, so the cold-start evaluation gives dt₀ (user, 2026-12-24).
- **The end of a run:** the last dt is clamped so the run lands exactly on `end_time`, and the final state is predicted, evaluated and observed there. A run of N steps makes N + 1 rate evaluations and observations (user, 2026-12-24).
- **The run clock** `Clock{time, step, dt_previous, min_h_over_vsig}` is owned by the Driver and passed to the integrator; checkpoints save it with the cross-step fields (user, 2026-12-24). `min_h_over_vsig` is the global CFL bound from the evaluation at tⁿ, so a restart chooses the same dt_n without evaluating again (build ticket 13).
- **Cold start:**
  1. read the input;
  2. create the Particles (lattice or file, §10);
  3. partition once (`Decomposition`);
  4. run the optional density initialiser;
  5. do **one rate evaluation at t⁰**, which gives f'⁰ and the first CFL estimate.
- **Restart** (`--restart <file>`):
  1. every rank reads a contiguous block of the checkpoint, whatever the rank count that wrote it;
  2. partition once (the distributed partition: Morton keys to rank 0, places back, rows by `MPI_Alltoallv`), then sort each block by (Part, cell) (user, 2026-12-25: a restart may change the rank count);
  3. skip the density initialiser and the observation at tⁿ (made before the checkpoint), choose dt_n from the saved CFL bound, and go on with step n's update: no extra rate evaluation.

### 6.2 Leapfrog step (Liu's scheme, generalised to a variable dt)
Here f stands for ρ, u, v (and s for solids). dt_{n−1} is the previous step's dt and dt_n this step's.
1. **Predict:** fⁿ = f^{n−½} + (dt_{n−1}/2)·f'^{n−1}, then `project(predict)`, which only clamps.
2. **Evaluate:** `computeRates` at (xⁿ, fⁿ), giving f'ⁿ and `RateStats`.
3. **Observe:** observers (output, checkpoint, diagnostics) read `Particles` directly. At this point every field is at tⁿ.
4. **Update:** f^{n+½} = f^{n−½} + ((dt_{n−1} + dt_n)/2)·f'ⁿ, then `project(update)`, which clamps and increments history. Then drift: x^{n+1} = xⁿ + dt_n·v^{n+½}.

The first step is f^{½} = f⁰ + (dt₀/2)·f'⁰ and x¹ = x⁰ + dt₀·v^{½}. At a fixed dt the scheme is identical to the reference Fortran code's half-step start and leapfrog update. There is one rate evaluation per step.

### 6.3 Rate evaluation (`computeRates`)
The stages are logical. Per-Particle stages are single kernels, and pair stages are pure-callback queries.

| # | stage | over | writes |
|---|---|---|---|
| 1 | h = η(m/ρ)^{1/D} | owned | h |
| 2 | EOS (tag + `switch` per Particle) | owned | p, c |
| 3 | **ghost refresh, halo point 1**: the MPI halo (DistributedTree send-lists), then mirror ghosts | ghosts | m, `part_id`, gid, x, v, ρ, u, h, p, c (+ s) |
| 4 | build the BVH over owned + ghost | n/a | n/a |
| 5 | **pass A** (pair) | owned i | Σ for Ω_i, dρ_i/dt (continuity), ∇v_i (if the gradient group exists) |
| 6 | finish Ω; **halo point 2**: update Ω (and ∇v) in place on MPI ghosts, then copy them to mirror ghosts from their source index | owned, then ghosts | Ω (+ ∇v) |
| 7 | material model: σ = −pI + s_dev and ds/dt | owned + ghost | σ_dev, ds/dt |
| 8 | **pass B** (pair) | owned i | dv/dt, du/dt, dissipation on ρ, v and u, local min of h/v_sig |
| 9 | external forces and rate assembly | owned | rates |

- Stage 7 covers ghosts too, because pass B reads σ_j. It runs on ghosts from their refreshed p, s and ∇v. Confirmed by the user on 2026-12-24 when the spec was reviewed.
- A pure-Euler run skips ∇v in pass A and the deviatoric work in stage 7.
- There are two passes because pass B reads Ω_j.

---

## 7. Numerical method (compressible formulation)

Sources: [02](issues/02-fortran-algorithm-inventory.md), [10](issues/10-reference-parity-policy.md), [11](issues/11-kernel-and-smoothing-length.md), [18](issues/18-material-model-interface.md), [19](issues/19-interaction-across-parts.md).

**Notation:** V_j = m_j/ρ_j; ∇W_ij(h) is ∇_i W(|r_ij|, h); v_ij = v_i − v_j.

### 7.1 Smoothing length and Ω
- **h:** h_i = η(m_i/ρ_i)^{1/D}, with η defaulting to 1.2. h is algebraic: no h–ρ iteration and no h policy.
- **Ω:** Ω_i = 1 − (∂h_i/∂ρ_i) Σ_j m_* ∂W_ij(h_i)/∂h, where ∂h/∂ρ = −h/(Dρ).
  - m_* = m_i for `number_density`, and m_j otherwise (as in the reference Fortran code).
  - Ω is always computed; there is no `kd_coupling` switch.

### 7.2 Density
- Continuity only; there is no density extension point.
- `number_density`: dρ_i/dt = (m_i/Ω_i) Σ_j v_ij·∇W_ij(h_i).
- `mass`: dρ_i/dt = (1/Ω_i) Σ_j m_j v_ij·∇W_ij(h_i).
- `volume`: dρ_i/dt = (ρ_i/Ω_i) Σ_j V_j v_ij·∇W_ij(h_i).
- With one mass for every Particle, `mass` and `number_density` are the same equations (build ticket 17).
- **Defect #12:** the PdV term uses dρ/dt *before* artificial diffusion is added.

### 7.3 Momentum and energy
- **Momentum.** σ replaces −PI in every discretisation. For `number_density`:
  dv_i/dt = (1/m_i) Σ_j [σ_i V_i²/Ω_i ∇W_ij(h_i) + σ_j V_j²/Ω_j ∇W_ij(h_j)] + dissipation + external.
  For Inviscid this is exactly the reference Fortran code's −(1/m_i) Σ [P_i V_i²/Ω_i ∇W(h_i) + P_j V_j²/Ω_j ∇W(h_j)].
  For Inviscid, `mass`: dv_i/dt = −Σ_j m_j [P_i/(Ω_i ρ_i²) ∇W_ij(h_i) + P_j/(Ω_j ρ_j²) ∇W_ij(h_j)]; `volume`: dv_i/dt = −(1/ρ_i) Σ_j V_j [P_i/Ω_i ∇W_ij(h_i) + P_j/Ω_j ∇W_ij(h_j)]. σ for the other material models is written in with them. Every form conserves momentum and, with the energy equation below, energy.
- **Energy:** du_i/dt = (P_i/ρ_i²)(dρ_i/dt)_continuity + (1/ρ_i) s_i : D_i + dissipation. The s : D term is zero for Inviscid.
- **Across Parts:** every term applies unchanged, and each side uses its own Part's EOS values ([19](issues/19-interaction-across-parts.md)). Fluid–solid pairs use σ_i and σ_j directly.

### 7.4 Dissipation (Price/Zisis)
**Per pair:**
- r̂ = r_ij/|r_ij|, v_r = v_ij·r̂ and ρ̄ = (ρ_i + ρ_j)/2;
- F̂ = r̂·½(∇W_ij(h_i) + ∇W_ij(h_j));
- v_sig,k = √(c_eff,i² + β_k v_r²) + √(c_eff,j² + β_k v_r²) − v_r, for k ∈ {ρ, v, u}, with c_eff from `effectiveSoundSpeed`.

**Only for approaching pairs (v_ij·r_ij < 0):**
- density: dρ_i += Σ m_j/ρ̄ · α_ρ (P_i − P_j)/v_sig,ρ · F̂. It is driven by the pressure difference, so it vanishes at a contact in pressure equilibrium.
- momentum: dv_i += Σ m_j/ρ̄ · α_v v_sig,v **v_r r̂** · F̂ (`viscosity: radial`, the default), or with the full **v_ij** in place of v_r r̂ (`viscosity: full`, the reference Fortran code's form). The two are identical in 1D.
- energy: du_i −= Σ m_j/ρ̄ · (½ α_v v_sig,v v_r² − α_u v_sig,u (u_i − u_j)) · F̂.

**Parameters:**
- Defaults are the reference Fortran code's values: α_ρ = 0.5, β_ρ = 1, α_v = 1, β_v = 2, α_u = 0.5, β_u = 1.
- `conductivity_across_parts` (default `true`) drops the α_u term for pairs whose `part_id` differs.
- `viscosity` (default `radial`, user 2026-12-25): the momentum term's direction, above. Not the reference Fortran code's value, which is `full`.

**Conservation:** every pair term is antisymmetric, so total momentum is conserved. With `radial` the viscous work, Σ m_i v_i·dv_i = ½ Σ_ij c_ij v_r², is returned exactly by the ½ α_v v_sig v_r² heating, so total energy is exact in every D. With `full` the work is ½ Σ_ij c_ij |v_ij|², so in 2D/3D shear dissipates kinetic energy without heating. The reference Fortran code's form was kept for parity (user, 2026-12-24) until the 2D Sedov case (ticket 14) lost 24% of its energy by t_end at 200² Particles, independently of dt, and its shock lagged (r_s ∝ E^{1/4}): radial became the default (user, 2026-12-25).

**CFL estimate** (`RateStats`, not in the reference Fortran code): the local min over Owned i of h_i / v_sig,i, with v_sig,i = max over i's pairs (self included) of v_sig,v. At rest v_sig,i = 2c_i (user, 2026-12-24).

### 7.5 Density initialiser (start-up, optional; default `none`)
1. For each Particle, a Newton solve for h of η^D m_i/h^D = Σ_j m_* W(r_ij, h), then ρ_i = m_i(η/h_i)^D. The BVH is rebuilt each iteration. m_* is the discretisation's mass factor, as in Ω (§7.1): m_i for `number_density`, m_j for `mass` and `volume` (user, build ticket 17, 2026-12-26; as in the reference Fortran code). Before ticket 17 it was m_j for every discretisation.
2. The loop stops at the relative tolerance (default 1e-10) or after `max_iterations` (default 50). Not converging is a start-up error.
3. An optional Shepard filter follows: ρ_i ← ρ_i / Σ_j V_j W_ij, on by default.
- The sums run over **all** neighbours, whatever their Part, with the Simulation's kernel and the self term included.
- The initial pressure p = EOS(ρ⁰, u⁰) is kept: u is recomputed at the new ρ with `energyFromPressure`.

---

## 8. MPI, ghosts and boundaries

Sources: [14](issues/14-mpi-ownership-and-halo.md), [ADR 0009](../../docs/adr/0009-fixed-ownership-distributedtree-ghosts.md), [17](issues/17-input-file-schema.md).

### Ownership
- **Ownership is fixed, with no migration.** Particles stay on their rank for the whole run.
- The one-time partition sorts along a space-filling curve and splits into equal blocks. It runs at start-up and after a restart.

### Send-lists, built once per step and used at both halo points
1. Build an ArborX `DistributedTree` over Owned Particles, with leaves `Sphere{x_j, κh_j}`.
2. Query with `SymmetricSphere{x_i, κh_i}`.
3. Collect (owner rank, index) for each matching remote j, and remove duplicates.
4. Send the requests to their owners with `MPI_Alltoallv`.

Passes A and B stay local.

### Exchange
- Packing and unpacking happen on the device, into per-destination buffers.
- One `MPI_Alltoall` exchanges the counts, then `MPI_Isend`/`MPI_Irecv` run between the ranks involved.
- GPU-aware MPI is a build option; host staging is the default.

### Halo points
- **Point 1** rebuilds the ghosts from scratch.
- **Point 2** updates Ω (and ∇v) in place, over the same list and order.

### Mirror ghosts
- Built after the MPI halo, from Owned and MPI Ghost Particles within κh_max of each plane, including corners in 2D and 3D.
- No extra communication is needed: the MPI halo already holds every source.
- Each mirror ghost stores its source index.
- Plane type, set per plane:
  - `slip`: reflects the normal velocity;
  - `stick`: v_g = −v.

### As built (ticket 12, 2026-12-25)
- **Partition:** `partition` (driver/decomposition.hpp) orders rank 0's Particles along a Morton curve over their bounding box (63 bits shared by the axes, at most 52 per axis), ties by store order, and scatters equal blocks (the first N mod P ranks get one more), every allocated field with its Particle. Each rank then sorts its block by (Part, cell). Start-up steps that may fail on rank 0 alone (file read, Particle creation) are agreed over ranks before the partition's collectives.
- **Send-lists:** `remoteNeighbours` (neighbour_search/distributed_search.hpp) packs (owner rank, index) into one 64-bit value, the `DistributedTree` value; remote matches are kept by a scan, then sorted and deduplicated on the device.
- **Exchange:** `MPIHalo` (ghosts/mpi_halo.hpp): one row per requested Particle holding every halo field of the halo point (each field 8-byte aligned), so each destination is one contiguous segment and one message per neighbour rank and halo point; the buffers persist between steps. MPI ghosts land in (source rank, source index) order. Every rank must hold the same ParticleOptions. `SPHIROS_ENABLE_GPU_AWARE_MPI` hands device buffers to MPI. `MPI_COMM_SELF` (the default of `SpatialSolverConfig::comm`) makes no MPI call.
- **Parity:** examples/sod.yaml on 2 and 4 ranks, and its density summation, are bitwise identical to 1 rank (OpenMP and CUDA, host-staged and GPU-aware MPI): the pair sums happen to run in the same order. The tests allow 1e-10.
- **Failures:** from the density initialiser on, a failure on one rank aborts the job (MPI_Abort), since the other ranks may be inside the halo's collectives.

### Known cost
Rank regions drift and overlap more over a long run, until load balancing arrives. Each step builds two trees: the `DistributedTree` and the local BVH.

---

## 9. Dimension

Source: [09](issues/09-spatial-dimension.md), [ADR 0005](../../docs/adr/0005-compile-time-dimension.md).
- D is a template parameter of `Particles<D>`, the Spatial solver, `Leapfrog` and the ArborX geometries.
- {1, 2, 3} are all instantiated, and `SPHIROS_DIMENSIONS` trims the list.
- The input states `dimension`, and start-up checks it against the initial Particles. D is never inferred.
- 1D uses native `Point<1>`/`Sphere<1>`, verified on OpenMP and, with `tests/neighbour_search/`, on CUDA in a manual build (build ticket 06, 2026-12-24; ADR 0005). No padding; the GPU job repeats the check on the pinned toolchain.

---

## 10. Input

Sources: [17](issues/17-input-file-schema.md), [08](issues/08-from-input-to-types.md), [19](issues/19-interaction-across-parts.md).

**CLI** (CLI11): `sphiros <input.yaml> [--restart <checkpoint.vtkhdf>]`.

**YAML.** Parsing is strict: unknown keys, missing required parameters, unknown type names and dangling references are start-up errors. Each error names the file, the entry and the key. Users refer to EOS and material-model instances by name, and `input` maps names to internal (tag, slot) and Parts to a dense `part_id`.

```yaml
simulation:       {name: sod, dimension: 1, units: "SI"}     # dimension required; units = free-text label only
eos:              [ {name: gas, type: IdealGas, gamma: 1.4, pcutoff: 1.0e-6} ]
material_models:  [ {name: inviscid, type: Inviscid} ]
parts:            [ {name: left,  eos: gas, material_model: inviscid},
                    {name: right, eos: gas, material_model: inviscid} ]
particles:
  lattice:                                    # and/or file:
    - {part: left,  box: [[0.0], [0.5]], spacing: 0.00125, state: {rho: 1.0,   u: 2.5, v: [0.0]}}
    - {part: right, box: [[0.5], [1.0]], spacing: 0.01,    state: {rho: 0.125, u: 2.0, v: [0.0]}}
  # file: {path: core.vtkhdf, part_field: partId, part_map: {1: {part: core, mass: 1.0e-3}}}
solver:
  formulation:     compressible
  discretisation:  number_density             # number_density | mass | volume
  kernel:          {type: gaussian, eta: 1.2} # gaussian | cubic_spline
  dissipation:     {alpha_rho: 0.5, beta_rho: 1.0, alpha_v: 1.0, beta_v: 2.0,
                    alpha_u: 0.5, beta_u: 1.0, conductivity_across_parts: true}   # viscosity: radial | full
  initial_density: {method: none}             # summation: {shepard: true, tolerance: 1.0e-10, max_iterations: 50}
time_integration: {scheme: leapfrog, cfl: 0.3, end_time: 0.2}   # exactly one of dt | cfl; optional max_steps, dt_min (1e-30)
boundaries:
  mirror_planes:  [ {point: [0.0], normal: [-1.0], type: slip}, {point: [1.0], normal: [1.0], type: slip} ]
output:           {prefix: out/sod, every: {time: 0.01}, fields: [rho, p, u, v, h]}
checkpoint:       {prefix: chk/sod, every: {steps: 500}, keep: 2}
```

**Initial Particles:**
- **Lattice:** generated per region. Mass is ρ × spacing^D.
- **File** ([ADR 0010](../../docs/adr/0010-vtkhdf-for-input-output-and-checkpoints.md)): a VTKHDF UnstructuredGrid of vertex cells, read by `io` through HDF5 on rank 0, then distributed by the one-time partition. `file: {path, part_field, part_map: {<id>: {part, mass}}}`: the mass is constant per Part; `rho` and `u` are required point-data arrays, `v` is optional (zero if absent); pressure is not accepted in files.
- **Lattice state:** `state: {rho, u, v}`: density and specific internal energy, never pressure (the EOS computes p); v defaults to zero. Input velocities are honoured (fixes defect #7).

**Other rules:**
- Vectors are D-component and checked against `dimension`. Mirror-plane normals are normalised to unit length.
- **Units:** SPHIROS is unit-agnostic and does no conversion. `units` is a label copied into output metadata.
- **Dissipation key names:** `alpha_rho`, `beta_rho`, `alpha_v`, `beta_v`, `alpha_u`, `beta_u`, `conductivity_across_parts`. The user confirmed them on 2026-12-24; the defaults come from [10](issues/10-reference-parity-policy.md).
- `examples/sod.yaml` is rewritten to this schema. Today's parallel lists (`type: [..]`, `eos_id: [..]`) go away.

---

## 11. Output and restart

Sources: [05](issues/05-pdi-io.md), [12](issues/12-output-and-restart.md), [ADR 0007](../../docs/adr/0007-vtkhdf-output-via-pdi.md), [ADR 0010](../../docs/adr/0010-vtkhdf-for-input-output-and-checkpoints.md), amended by [ADR 0009](../../docs/adr/0009-fixed-ownership-distributedtree-ghosts.md) and [16](issues/16-rate-evaluation-interface.md).

### Output
- **Format.** VTKHDF UnstructuredGrid:
  - one `VTK_VERTEX` cell per Particle;
  - one piece per rank (empty pieces allowed);
  - one file per output step, `<prefix>_NNNNNN.vtkhdf`.
- **Content.** The selected fields, plus x, global id and `part_id`, which are always written. Output happens at the *observe* point, so every field is at tⁿ.
- **Writers:**
  1. Rank 0 creates the skeleton through the HDF5 C API: the `VTKHDF` group and its `Type`/`Version` string attributes. PDI 1.13 `decl_hdf5` cannot write string attributes.
  2. PDI `decl_hdf5` then writes the datasets in parallel into that file.
- **Offsets.** `io` computes piece sizes and offsets (`MPI_Exscan`, `MPI_Allreduce`) and passes them to PDI.
- **Layout** (build ticket 10): VTKHDF `Version` is the integer pair (2, 0), `Type` the string `UnstructuredGrid`. Rank 0's skeleton also holds the `Units` string attribute, the per-piece `NumberOfPoints`/`NumberOfCells`/`NumberOfConnectivityIds`, and `FieldData/TimeValue` and `FieldData/Step`. PDI writes `Points`, `Connectivity`, `Offsets`, `Types` and the point data. Connectivity and Offsets are local to each piece.
- **Empty pieces.** decl_hdf5 1.13 cannot select an empty hyperslab, so only the ranks with Particles write through PDI, on a communicator split from the others. An empty piece's single `Offsets` entry is 0, the HDF5 fill value.
- **Output times** (user, 2026-12-24): `every: {steps: n}` writes when step % n = 0. `every: {time: τ}` writes at t = kτ, and the time loop shortens dt to land on each of those times exactly, as it does for end_time.
- **Time series** (user, 2026-12-24): files are numbered by output, `<prefix>_NNNNNN.vtkhdf`. Rank 0 rewrites `<prefix>.vtkhdf.series`, ParaView's JSON file-series index (name and time per file), after each output.
- **Staging**, temporary until PDI supports Kokkos (PDI PR #1022 is still open). It is private to `io`:
  - persistent host mirrors, one per field, regrown with capacity;
  - a synchronous `deep_copy`;
  - a host reorder from LayoutLeft to LayoutRight;
  - vectors padded to 3 components and symmetric tensors to 6.

### Checkpoint
- A VTKHDF file in the output layout (ADR 0010), written through PDI, holding as float64 point data:
  - every constant and evolved field;
  - the half-step values and the previous rates;
  - and time, step and dt_{n−1} as field data.
- Reading is in two phases: the count first, then the data. Pieces are concatenated in each dataset, so the reader ignores piece boundaries.
- Any rank count reads a contiguous block, then the one-time partition redistributes it.
- Restart is exact.
- **As built** (build ticket 13, 2026-12-25):
  - `CheckpointWriter` (`driver/checkpoint.hpp`) writes `<prefix>_SSSSSSSS.vtkhdf`, with SSSSSSSS the step.
    - The point data is every allocated `inCheckpoint` field: mass, v, ρ, u, the half steps and the rates; x, global id and part_id are written as in output. The FieldData holds `TimeValue`, `Step`, `DtPrevious`, `MinHOverVsig`, `Dimension` and the marker `SPHirosCheckpoint` = 1.
    - It writes at the observe point, after the output. `every: {steps: n}` writes at n, 2n, …; `every: {time: τ}` writes at the first observation at or after each kτ, k ≥ 1. Neither writes at t⁰. Checkpoints never shorten dt (user, 2026-12-25).
    - It keeps the `keep` latest; after a restart the prefix's earlier checkpoints up to the restart step count towards `keep`.
  - `readCheckpoint` reads in two phases (`countVTKHDFPoints`, then `readVTKHDF` with a row range). It refuses an output file, another dimension or a missing field; `sphiros` also refuses a part_id outside the input's Parts. Derived fields are not restored, since the first update reads none of them. Evolved stress (history) is not checkpointed yet.
  - The partition after a restart is distributed in its data (each rank reads and sends its own rows), not in its sort: rank 0 gathers and sorts the N Morton keys (8 bytes each), as the cold start's rank 0 holds all N Particles.
  - Without a `checkpoint` section only the dt_min stop writes a checkpoint, under `<simulation.name>_checkpoint`; it adopts and prunes no earlier file.
  - After a restart, output numbering goes on, and the `.series` index keeps the entries up to the checkpoint's time, dropping those of an abandoned later run.
  - Reproducibility: in 1D a restart is bit for bit the uninterrupted run on the same rank count and on another one (1→1, 2→2, 2→1, 2→4, `restart_end_to_end_{1_to_1,2_to_2,2_to_1,2_to_4}_ranks`). The re-sort does not reorder the 1D neighbour sums, as with ticket 12's rank-count independence. In 2D and 3D (build ticket 15, `restart_end_to_end_{2d,3d}_*`, planar Sod in a strip and a box with mirror planes on every side) a restart is bit for bit on the same rank count; on another, the re-partition reorders the pair sums, and every output array agrees within a relative 1e-12 of its largest magnitude (measured: 6e-16 in 2D, 4e-15 in 3D, as much as an uninterrupted run on another rank count). OpenMP and CUDA.

### Dependencies
- PDI is required, with `decl_hdf5` and `mpi` plugins, no `pycall` and `~python`.
- `mock_pdi` is used only in unit-test builds. It is deferred until a PDI-less build is needed: the unit tests write through the real PDI and read the files back (user, 2026-12-24).
- Reading the output needs a ParaView that knows `.vtkhdf` and the `.series` index: 6.1.1 opens the Sod series as 21 time steps; 5.11 has no reader for `.vtkhdf`.

---

## 12. Validation and tests

Sources: [10](issues/10-reference-parity-policy.md), [ADR 0006](../../docs/adr/0006-validate-against-exact-solutions.md), [13](issues/13-neighbour-search-interface.md), [15](issues/15-crtp-coding-rules.md).

### Acceptance against exact solutions
The reference Fortran code's archived profiles were only a secondary "no worse than" check, dropped on 2026-12-26.

- **First suite:**
  - 1D: the reference Fortran code's cases 01 (air–air, γ = 5/3, dt = 1e-4, t_end = 0.2), 02 and 03 (stiffened gas, water–air), plus `examples/sod.yaml` (γ = 1.4);
  - 2D: planar Sod on a 2D lattice, and Sedov–Taylor in 2D.
- **Added by build 18:** 1D cases 04–06 (explosive against air, Tait water and Grüneisen water), with an exact Riemann solver for general EOS (Hugoniot by root-finding, rarefactions by integrating the isentrope), gated like 01–03.
- **Later:** the reference Fortran code's 2D cases.
- **Gates** (all tolerances live in the tooling):
  - L1 error of ρ, v, p and u at t_end over a resolution ladder (400/800/1600/3200 in 1D, an equivalent ladder in 2D);
  - observed convergence order ≥ 0.5 for ρ and p;
  - pressure L1 ≤ the reference Fortran code's + 10% on cases 01–03 (dropped 2026-12-26);
  - CI fails on an L1 regression of more than 5% against stored SPHIROS values.
- **Tooling:** `tests/validation/` in Python (numpy, h5py, pytest), with exact Riemann solvers for ideal and stiffened gas and an exact Sedov solution.
- **Water–air cases 02–03** decide the recommended setting for `conductivity_across_parts`.
- **1D results** (build ticket 11, 2026-12-24; `tests/validation/`, `ctest -L validation`):
  - Ladders: the reference cases 01–03 at 400/800/1600/3200; examples/sod.yaml itself (spacings divided per rung) at 450/900/1800/3600. Case 01 runs at the reference Fortran code's dt = 1e-4 on the 400 rung, halved with each refinement (a fixed 1e-4 breaks the CFL limit at 3200, see below); the others at cfl 0.3 (user). End times are those of the reference Fortran code's archived results: 0.2, 0.01, 2.29e-4 (case 03's archived parameters hold another duration).
  - L1 is cell-width weighted, Σ w_i |f_i − f_exact(x_i)| / (b − a), applied alike to the reference Fortran code's archived profiles.
  - Every gate passes. Observed orders (ρ, p): 01 0.51, 0.98; 02 0.58, 0.69; 03 0.51, 0.85; sod 0.74, 1.02. Pressure L1 is within the reference Fortran code's + 10% at every rung, and below it everywhere but case 02 at 3200 (4.26 against 4.22); case 03 at 3200 is 8.9e5 against 2.1e6.
  - The order gate is close on ρ for 01 and 03 (0.51): ρ converges slowly at the contact, and case 01's rung-to-rung ρ orders fall (0.86, 0.42, 0.29). A fixed dt = 1e-4 at 3200 Particles is a CFL violation, not a SPHIROS defect: dt·v_sig/h ≈ 0.7 at the contact (0.08 on the 400 rung). The start-up pressure jump gives the contact Particles a ≈ 9.5e3, so v ≈ 0.95 after one step; the oscillation grows from step 9 and h collapses at step 13. The archive does not show the reference Fortran code's 3200 run at 1e-4: its parameters allow 1500 Particles at most, so the 3200 run used other parameters with an unrecorded dt. A rerun of the reference Fortran code at 3200 is not practical here (20 steps did not finish in 25 min at 12 GB). Halving dt per rung keeps dt·v_sig/h at the 400 rung's value (0.08), the reference Fortran code's own setting, so it stays. (Investigated 2026-12-25.)
  - **`conductivity_across_parts: false` is recommended** for multi-Part runs: on 02 and 03 every L1 is lower at every rung (03 at 3200: ρ 5.3e-1 vs 3.1, u 2.7e2 vs 3.4e3, p 6.3e5 vs 8.9e5), and case 03's orders rise to about 1. The default stays `true`, the reference Fortran code's behaviour, until the user decides.
  - The density initialiser (`initial_density: summation`) did not help these cases: worse on 01 and 03 (it smeared the contact's mass jump), neutral on 02 and sod. The reference Fortran code's cases do not use it either. Since build ticket 17 its sum for `number_density` is weighted by m_i (§7.5); it is now neutral on 01–03 (every L1 within 1% at 3200) and slightly better on sod (v 2.3e-3 against 2.8e-3 at 3600).
- **Discretisations** (build ticket 17, 2026-12-26; `ctest -L validation`, about 23 min on 16 OpenMP threads): every 1D case and 2D planar Sod also run with `mass` and `volume`, gated alike, baselines under "<case> mass" and "<case> volume".
  - Equal masses (sod, case 02): `mass` gives exactly the `number_density` errors; `volume` differs slightly.
  - Mass jumps: `number_density` is the most accurate on case 01 (ρ L1 at 3200: 1.17e-3, `mass` 1.56e-3, `volume` 1.67e-3) and comparable on 03; orders (ρ, p) on 01: 0.51, 0.98 / 0.66, 0.98 / 0.65, 0.94.
  - Case 03 with `volume` converges in ρ at 0.40 only (its contact error stalls at 3200); with the density summation at 0.60, so its gated run uses the summation (user, 2026-12-26). The run without is reported.
  - 2D planar Sod: the L1 converge (ρ, v, p, u orders: `mass` 0.65, 0.56, 0.73, 0.52; `volume` 0.53, 0.57, 0.66, 0.53), but with both a transverse instability grows from round-off at the contact (masses 8:1) to 15–24% of max |v_x| from n = 200 on, against 1e-13 for `number_density`. A property of those forms at a mass jump (user, 2026-12-26), and the reason `number_density` stays the default: the planarity gate holds for `number_density` only.
  - The ticket's code gives `number_density` outputs bit for bit identical to the code before it (checked on sod, 01 and 03), and its baselines are untouched. The 1D ones date from ticket 11, before ticket 14's radial viscosity, which equals the full form in 1D only to round-off: today's runs differ from them by ≤ 1e-11 relative (8e-4 at case 03's 3200 rung, where round-off is amplified), well inside the 5% margin.
- **Initial density smoothing in the validation** (user, 2026-12-27): every gated 1D and 2D run, with each discretisation, starts with `initial_density: {method: summation, shepard: true}`; baselines and figures were regenerated with it. The 1D runs without it are reported. Effects: `number_density` neutral on 01–06 (L1 within 3% at 3200) and better on sod (v −20% at 3600); `mass` and `volume` worse at mass jumps (01: v +55%/+42%; 04 `mass`: v ×5, v order 0.11), but case 03 `volume` ρ order 0.60 (0.40 without), so its special case is gone. 2D: planar Sod `number_density` unchanged but its round-off growth at n = 800 reaches 4e-2 max |v_x| (6e-3 without); `mass`/`volume` 20–50% worse, orders 0.42 (p, mass) and 0.49 (ρ, volume). So in 2D the order and planarity gates apply to `number_density` only, planarity at round-off up to n = 400; n = 800 and the `mass`/`volume` orders are reported. The examples keep `initial_density: none`, the input default. The `Discretisation` enum is ordered number_density, mass, volume (values 0, 1, 2).
- **2D results** (build ticket 14, 2026-12-25; `cases_2d.py`, `test_gates_2d.py`, `baseline_2d.json`; about four minutes on 16 OpenMP threads):
  - Ladders are linear resolutions n (Particles per unit length), so orders compare with 1D's. **Planar Sod**: γ = 1.4, sod.yaml's states, both sides at spacing 1/n on the strip [0, 1] × [0, 0.05], slip mirror planes on all four sides (the corner ghosts are exercised), n = 100/200/400/800 (500 to 32 000 Particles), cfl 0.3, t_end 0.2; exact: the 1D Riemann solution in x. **Sedov–Taylor**: the quarter [0, 1]², symmetry planes at x = 0 and y = 0, walls at 1, ρ₀ = 1, p₀ = 1e-5, γ = 1.4, E = 1 for the plane, E/4 in the 2 × 2 corner Particles, n = 25/50/100/200 (625 to 40 000), cfl 0.3, t_end 0.25 (r_s = 0.50); exact: `sedov.py`, the self-similar ODEs integrated inward from the strong shock (α = 0.9841 cylindrical, 0.8511 spherical: Kamm & Timmes 2007; the planar ν = 1 is checked by its swept mass only), radial velocity. Sedov's u is not gated: the exact u is +∞ at the centre.
  - L1 is weighted by the SPH volume m/ρ, Σ V_i |f_i − f_exact| / Σ V_i.
  - Every gate passes. Orders (ρ, v, p, u): planar Sod 0.56, 0.60, 0.60, 0.57; Sedov 0.54, 0.47, 0.87 (u diverges, as expected).
  - **Found on the way** (user decisions 2026-12-25): (1) the reference Fortran code's full-v_ij viscosity lost 16–24% of Sedov's energy by t_end, growing with n and independent of dt, so the shock lagged; the default is now the radial form, which conserves energy (§7.4). (2) Density diffusion at α_ρ = 0.5 drained the interior pressure (0.04 against the exact plateau 0.313 at n = 100) and made the pressure L1 grow with n; the Sedov case runs at `alpha_rho: 0` (default kept). With both, Sedov's p L1 at n = 200 falls from 1.3e-1 to 7.5e-3. Planar Sod is unaffected by either (orders 0.62 with the full form).
  - Planar Sod stays planar to round-off (≤ 1e-8 max |v_x|) up to n = 400. With the radial viscosity, which does not damp shear, round-off grows at the contact with n: max |v_y| / max |v_x| = 1e-13, 9e-11, 6e-3 at n = 200, 400, 800 (mid-strip, not at the corners; the full form kept it at round-off). The gate bounds it at 1e-2 for every rung, a margin of only 1.7 at n = 800, which another compiler or thread count may not keep; L1 is unaffected (ρ 3.54e-3 against 3.50e-3).
  - Runs repeat bitwise on one build and thread count, but at n = 800 the amplified round-off makes L1 sensitive to the arithmetic order: a reordered build of the same formula moved planar Sod's ρ L1 by 1%, inside the 5% regression margin.

### Unit and integration tests (C++)
- EOS round-trips, including `energyFromPressure` ∘ `eval`.
- A kernel test templated over the kernel type list for D = 1, 2, 3:
  - W, ∇W and ∂W/∂h are 0 at and beyond κh;
  - ∫W = 1;
  - `dWdh` matches a finite difference.
- The neighbour-search suite (§5).
- Dispatch with mixed per-Particle EOS types against a host reference.
- The exact Sedov solution (build ticket 14, `test_sedov.py`): α against Kamm & Timmes for ν = 2, 3; the swept mass; the strong-shock jump; ambient gas ahead.
- Exact checkpoint–restart (build tickets 13 and 15): the checkpoint round trip for D = 1, 2, 3 on 1 and 2 ranks, the resumed time loop, the observer, and the binary stopped (max_steps, dt_min) and restarted against an uninterrupted run, in 1D, 2D and 3D.
- The multi-rank ghost test.

### Defects in the reference Fortran code
All 12 are fixed and none is reproduced (see [10](issues/10-reference-parity-policy.md)). The only fix that changes Sod results is #4, the Gaussian renormalisation.

---

## 13. Build, toolchain and CI

Sources: [15](issues/15-crtp-coding-rules.md), [20](issues/20-sycl-commitment.md), [21](issues/21-toolchain-pins-research.md), [22](issues/22-toolchain-pins.md).

### Versions
- **CMake minimums:**
  - Kokkos 5.2 (C++20) and ArborX 2.1;
  - PDI 1.13 and HDF5 1.10.7 (parallel build);
  - yaml-cpp 0.8 and CLI11 2.7;
  - CMake 3.25.2.
- **The CI pinned set**, the latest releases (2026-12-27), in the Spack environment `config/spack-ghci.yaml`
  (and `config/spack-ci-cuda.yaml`, `config/spack-ci-hip.yaml` for the compile-only jobs), built with
  Spack 1.2.3 and GCC 13:
  - Kokkos 5.3.1 `cxxstd=20` and ArborX 2.1;
  - PDI 1.13.0 `~python`, with `pdiplugin-decl-hdf5 +mpi` and `pdiplugin-mpi`;
  - HDF5 1.14.6 `+mpi +shared` (the last 1.x: PDI's HDF5 plugin and h5py exclude HDF5 2) and OpenMPI 5.0.10;
  - yaml-cpp 0.8.0 (0.9.0 clashes with a patch of Spack 1.2.3's recipe) and CLI11 2.7.2. No pybind11 or meshio (ADR 0010);
  - CUDA 13.3.0 and ROCm 7.2.3 for the compile-only jobs.

  Spack 1.2.3's default recipes stop short of Kokkos 5.3.1, CLI11 2.7.2 and GoogleTest 1.18.0:
  those are git versions (`name@git.<tag>=<version>`). PDI 1.13.0 and its two plugins come from the
  overlay `config/spack-repo` (their recipes from spack-packages develop): the release recipes' plugins
  depend on PDI only for the versions they list, so a git version of PDI cannot work. The overlay goes
  once a Spack release ships PDI 1.13. The
  repository messahelramzi/sphiros-ci-buildcache builds each environment into an OCI buildcache as
  the first job of every CI run.
- **Compiler floors**, documented and not tested: GCC 11.1, Clang 15, NVCC 12.2, ROCm 6.2, oneAPI 2024.2.1. CI tests current compilers: GCC 13, CUDA 13.3 and ROCm 7.2.
- **Relaxed constexpr.** Configure fails with `FATAL_ERROR` if `kokkos_check(OPTIONS CUDA_CONSTEXPR)` finds it ON. An `#ifdef KOKKOS_ENABLE_CUDA_CONSTEXPR` + `#error` is the backstop.
- **Upgrades.** A new release is adopted once it passes the full suite locally and in CI; when Spack's default recipes lack it, it comes in as a git version.

### CI

| when | job |
|---|---|
| every PR, hosted `ubuntu-24.04` | OpenMP build and all tests, CUDA compile-only, HIP compile-only (`rocm/dev-ubuntu-24.04` container) |
| nightly, non-blocking | SYCL compile-only (oneAPI `icpx`, `spir64`) |
| self-hosted GPU runner | GPU tests (neighbour search, 1D on CUDA, validation on GPU). Triggered only by push to `main`, manual dispatch, or a PR labelled `run-gpu`; ephemeral; no secrets. A documented script runs them by hand until the runner exists. |

### Documentation
`docs/` (build ticket 16): Sphinx with the Read the Docs theme, Breathe over Doxygen XML, MyST; targets `doc` (HTML, warnings as errors) and `doc_pdf` (XeLaTeX). The user guide, theory manual, validation chapter (tables and plots generated from the baselines, profile figures from `docs/validation/make_figures.py`), developer guide and per-module API reference. `ctest -R docs_input_reference` holds the input reference to the parser. CI builds both and deploys the HTML and PDF to GitHub Pages.

### Coding standards
`docs/standards/device-code.md` is linked from `CONTRIBUTING.md`, and `/code-review` checks against it. Its content is in [15](issues/15-crtp-coding-rules.md):
- DEV-01 … DEV-08;
- guidance G-01: use `create_mirror`, not `create_mirror_view`, when the mirror is written while its source is in use.

---

## 14. Known issues in the current code (fix during the build)

- `src/eos/eos_stiffened_gas.hpp` stores γ(p+p∞)/ρ as `sos`; that's c², not c (a `sqrt` is missing).
- `EOSCRTP::PressureSoS()` passes empty Views. The whole `PressureSoSImpl` kernel-launch pattern goes away (ADR 0002).
- `src/sphiros.cpp` builds `host_sos` as a mirror of `p`.
- `EOSLinearGas` is renamed `IdealGas`, in `src/eos/eos_linear_gas.hpp`, `tests/eos/eos_linear_gas.cpp` and `src/sphiros.cpp`.
- `src/io/pymeshio_wrapper.hpp` is removed with meshio (ADR 0010).

---

## 15. First target: Sod shock tube

The smallest build that runs the rewritten `examples/sod.yaml` and passes its validation gates. A suggested slicing order for `/to-tickets` follows; each milestone is testable.

1. **Skeleton.** CMake targets per module (§2) with the dependency rules, the toolchain checks, and CI (OpenMP tests, CUDA and HIP compile-only).
2. **`particles`.** `Particles<D>`, the field descriptors, `ensureCapacity` and global ids.
3. **`eos`.** The CRTP base, the `EOSType` concept, `IdealGas` and `StiffenedGas` (with the c fix), `energyFromPressure`, the type list, and tag + `switch` dispatch. Tests.
4. **`kernels`.** The renormalised Gaussian and the cubic spline, with the templated kernel test.
5. **`input`.** The strict YAML schema (§10), the lattice generator, name resolution, and the start-up `switch` over D and the one-per-Simulation types.
6. **`neighbour_search`.** BVH + `SymmetricSphere` + pure callbacks, a brute-force backend, and the test suite. This promotes the prototype from `prototype/symmetric-neighbour-search`.
7. **`ghosts`.** Slip and stick mirror planes, with the source index, on a single rank.
8. **`spatial_solvers`.** The stages in §6.3 for Inviscid and `number_density` (Ω, continuity, momentum, energy, Price/Zisis), `RateStats`, and the trivial `project`.
9. **`time_integrators`.** Liu's `Leapfrog` with a variable dt, plus cold start; the Driver with fixed dt and CFL.
10. **`io`.** The VTKHDF skeleton + PDI `decl_hdf5`, host staging and observers. **This runs 1D Sod end to end on one rank.**
11. **Validation.** `tests/validation/` with the exact Riemann solver, the ladder and the gates for `sod.yaml` and cases 01–03.
12. **MPI.** The one-time partition, `DistributedTree` send-lists, both halo points and the multi-rank ghost test. **The acceptance check is that `DistributedTree` compiles and runs with the custom `SymmetricSphere` predicate against the pinned Kokkos**, which has never been compiled.
13. **Checkpoint and restart.** The HDF5 checkpoint and an exact-restart test.
14. **2D.** Planar Sod and Sedov in 2D, with mirror corners.

After the Sod target: the density initialiser (optional for Sod; built with ticket 11), the `mass` and `volume` discretisations (ticket 17), then material models beyond Inviscid.

---

## 16. Open risks and acceptance checks

- **`DistributedTree` with the custom predicate** is not yet compiled against Kokkos 5. It is the acceptance check for milestone 12 ([22](issues/22-toolchain-pins.md)).
- **HIP and SYCL builds** haven't been verified locally (no ROCm or oneAPI). The first CI run checks them.
- **CUDA with `Point<1>`**: passed the neighbour-search suite in a manual CUDA build (build ticket 06, 2026-12-24); the GPU job repeats it on the pinned toolchain ([09](issues/09-spatial-dimension.md)).
- **The one-callback-per-match guarantee** is not documented by ArborX. The guard is a counting test, with a CRS list as the fallback ([ADR 0001](../../docs/adr/0001-two-pass-callback-pipeline.md)).
- **Halo growth without load balancing** on long runs ([ADR 0009](../../docs/adr/0009-fixed-ownership-distributedtree-ghosts.md)).
- **The repository's visibility** isn't known. The GPU-runner trigger rules are safe either way.

---

## 17. Decision index

| area | ticket | ADR |
|---|---|---|
| time-step pipeline, modules | [01](issues/01-time-step-pipeline.md) | [0001](../../docs/adr/0001-two-pass-callback-pipeline.md) |
| reference Fortran code inventory | [02](issues/02-fortran-algorithm-inventory.md) | n/a |
| polymorphism on device | [03](issues/03-polymorphism-on-device.md) | n/a |
| ArborX research | [04](issues/04-arborx-neighbour-search.md) | n/a |
| PDI research | [05](issues/05-pdi-io.md) | n/a |
| CRTP dispatch granularity | [06](issues/06-crtp-dispatch-granularity.md) | [0002](../../docs/adr/0002-per-point-extension-points-single-kernel.md) |
| Particle data model | [07](issues/07-particle-data-model.md) | [0003](../../docs/adr/0003-single-particle-store.md) |
| from input to types | [08](issues/08-from-input-to-types.md) | [0004](../../docs/adr/0004-closed-type-lists-from-input.md) |
| spatial dimension | [09](issues/09-spatial-dimension.md) | [0005](../../docs/adr/0005-compile-time-dimension.md) |
| reference parity, validation | [10](issues/10-reference-parity-policy.md) | [0006](../../docs/adr/0006-validate-against-exact-solutions.md) |
| kernel and smoothing length | [11](issues/11-kernel-and-smoothing-length.md) | n/a |
| output and restart | [12](issues/12-output-and-restart.md) | [0007](../../docs/adr/0007-vtkhdf-output-via-pdi.md), [0010](../../docs/adr/0010-vtkhdf-for-input-output-and-checkpoints.md) |
| neighbour search interface | [13](issues/13-neighbour-search-interface.md) | [0008](../../docs/adr/0008-exact-symmetric-neighbours-via-custom-arborx-predicate.md) |
| MPI ownership and halo | [14](issues/14-mpi-ownership-and-halo.md) | [0009](../../docs/adr/0009-fixed-ownership-distributedtree-ghosts.md) |
| CRTP coding rules, CI | [15](issues/15-crtp-coding-rules.md) | n/a |
| rate evaluation, leapfrog | [16](issues/16-rate-evaluation-interface.md) | n/a |
| input file schema | [17](issues/17-input-file-schema.md) | n/a |
| material-model interface | [18](issues/18-material-model-interface.md) | n/a |
| interaction across Parts | [19](issues/19-interaction-across-parts.md) | n/a |
| SYCL commitment | [20](issues/20-sycl-commitment.md) | n/a |
| toolchain compatibility | [21](issues/21-toolchain-pins-research.md) | n/a |
| toolchain pins | [22](issues/22-toolchain-pins.md) | n/a |

**Throwaway branches** (never merged):
- `prototype/crtp-dispatch-granularity`
- `prototype/symmetric-neighbour-search`
- `research/polymorphism-on-device`
- `research/arborx-neighbour-search`
- `research/pdi-io`
- `research/toolchain-compatibility`
