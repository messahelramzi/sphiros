# Time-step pipeline and module boundaries

Type: grilling
Status: resolved
Blocked by: 
Assignee: Ramzi MESSAHEL

## Question

What are SPHiros's modules and extension points, and what is the call sequence of one time step (neighbour search → density → EOS → forces/material model → integration → output)? Who owns the loop and which way do dependencies point? Use the Fortran call graph (`comp_sph_fortran/source/sph_solver.f90` etc.) as reference only.

## Answer

Resolved by grilling on 2026-12-23. The ADR is `docs/adr/0001-two-pass-callback-pipeline.md`. The glossary gained three terms: Ghost Particle, Pair interaction and Time step.

**Modules.** `particles`, `eos`, `material_models`, `kernels`, `neighbour_search`, `ghosts`, `spatial_solvers`, `time_integrators`, `io`, `input`, `driver`.
- Dependencies point inward. `driver` depends on everything, and `eos` and `kernels` depend only on Kokkos.
- `time_integrators` sees only the rate-evaluation interface and `particles`.
- `spatial_solvers` uses `eos`, `material_models`, `kernels`, `neighbour_search` and `ghosts`.
- No device-side module includes `io` or `input`.

**Loop ownership.**
- The **Driver** owns the time loop: time, termination, choosing dt, and observers.
- The **Time integrator** advances one Time step, including its own start-up half-step. There is one implementation, `Leapfrog`, behind a `TimeIntegrator` extension point. It depends only on the Spatial solver's *rate evaluation*.
- Multi-stage integrators (RK, predictor–corrector) are out of scope.

**One rate evaluation, owned by the Spatial solver:**
1. h update (per Particle; the policy belongs to *Kernel and smoothing-length interface*)
2. EOS on owned Particles (per Particle, per Part). Ghost Particles never evaluate an EOS.
3. ghost refresh, a single seam with two providers (mirror boundary, MPI halo). Ghosts carry ρ, u, h, p and c.
4. build the BVH over owned and ghost Particles, once per step
5. **Pass A**, an ArborX pure callback: accumulate Ω_i and dρ_i/dt (and later ∇v_i for solids). Two passes are needed because Ω_j is read in pass B (`int_force.f90:89`).
6. finish Ω (per Particle), then a second ghost refresh carrying Ω (and later ∇v)
7. Material model, per Particle: stress. For Euler, σ = −pI with no deviatoric part. The EOS and the material model are distinct, ordered stages.
8. **Pass B**, an ArborX pure callback: momentum, energy, Price/Zisis dissipation, and the minimum of h_i / v_sig,i for the CFL estimate
9. external forces, then rate assembly (per Particle)

These are logical stages. How they map onto kernels is decided by *CRTP dispatch granularity*.

**Pair seam.**
- A pair interaction is a functor called for (i, j) that writes only to i (gather, no atomics).
- **No neighbour list is stored**, to save time and memory. Passes A and B each query the same BVH directly with a pure callback.
- In ArborX v2.1 the spatial BVH traversal calls the callback exactly once per match. The docs do not promise this. The guards are: no `early_exit`, a pinned ArborX version, and a test that counts invocations. The fallback is a CRS list feeding the same functors. See the ADR.

**Time-step control.** The input chooses either a fixed `dt` or `cfl`.
- In CFL mode, pass B's local minimum goes through `MPI_Allreduce` (min), and the Driver applies CFL × the estimate to the **next** step.
- The first step uses the fixed dt, or an estimate from pass B run at start-up.

**Output.** Driver-owned observers run after each completed Time step. They read a synchronised state that `Leapfrog` exposes, because v lives at half steps.

## Addendum (from *Rate-evaluation interface*)

Observers run **inside** the `Leapfrog` step, after the rate evaluation and before the update (predict → evaluate → observe → update). That is the only point where x, ρ, u, v, h, p and c are all at tⁿ. The "synchronised state" `Leapfrog` exposes is that point.
