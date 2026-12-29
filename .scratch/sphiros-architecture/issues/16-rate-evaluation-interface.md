# Rate-evaluation interface

Type: grilling
Status: resolved
Blocked by: 09
Assignee: Ramzi MESSAHEL

## Question

What is the signature of the seam between `Leapfrog` and the Spatial solver? From *Time-step pipeline and module boundaries* and *Particle data model*: evolved state and derived fields live in `Particles`, the rates (dv/dt, dρ/dt, du/dt) are owned-only fields, and the half-step values are integrator-owned evolved state. Decide:
- whether the Spatial solver takes `Particles&` and writes rate fields in place, or takes explicit state and rate bundles;
- how it returns the CFL estimate (the global minimum of h/v_sig);
- what `Leapfrog` passes in at each sub-stage: which positions and velocities (full-step or half-step) the rate evaluation sees;
- how observers get the synchronised state.

*Spatial dimension* (ADR 0005) is resolved: D is a template parameter of `Particles<D>`, the Spatial solver and `Leapfrog`, so it appears in this signature as a template parameter.

## Answer

Resolved by grilling on 2026-12-24. No new ADR was written: keeping Liu's scheme is easy to revisit behind the `TimeIntegrator` seam. ADR 0003 and ADR 0007 were amended.

- **Integrator.** Liu's leapfrog as in the reference Fortran code (its half-step start and leapfrog update), generalised to a variable dt. Here dt_{n−1} is the previous step's dt, dt_n this step's, and f is ρ, u, v:
  1. predict fⁿ = f^{n−½} + (dt_{n−1}/2)·f'^{n−1};
  2. evaluate the rates at (xⁿ, fⁿ), giving f'ⁿ;
  3. observe (see below);
  4. update f^{n+½} = f^{n−½} + ((dt_{n−1} + dt_n)/2)·f'ⁿ and drift x^{n+1} = xⁿ + dt_n·v^{n+½}.

  The first step is f^{½} = f⁰ + (dt₀/2)·f'⁰ and x¹ = x⁰ + dt₀·v^{½}. At fixed dt the scheme is identical to the reference Fortran code's.
- **Seam.** `RateStats SpatialSolver<D>::computeRates(Particles<D>&)`, working in place.
  - It reads the state fields, into which `Leapfrog` has put the predicted fⁿ.
  - It writes the derived fields (h, p, c, Ω) and the rate fields (dv/dt, dρ/dt, du/dt).
  - `RateStats` carries the **local** minimum of h/v_sig from pass B.
  - The Driver does the `MPI_Allreduce`, applies `cfl` × estimate or the fixed dt, and passes dt_n to `Leapfrog`.
  - The solver knows nothing about the integration scheme.
- **Observers** run after the rate evaluation and before the update (predict → evaluate → observe → update). At that point x = xⁿ, ρ, u and v are the predicted fⁿ, and h, p and c were just computed from them, so output is consistent at tⁿ. This fixes the reference Fortran code, which writes after the leapfrog update, with x already at n+1.
- **Cross-step state**, all in `Particles` and permuted when Particles are reordered: xⁿ, the half-step ρ, u and v, **the previous rates** f'^{n−1}, and dt_{n−1}.
  - Checkpoints store them, along with the constant fields, time and step count.
  - **Restart** restores them and continues exactly, with no extra rate evaluation.
  - **Cold start** runs one rate evaluation at t⁰ (after the optional density initialiser) for f'⁰ and the first CFL estimate.
- **XSPH** velocity averaging (off in every reference example, defect #6) is out of scope.

## Addendum (from *Material-model interface for solids*)

The seam gains one SPH-agnostic hook, `project(Particles<D>&, mode)`. `Leapfrog` calls it after the predictor (`mode = predict`) and after the update (`mode = update`). The Spatial solver forwards it to each Part's material model, for example a J2 radial return. History variables change only in `mode = update`. The integrator still knows nothing about the physics.
