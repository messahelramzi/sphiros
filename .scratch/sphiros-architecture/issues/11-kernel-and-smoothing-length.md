# Kernel and smoothing-length interface

Type: grilling
Status: resolved
Blocked by: 06
Assignee: Ramzi MESSAHEL

## Question

What does the kernel extension point require from every kernel: W and ∇W only, or also ∂W/∂h for the grad-h Ω term? How is the smoothing length updated: algebraically from the evolved ρ (as in the reference Fortran code), iterated with ρ to consistency, or as a pluggable policy? Is the density scheme (continuity vs. summation) a separate extension point or part of the spatial solver?

Input from *CRTP dispatch granularity* (ADR 0002): kernels are per-pair `KOKKOS_FUNCTION` methods (W, ∇W, and possibly ∂W/∂h) called inside the pass A and pass B callbacks. They never launch kernels.

Input from *Spatial dimension* (ADR 0005): D is a compile-time parameter. Kernel normalisation σ_D and the exponent in h ∝ (m/ρ)^{1/D} can be `constexpr` per D.

Input from *Reference parity and validation policy* (ADR 0006):
- the kernels in scope are the Gaussian and the cubic spline;
- the truncated Gaussian is **renormalised** over its 3h support (defect #4);
- defect #3 is this ticket's: ∂W/∂h must exist for every kernel, whereas the reference Fortran code has it for the Gaussian only.

## Answer

Resolved by grilling on 2026-12-24. No ADR was written, because these choices are easy to revisit. The glossary gained **Kernel** and **Smoothing length**.

- **Kernel interface.** Through the CRTP base, every kernel provides three mandatory `KOKKOS_FUNCTION`s:
  - `W(r, h)`;
  - `gradWFactor(r, h)`, a scalar F with ∇W = F · r_ij;
  - `dWdh(r, h)`.

  It also has a `constexpr` support factor κ and a normalisation σ_D per D. The kernels in scope are the Gaussian (κ = 3, σ_D renormalised over the 3h support, defect #4) and the cubic spline (κ = 2). Defect #3 (∂W/∂h for the Gaussian only) is fixed by construction.
- **Smoothing length.** h = η(m/ρ)^{1/D}, computed algebraically from the continuity-evolved ρ, is a derived per-step field computed in stage 1. η is an input parameter defaulting to 1.2. There is no h–ρ iteration and no pluggable h policy. Ghost Particles receive h in the first halo.
- **Discretisation option** (one per Simulation, on the compressible formulation): `mass`, `volume` or `number_density` (the default). It selects the matched density equation, momentum equation and Ω mass factor (m_i for `number_density`, m_j otherwise, as in the reference Fortran code). Density and momentum variants are never chosen independently.
- **Grad-h Ω** is always computed (no `kd_coupling` switch), with ∂h/∂ρ = −h/(Dρ).
- **Density scheme.** Continuity only, part of the formulation. There is no density extension point.
- **Density initialiser.** A start-up option for stability, default `none`.
  - It is a Spatial solver stage that the Driver calls once before the time loop.
  - Per Particle, it solves η^D m_i/h^D = Σ_j m_j W(r_ij, h) for h by Newton, then sets ρ_i = m_i(η/h_i)^D. The BVH is queried again with pure callbacks each iteration until the relative tolerance (default 1e-10) or `max_iterations` (default 50). Failing to converge is a start-up error.
  - It then applies an optional Shepard filter ρ_i ← ρ_i / Σ_j V_j W_ij, on by default.
  - It sums over **all** neighbours, whatever their Part (as the reference Fortran code's initial density sum does), and uses the Simulation's kernel, self term included (the reference Fortran code's self term was Gaussian-only).
  - It **keeps the input pressure**: u is recomputed with a new mandatory per-point EOS function, `energyFromPressure(ρ, p)`. An EOS that cannot provide it causes a start-up error.
  - Input: `initial_density: {method: none | summation, shepard: true, tolerance: 1.0e-10, max_iterations: 50}`.

## Addendum (from *Neighbour search interface*, ADR 0008)

- Every kernel's W, gradWFactor and dWdh must return **exactly 0 for r ≥ κh**. All passes use the symmetric neighbour criterion, so a functor can receive pairs where κh_i ≤ d < κh_j and evaluate the kernel with h_i.
- The density initialiser **rebuilds** the BVH every Newton iteration; re-querying is not enough.
