# Spatial dimension

Type: grilling
Status: resolved
Blocked by: 07
Assignee: Ramzi MESSAHEL

## Question

Is the spatial dimension (1D Sod, 2D, 3D sphere) a compile-time template parameter, a runtime value, or a build option? How does that choice ripple through the data model, kernels and neighbour search?

Input from *Particle data model* (ADR 0003): vector and tensor fields are rank-2 `View<Real*[D]>`. This ticket decides whether D is a compile-time extent, a runtime extent (`View<Real**>`), or fixed at 3.

Input from *From input to types* (ADR 0004): if D is a compile-time parameter, every one-per-Simulation combination (kernel × formulation × integrator) is instantiated once per supported D. Weigh that compile-time and binary-size cost.

## Answer

Resolved by grilling on 2026-12-24. The ADR is `docs/adr/0005-compile-time-dimension.md`.

- **Compile-time D.** D is a template parameter of `Particles<D>`, `View<Real*[D]>`, the Spatial solver, `Leapfrog` and `ArborX::Point<D>`/`Sphere<D>`.
  - All of {1, 2, 3} are instantiated, and the start-up `switch` from ADR 0004 picks one.
  - The CMake option `SPHIROS_DIMENSIONS` trims the list, at a cost of about ×3 instantiations.
- **Explicit in the input.** The input states `dimension: 1|2|3`, and start-up checks it against the initial Particles. D is never inferred.
- **Tensors.** Symmetric tensors (σ, s, ε, strain rate) are packed as `View<Real*[NSym(D)]>`, with NSym = 1, 3, 6 in a fixed Voigt-like order. ∇v is a full `[D][D]`. For comparison, the Fortran always stores 6 components.
- **Neighbour search.** It uses native `Point<D>`/`Sphere<D>`.
  - Verified 2026-12-24: ArborX v2.1 builds a BVH over `Point<1, double>` and answers `intersects(Sphere)` queries correctly on OpenMP. The test is in the session scratchpad and was not kept.
  - CUDA must be confirmed in CI. If it fails, only 1D is padded, up to `Point<2>`.
- **Out of scope.** 2D axisymmetric (r–z).

**Facts.**
- The Fortran sets `dim` as a compile-time `parameter` in each example's `param.inc` (for example `run_directory/2D_examples/water_air/param.inc:20`).
- The reference set has 1D examples `01`–`06` and several 2D examples.
