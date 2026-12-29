# The spatial dimension is a compile-time template parameter, with every D instantiated in one binary

Status: accepted

The spatial dimension D is a template parameter of `Particles<D>`, the Spatial solver, `Leapfrog`, and the ArborX `Point<D>`/`Sphere<D>` types. Vector fields are `View<Real*[D]>`. Symmetric tensors are packed as `View<Real*[NSym(D)]>`, with NSym = 1, 3, 6 in a fixed Voigt-like order. ∇v is a full `[D][D]`.

Every D in {1, 2, 3} is instantiated, and the input file's explicit `dimension` picks one through the same start-up `switch` as the other one-per-Simulation choices (ADR 0004). A compile-time D lets loops over components unroll, makes the kernel normalisation σ_D and the h ∝ (m/ρ)^{1/D} exponent `constexpr`, and matches ArborX's compile-time point types. Instantiating all three keeps one binary able to run the 1D Sod tube and 3D cases.

## Considered options

- **D fixed at build time, one binary per D.** This is what the reference Fortran code does: the dimension is a compile-time parameter of each example. Rejected: switching between 1D and 2D validation cases would need a rebuild.
- **D as a runtime extent (`View<Real**>`).** Rejected: there is no unrolling, no `constexpr` kernel constants, and it would still need a switch to reach `ArborX::Point<D>`.
- **Always 3 components, padded with zeros.** Rejected: 1D and 2D runs would waste memory and work, and a degenerate z would have to be handled in kernels and neighbour search.

## Consequences

- **Compile cost.** Compile time and binary size grow about 3× on top of the combinations from ADR 0004. `SPHIROS_DIMENSIONS` can trim the list, for example to a 3D-only production build.
- **1D search.** ArborX v2.1 builds and queries a BVH of `Point<1>` correctly on OpenMP; this was checked on 2026-12-24. It also works on CUDA: `tests/neighbour_search/` passed for D = 1, 2, 3 on 2026-12-24 (build ticket 06; a manual build with ArborX 2.1, Kokkos 5.2.2 and CUDA 13.1 on an RTX 3080), so 1D is not padded. The self-hosted GPU job (`ci/run-gpu-tests.sh`) runs the same suite on the pinned toolchain; padding 1D to `Point<2>` stays the fallback if it ever fails there.
- **Input check.** The input must state `dimension`, and start-up checks it against the initial Particles. D is never inferred from a mesh.
- **Axisymmetric 2D (r–z) is out of scope.** It would be a new formulation type behind the Spatial solver seam, not a change to D.
