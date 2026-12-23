# Neighbour search interface

Type: grilling
Status: open
Blocked by: 01, 11

## Question

What is SPHiros's neighbour-search seam, and what policies sit behind it? Cover:

- **Interface**: whether ArborX sits behind a `NeighbourSearch` interface.
- **Neighbour definition**: gather (h_i) or symmetric (max(h_i, h_j), as in the Fortran). Symmetric needs sphere-shaped tree leaves.
- **Predicates and leaves**: how per-Particle h reaches ArborX through `AccessTraits`, and whether a ghost can be told apart from an owned Particle in the leaves.
- **Callback-count test**: the form of the test that checks every pair callback runs exactly once (see the ADR).
- **Precision**: float or double for the search tree.

See *ArborX neighbour search* for the facts.

Already decided by *Time-step pipeline and module boundaries* (`docs/adr/0001-two-pass-callback-pipeline.md`): **no stored neighbour list**. Passes A and B each run an ArborX pure callback over a BVH that is rebuilt every step. A pair functor (i, j) writes only to i. So list shape, Verlet skin and CRS memory are no longer open; a CRS list stays only as the fallback if ArborX ever invokes a callback more than once per pair.

Input from *Spatial dimension* (ADR 0005): the search uses native `ArborX::Point<D>`/`Sphere<D>`. A 1D BVH works on OpenMP (ArborX v2.1). The CUDA 1D check and the `Point<2>` fallback belong to this ticket's CI requirements.

Input from *Kernel and smoothing-length interface*:
- each kernel exposes a `constexpr` support factor κ (Gaussian 3, cubic 2);
- pass A needs only ∇W(h_i), so it can gather within κh_i;
- pass B uses ∇W(h_i) and ∇W(h_j), so its neighbour definition must cover d < max(κh_i, κh_j), the Fortran's symmetric test;
- the density initialiser re-queries the BVH every Newton iteration with a changing h.
