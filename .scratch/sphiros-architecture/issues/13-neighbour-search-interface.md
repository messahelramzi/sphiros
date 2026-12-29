# Neighbour search interface

Type: grilling
Status: resolved
Blocked by: 01, 11
Assignee: Ramzi MESSAHEL

## Question

What is SPHiros's neighbour-search seam, and what policies sit behind it? Cover:

- **Interface**: whether ArborX sits behind a `NeighbourSearch` interface.
- **Neighbour definition**: gather (h_i) or symmetric (max(h_i, h_j), as in the reference Fortran code). Symmetric needs sphere-shaped tree leaves.
- **Predicates and leaves**: how per-Particle h reaches ArborX through `AccessTraits`, and whether a ghost can be told apart from an owned Particle in the leaves.
- **Callback-count test**: the form of the test that checks every pair callback runs exactly once (see the ADR).
- **Precision**: float or double for the search tree.

See *ArborX neighbour search* for the facts.

Already decided by *Time-step pipeline and module boundaries* (`docs/adr/0001-two-pass-callback-pipeline.md`): **no stored neighbour list**. Passes A and B each run an ArborX pure callback over a BVH that is rebuilt every step. A pair functor (i, j) writes only to i. So list shape, Verlet skin and CRS memory are no longer open; a CRS list stays only as the fallback if ArborX ever invokes a callback more than once per pair.

Input from *Spatial dimension* (ADR 0005): the search uses native `ArborX::Point<D>`/`Sphere<D>`. A 1D BVH works on OpenMP (ArborX v2.1). The CUDA 1D check and the `Point<2>` fallback belong to this ticket's CI requirements.

Input from *Kernel and smoothing-length interface*:
- each kernel exposes a `constexpr` support factor κ (Gaussian 3, cubic 2);
- pass A needs only ∇W(h_i), so it can gather within κh_i;
- pass B uses ∇W(h_i) and ∇W(h_j), so its neighbour definition must cover d < max(κh_i, κh_j), the reference Fortran code's symmetric test;
- the density initialiser re-queries the BVH every Newton iteration with a changing h.

## Answer

Resolved by grilling on 2026-12-24. The ADR is `docs/adr/0008-exact-symmetric-neighbours-via-custom-arborx-predicate.md`. The prototype and its verification are on branch `prototype/symmetric-neighbour-search` (commit 9e6dbc5, `src/neighbour_search/PROTOTYPE_symmetric/run.sh`). That branch is never merged.

- **Seam.** `neighbour_search` owns the BVH and hides ArborX.
  - `build(Particles<D>, κ)` runs once per step, then `forEachPair(functor)` calls the functor with `(i, j, x_ij[D], r²)`.
  - Physics functors never include ArborX.
  - Backends: the ArborX BVH (production) and an O(N²) brute force (tests).
- **One neighbour definition, everywhere**: the symmetric criterion d < max(κh_i, κh_j), self included. It applies to pass A, pass B and the density initialiser; there is no gather-only predicate.
  - It is implemented as a custom predicate geometry `SymmetricSphere{x_i, κh_i}`: the sphere–box test at internal nodes, the exact max test at leaves, and `GeometryTraits` registering it as a sphere (so queries are still sorted). Its `intersects` overloads are found by ADL (`ArborX_Predicates.hpp:80-83`).
  - Leaves are `Sphere{x_j, κh_j}`, not κh_max. Every qualifying pair reaches its leaf: if d < κh_j, x_i is inside j's leaf sphere; if d < κh_i, x_j is inside the query sphere. Either way it lies inside every ancestor box.
- **Correction to *ArborX neighbour search*.** Its suggested `intersects(Sphere)` against sphere leaves tests the **sum** κh_i + κh_j, not the max. That means 2.0×, 3.9× and 7.1× too many candidates in 1D, 2D and 3D.
- **Verified 2026-12-24** on OpenMP with ArborX v2.1, for D = 1, 2, 3, with 20,000 random Particles and a 3× jump in h:
  - 0 Particles whose neighbour set differs from brute force (count, Σj and Σj² checked per Particle);
  - 0 Particles whose self pair is not delivered exactly once;
  - callback calls equal pairs + N.
- **Kernel rule.** W, gradWFactor and dWdh return exactly 0 at r ≥ κh. They must, because pairs with κh_i ≤ d < κh_j reach functors using h_i.
- **Leaf radii must match the queries' h.** In a time step, h is computed in stage 1, before the build. The **density initialiser rebuilds the BVH on every Newton iteration**.
- **Leaves and ghosts.** Leaves store only the index, with an `IndexableGetter` over `Particles`. Queries cover only `[0, n_owned)`. A neighbour is a Ghost Particle when its index is ≥ n_owned, so no flag is needed.
- **Self pairs** are always delivered, and each functor handles them (Ω and the summation density need W(0) and ∂W/∂h(0); ∇W(0) = 0).
- **Test suite** `tests/neighbour_search/`, run on every CI backend (OpenMP and CUDA now, HIP later), for D = 1, 2, 3 with a jump in h:
  - each Particle's neighbour set matches brute force;
  - the self pair arrives exactly once;
  - calls = pairs + N.

  It guards ADR 0001 and ADR 0008 and covers the CUDA 1D check (ADR 0005).
- **Precision.** The tree's coordinate type is `Real`.
