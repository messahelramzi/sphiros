# Exact symmetric SPH neighbours through a custom ArborX predicate geometry

Status: accepted

Every pair pass uses **one neighbour definition**, the symmetric criterion **d < max(κh_i, κh_j)**, self pair included. That covers pass A, pass B and the density initialiser. It is the reference Fortran code's symmetric test, and it is required because pass B evaluates ∇W(h_j) as well as ∇W(h_i).

**The tree and the predicate.**
- The BVH is built once per step over Owned and Ghost Particles. Each leaf stores only an index, and an `IndexableGetter` gives `Sphere{x_j, κh_j}`.
- Each Owned Particle queries with a custom predicate geometry, `SymmetricSphere{x_i, κh_i}`:
  - at internal nodes it applies the standard sphere–box test, which is conservative because every node's box contains its leaf spheres;
  - at leaves it applies the **exact** test d < max(κh_i, κh_j).
- It is registered through ArborX `GeometryTraits` as a sphere (so centroid-based query sorting still works), and its `intersects` overloads are found by ADL from ArborX's `Intersects<Geometry>::operator()`, which calls `intersects(_geometry, other)` unqualified (`ArborX_Predicates.hpp:80-83`).

**Why it finds every pair.** A qualifying pair (i, j) is never pruned:
- if d < κh_j, x_i lies inside j's leaf sphere and so inside every ancestor box;
- if d < κh_i, x_j lies inside the query sphere and inside every ancestor box of its own leaf.

Leaf radii therefore only need to be κh_j, never a global κh_max. They must use the same h as the queries.

**Verified on 2026-12-24** (OpenMP, ArborX v2.1, D = 1, 2, 3, 20,000 random Particles with a 3× jump in h). The prototype is on branch `prototype/symmetric-neighbour-search` (`src/neighbour_search/PROTOTYPE_symmetric/`).
- Every Particle receives exactly the brute-force neighbour set, checked by count plus index checksums.
- It receives its self pair exactly once.
- Callback calls equal pairs plus N, so no pair is visited twice (the assumption ADR 0001 relies on).

## Considered options

- **Plain `intersects(Sphere{x_i, κh_i})` against sphere leaves.** This was the *ArborX neighbour search* research's suggestion. Two spheres intersect when d < κh_i + κh_j, the **sum**, so it visits 2.0×, 3.9× and 7.1× more candidates than needed in 1D, 2D and 3D, all filtered out in the callback. Rejected.
- **Leaves of radius κh_max.** Correct, but every box grows to the largest h. Across the Sod contact, where h jumps by about 8×, that is a large waste. Rejected.
- **Gather-only (d < κh_i) for pass A and the initialiser.** Rejected by choice: one definition everywhere is simpler, and pairs beyond i's support contribute nothing (see below).

## Consequences

- **Kernels must cut off at r ≥ κh**, returning exactly 0 for W, gradWFactor and dWdh. Pairs with κh_i ≤ d < κh_j reach functors that evaluate kernels with h_i, and the truncated Gaussian is not 0 at 3h unless the kernel cuts it off.
- **The density initialiser rebuilds the BVH on every Newton iteration**, because h changes and the leaf radii must match the h being used.
- **Reliance on ArborX internals.** The design depends on ArborX's ADL dispatch in `Intersects` and on its `GeometryTraits` extension points. They work in v2.1 but are not documented as a user recipe. The `tests/neighbour_search/` suite guards it on every backend (OpenMP in hosted CI, CUDA through the self-hosted GPU job): exact sets against brute force, self exactly once, calls = pairs + N, for D = 1, 2, 3. That suite also covers the CUDA 1D check (ADR 0005).
- **Physics stays ArborX-free.** ArborX sits behind the `neighbour_search` seam, so pair functors receive `(i, j, x_ij[D], r²)` and never include ArborX. An O(N²) brute-force backend implements the same seam for tests.
- **Precision.** The tree's coordinate type is `Real`.
