# BVH with `SymmetricSphere` and pure callbacks

Type: build
Status: done
Blocked by: 02

## Goal

Promote the `prototype/symmetric-neighbour-search` prototype into the `neighbour_search` module.

Spec: [spec.md](../../sphiros-architecture/spec.md) §5.

## Scope

- `build(Particles<D>, κ)` once per step over owned + ghost; `forEachPair(functor)` delivering `(i, j, x_ij[D], r²)` through ArborX pure callbacks; queries over `[0, n_owned)`.
- `SymmetricSphere{x_i, κh_i}` custom predicate (sphere–box at nodes, exact max test at leaves, `GeometryTraits`, ADL `intersects`); leaves `Sphere{x_j, κh_j}` through an `IndexableGetter`.
- Brute-force O(N²) backend behind the same interface.
- No `early_exit`; coordinate type `Real`.

## Acceptance criteria

- [x] `tests/neighbour_search/` for D = 1, 2, 3 with a 3× jump in h: neighbour sets match brute force; the self pair arrives exactly once; callback calls = pairs + N. Runs on OpenMP in PR CI and on CUDA in the GPU workflow (or the documented manual script).
- [x] Only this target includes ArborX.

## Out of scope

- `DistributedTree` (ticket 12).

## Done

- `src/neighbour_search/`: `bvh_search.hpp` (`BVHSearch<D>`: index-only leaves through the `LeafSphere` IndexableGetter, `SymmetricSphere` with ADL `intersects` and `GeometryTraits`, pure callbacks, no `early_exit`), `brute_force_search.hpp` (`BruteForceSearch<D>`, same interface), `pair_callback.hpp` (the shared criterion and `(i, j, x_ij, r²)` delivery). `common/tensors.hpp` gains `Vec<D>`.
- `tests/neighbour_search/symmetric_search.cpp`: both backends × D = 1, 2, 3, 3× jump in h, Owned + Ghost leaves, against a host reference (count and index checksums per Particle, r² and x_ij sums), self exactly once, calls = pairs + N, gather without atomics; plus no-Ghost and no-Owned cases. 18 tests, OpenMP and CUDA (RTX 3080). Four mutations of the criterion and traversal all caught.
- 1D `Point<1>` on CUDA confirmed: spec §9 and §16 and ADR 0005 updated; no padding.
- Only `neighbour_search` includes ArborX (DEV-07 scan, 33 files).
- CUDA was run by hand in a scratch build (ArborX 2.1 +cuda, Kokkos 5.2.2, CUDA 13.1), not through `ci/run-gpu-tests.sh`; the GPU job covers it on the pinned set.
- The multi-rank ghost/pair-set case of spec §5 belongs to ticket 12 (`DistributedTree`).
