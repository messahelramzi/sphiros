# BVH with `SymmetricSphere` and pure callbacks

Type: build
Status: open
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

- [ ] `tests/neighbour_search/` for D = 1, 2, 3 with a 3× jump in h: neighbour sets match brute force; the self pair arrives exactly once; callback calls = pairs + N. Runs on OpenMP in PR CI and on CUDA in the GPU workflow (or the documented manual script).
- [ ] Only this target includes ArborX.

## Out of scope

- `DistributedTree` (ticket 12).
