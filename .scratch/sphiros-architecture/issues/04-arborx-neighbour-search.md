# ArborX neighbour search

Type: research
Status: resolved
Blocked by: 

## Question

How does ArborX expose neighbour search for SPH? Cover: the BVH/radius-query API, the result format (CRS offsets/indices vs. callbacks), variable smoothing length support, rebuild cost, the distributed tree (`DistributedTree`) and how it handles ghost particles across MPI ranks, and which Kokkos backends it supports. Primary sources: ArborX docs, headers and examples.

Reference usage to study: https://gitlab.com/tom_dubrunfaut-group/pacman (local and distributed ArborX with callbacks).

## Answer

Full note: `research/arborx-neighbour-search.md` on local branch `research/arborx-neighbour-search` (commit 049b01f). It is never merged. ArborX is cited at tag v2.1 (8f89be60). Pacman is cited at `main` e910250e and `distributedFE` 195e46fd.

**Requirements.** ArborX v2.1 is header-only and needs Kokkos ≥ 4.5, C++20 and CMake ≥ 3.22. Its CI covers OpenMP, CUDA, HIP and SYCL.

**Building and querying the tree.**
- Build `BoundingVolumeHierarchy(space, attach_indices(values))` each step. It costs O(N log N), and there is **no refit/update API**, so the tree is rebuilt every time.
- Query with `intersects(Sphere{x_i, r_i})`. Per-Particle h needs a custom `AccessTraits`, because `make_intersects` and `findHalf/FullNeighborList` take one fixed radius.

**Result forms.**
- Three are available: a pure callback (nothing stored), CRS `values`/`offsets`, or an output callback that fills CRS.
- For SPH, build CRS once per step and reuse it across kernels, as ArborX's `molecular_dynamics` example does. `setBufferSize` avoids the second pass.
- Callbacks may run more than once per pair and `early_exit` is only a hint, so callbacks must be idempotent.

**Data adaptation.** Separate x/y/z Views need only a small `AccessTraits` struct, with no copy. A rank-2 `View(n,3)` works with no adapter at all.

**DistributedTree.**
- It routes each query to the ranks whose bounds it overlaps, runs the callback on the owning rank, and returns the callback output as CRS. It does not report the rank unless the callback emits it.
- It creates **no ghosts**, so SPHiros must own decomposition and halo exchange, then search locally over owned plus ghost Particles. `DistributedTree` is useful for building ghost send-lists.

**Pacman** is a field-transfer library, not SPH. It uses ArborX 2.1 with Kokkos 5.x.
- **Worth adopting:** zero-copy predicates over rank-2 Views, the CRS-then-separate-kernel pattern, and compute-on-owner distributed output callbacks that return small fixed-size results for one-off cross-rank queries.
- **To avoid:** a pure callback doing non-atomic `+=` and relying on `early_exit` (this breaks ArborX's contract), and heavy work inside CRS output callbacks, which can run twice.

## Addendum (superseded in part by ADR 0008)

The "symmetric pairs via sphere leaves" recipe in §3 is wrong. ArborX's sphere–sphere `intersects` tests d < κh_i + κh_j (the sum), not the max. The exact method is a custom `SymmetricSphere` predicate geometry; see *Neighbour search interface* and `docs/adr/0008-exact-symmetric-neighbours-via-custom-arborx-predicate.md`.
