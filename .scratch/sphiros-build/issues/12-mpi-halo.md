# Fixed ownership, `DistributedTree` send-lists and the MPI halo

Type: build
Status: open
Blocked by: 06, 07, 09

## Goal

Run on several ranks.

Spec: [spec.md](../../sphiros-architecture/spec.md) §8.

## Scope

- `Decomposition` seam with the one-time space-filling-curve partition at start-up, followed by the local (Part, cell) sort of each rank's Owned Particles (spec §3).
- Per-step `DistributedTree` over owned Particles (`Sphere{x_j, κh_j}` leaves) queried with `SymmetricSphere`, (rank, index) results deduplicated, requests via `MPI_Alltoallv`.
- Halo point 1 (rebuild ghosts: m, `part_id`, gid, x, v, ρ, u, h, p, c) and halo point 2 (Ω in place), device-side packing, `MPI_Alltoall` counts + `MPI_Isend`/`MPI_Irecv`; GPU-aware MPI as a build option.
- Mirror ghosts built after the MPI halo from owned + MPI ghosts.

## Acceptance criteria

- [ ] **Acceptance check:** `DistributedTree` compiles and runs with the custom `SymmetricSphere` predicate against the pinned Kokkos (never compiled before).
- [ ] Multi-rank test in `tests/neighbour_search/`: each rank's ghost and pair sets match a gathered brute force.
- [ ] 1D Sod on 2 and 4 ranks matches the 1-rank result to round-off-level differences.

## Out of scope

- Load balancing, migration.
