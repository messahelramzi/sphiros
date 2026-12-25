# Fixed ownership, `DistributedTree` send-lists and the MPI halo

Type: build
Status: done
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

- [x] **Acceptance check:** `DistributedTree` compiles and runs with the custom `SymmetricSphere` predicate against the pinned Kokkos (never compiled before).
- [x] Multi-rank test in `tests/neighbour_search/`: each rank's ghost and pair sets match a gathered brute force.
- [x] 1D Sod on 2 and 4 ranks matches the 1-rank result to round-off-level differences.

## Out of scope

- Load balancing, migration.

## Done

- `src/neighbour_search/distributed_search.hpp`: `remoteNeighbours` — an ArborX `DistributedTree` over Owned Particles (`Sphere{x_j, κh_j}` valued by a packed (rank, index)), queried with the custom `SymmetricSphere`; the acceptance check holds (it compiles and runs with Kokkos 5.2.2 / ArborX 2.1 on OpenMP and CUDA).
- `src/ghosts/mpi_halo.hpp`: `MPIHalo` — requests by `MPI_Alltoall` + `MPI_Alltoallv`, device packing into one contiguous buffer (a row of every halo field per requested Particle), one `MPI_Isend`/`MPI_Irecv` per neighbour rank and halo point, persistent buffers; halo point 2 over the same lists. `GhostRefresh(planes, comm)` runs it before the mirror ghosts, whose sources include the MPI ghosts. `src/particles/field_rows.hpp`: layout-independent row access.
- `src/driver/decomposition.hpp`: `partition`, the one-time Morton partition from rank 0; `sphiros.cpp` partitions, sorts each block by (Part, cell) and runs the solver on `MPI_COMM_WORLD`.
- Tests (OpenMP and CUDA):
  - `tests/neighbour_search/mpi_halo.cpp` on 1, 2 and 4 ranks (20 cases: slab and scattered ownership, with and without corner walls): the MPI ghosts are exactly the remote symmetric neighbours with their fields, every Owned Particle's pairs match a brute force over the gathered cloud and its images, halo point 2 reaches every ghost, and every field shape travels (s, history with 3 and 0 columns, ∇v). 11 of 11 mutations caught.
  - `tests/driver/decomposition.cpp` on 1 to 4 ranks: equal blocks, every Particle once with its fields (optional groups included), 1D intervals in rank order, 2D quadrants. 5 of 5 mutations caught; it found a real bug (2^63 − 1 rounds to 2^63 in 1D, putting the rightmost Particle first).
  - `tests/validation/sod_ranks.cpp` on 2 and 4 ranks: examples/sod.yaml, and its density summation, against a 1-rank run; bitwise identical. Removing the MPI ghosts or halo point 2 fails it.
  - `sod_example_4_ranks_run` / `_h5py`: the binary on 4 ranks writes 21 files of 4 pieces holding the 450 Particles once.
  - The multi-rank tests have a 300 s timeout (a broken halo can make Sod crawl instead of fail).
- Review fixes: the abort region starts before the density initialiser (a one-rank throw inside the halo would otherwise leave the others in a collective); start-up steps on rank 0 alone are agreed before the partition.
- GPU-aware MPI (`SPHIROS_ENABLE_GPU_AWARE_MPI`, off by default): the halo test and Sod on 2 and 4 ranks also pass on CUDA with device buffers handed to Open MPI 5.0.10 (built with CUDA support). Load balancing and migration are out of scope.
