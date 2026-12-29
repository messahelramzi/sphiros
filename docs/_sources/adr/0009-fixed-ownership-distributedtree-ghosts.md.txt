# Fixed Particle ownership; ghost lists built each step with ArborX DistributedTree

Status: accepted (amends ADR 0007's restart rule)

## Fixed ownership

**Particles never move between MPI ranks during a run.** Ownership is set once, at start-up and after a restart, by a one-time spatial partition through the `Decomposition` seam: sort along a space-filling curve, then split into equal blocks. There is no migration until load balancing arrives, and load balancing will plug into the same seam.

## Ghost lists

Cross-rank neighbours are found with **ArborX `DistributedTree`**. Every step, each rank:
1. builds a `DistributedTree` over its Owned Particles, with leaves `Sphere{x_j, κh_j}`;
2. queries it with `SymmetricSphere{x_i, κh_i}` for every Owned Particle, the exact criterion d < max(κh_i, κh_j) from ADR 0008;
3. gets back `(owner rank, index)` for each matching remote j, and removes duplicates;
4. returns those requests to the owners with `MPI_Alltoallv`, so each owner knows its send-lists.

Each send-list is built once per step and used at both halo points. Pair passes A and B stay local over Owned + Ghost Particles (ADR 0001).

## Halo points

- **Halo point 1** (pipeline stage 3) rebuilds ghosts from scratch. They carry m, `part_id`, global id, x, v, ρ, u, h, p and c.
- **Halo point 2** (between passes A and B) updates Ω (later ∇v) in place.
- The field descriptors (ADR 0003) choose the fields.
- **Exchange mechanics.** Data is packed and unpacked on the device, with one `MPI_Alltoall` of counts, then `MPI_Isend`/`MPI_Irecv` between the ranks involved. GPU-aware MPI is used when a build option enables it; host staging is the default.

## Mirror ghosts

Mirror-plane boundary ghosts are created **after** the MPI halo, from Owned and MPI Ghost Particles within κh_max of each plane, corners included. Reflecting across a plane that both Particles lie on only increases their distance, so any j whose mirror image reaches an owned i is already in i's MPI halo. No extra communication is needed. Each mirror ghost stores its source index, so halo point 2 updates its Ω from that source.

## Considered options

- **Migration every step, with bounds-based send-lists** (`dist(x_j, region_s) < max(κh_j, κh_max(s))`). Rejected by choice: ownership stays fixed until load balancing exists, and with fixed ownership the rank regions spread and overlap over time. `DistributedTree`'s top tree, built from each rank's box, handles that, whereas box-based send-lists degrade.
- **Compute-on-owner pair passes through `DistributedTree` callbacks, with no ghosts** (pacman style). Rejected:
  - data would cross ranks once per *pair*, not once per rank;
  - ArborX may run output callbacks twice on its CRS path, which would double heavy pair physics;
  - it would replace ADR 0001's local passes.
- **Keeping the block each rank reads from a file as its ownership.** Rejected: a mesh whose file order is not spatial would scatter every rank across the domain, and every query would reach every rank.

## Consequences

- **Communication grows over long runs.** Rank regions drift and overlap more as the flow evolves, so there are more neighbour ranks and larger halos until load balancing adds migration. This is accepted for now.
- **Two trees per step.** There is a `DistributedTree` over Owned Particles (for ghost lists) and a local BVH over Owned + Ghost Particles (for the passes), so the build cost is roughly doubled.
- **Restart (amends ADR 0007).** After the block read, the one-time partition assigns ownership. There is no migration step.
- **Unverified so far.** That `DistributedTree` accepts the custom `SymmetricSphere` predicate has not been checked. A multi-rank case in `tests/neighbour_search/` must check that each rank's ghost and pair sets match a gathered brute force.
- **A single rank has no MPI ghosts.** Only mirror ghosts exist then.
