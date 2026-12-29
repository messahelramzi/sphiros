# MPI ownership and halo exchange

Type: grilling
Status: resolved
Blocked by: 07, 13
Assignee: Ramzi MESSAHEL

## Question

How are Particles owned across MPI ranks, and how does the halo work? ArborX `DistributedTree` creates no ghosts, so SPHIROS owns this layer. Cover:

- **Storage**: decided by *Particle data model* (ADR 0003). Ghosts are appended after Owned Particles in the same Views, `Particles::ensureCapacity` grows them, and the field descriptors say which fields travel at each halo point.
- **Send-lists**: how they are built (with `DistributedTree` or from domain bounds).
- **Timing**: the time step has two halo points, both fixed by *Time-step pipeline and module boundaries*. The first comes before the tree is built and carries ρ, u, h, p and c. The second comes between passes A and B and carries Ω (and later ∇v). What is still open: how each exchange is carried out, and whether positions move with the first one.
- **Migration**: how Particles move between ranks. Migration happens at step boundaries, identity is the `int64` global id, and arrays may be reordered freely.
- **Mirror ghosts**: how mirror-plane boundary ghosts coexist with MPI halo ghosts.

This is interface-level only; decomposition and load-balancing algorithms are out of scope.

Input from *Output and restart through PDI* (ADR 0007): on restart, each rank reads a contiguous block of the flat global arrays, whatever the new rank count. The **migration step must therefore handle an arbitrary initial distribution**, not just small moves at a step boundary. The same holds for the initial Particles.

Input from *Neighbour search interface* (ADR 0008): every pass uses the symmetric criterion d < max(κh_i, κh_j). An owned i therefore needs as ghosts every remote j with d < κh_i **or** d < κh_j. The halo depth must cover the larger κh on either side of a rank boundary, so the send-list criterion depends on the senders' h as well as the receivers'.

## Answer

Resolved by grilling on 2026-12-24. The ADR is `docs/adr/0009-fixed-ownership-distributedtree-ghosts.md`, which amends ADR 0007's restart rule.

- **Fixed ownership, no migration.** Particles stay on their rank for the whole run.
  - Ownership is set once, at start-up and after a restart, by a one-time spatial partition through the `Decomposition` seam: sort along a space-filling curve, then split into equal blocks.
  - Load balancing, and with it migration, comes later behind the same seam.
- **Send-lists through `DistributedTree`, every step:**
  1. build over Owned Particles, with leaves `Sphere{x_j, κh_j}`;
  2. query with `SymmetricSphere{x_i, κh_i}` (ADR 0008) for every Owned Particle;
  3. get back `(owner rank, index)` for each matching remote j, and remove duplicates;
  4. send the requests to the owners with `MPI_Alltoallv`.

  Each send-list is built once per step and used at both halo points. There are no bounds-based send-lists and no compute-on-owner pair passes. Passes A and B stay local (ADR 0001).
- **Halo point 1** (stage 3) rebuilds ghosts from scratch, appended after Owned Particles (ADR 0003). They carry m, `part_id`, global id, x, v, ρ, u, h, p and c.
- **Halo point 2** (between passes A and B) updates Ω (later ∇v) in place over the same list and order.
- The field descriptors choose the fields at each point.
- **Exchange.** Device-side pack and unpack into contiguous per-destination buffers, one `MPI_Alltoall` of counts, then `MPI_Isend`/`MPI_Irecv` between the ranks involved. GPU-aware MPI is enabled by a build option; host staging is the default.
- **Mirror ghosts** are created **after** the MPI halo, from Owned and MPI Ghost Particles within κh_max of each plane, including 2D and 3D corners (through plane intersections, as in the reference Fortran code).
  - Reflection across a plane that both Particles lie on only increases their distance, so the MPI halo already contains every source a mirror image needs, and no extra communication is required.
  - Slip (reflect the normal velocity) and stick (v_g = −v) are as in the reference Fortran code.
  - Each mirror ghost stores its source index, and halo point 2 copies Ω from it after the MPI update.
- **Restart (amends ADR 0007).** After the block read comes the one-time partition, not migration.
- **Tests.** A multi-rank case in `tests/neighbour_search/` checks each rank's ghost set and pair sets against a gathered brute force. It verifies that `DistributedTree` accepts the custom predicate across ranks, which has not been checked yet.
- **Known cost.** Rank regions drift and overlap more over long runs, so halos and neighbour-rank counts grow until load balancing arrives. Each step builds two trees: the `DistributedTree` over owned Particles and the local BVH over owned + ghost.
