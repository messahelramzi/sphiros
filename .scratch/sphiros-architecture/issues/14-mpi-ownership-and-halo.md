# MPI ownership and halo exchange

Type: grilling
Status: open
Blocked by: 07, 13

## Question

How are Particles owned across MPI ranks, and how does the halo work? ArborX `DistributedTree` creates no ghosts, so SPHiros owns this layer. Cover:

- **Storage**: decided by *Particle data model* (ADR 0003). Ghosts are appended after Owned Particles in the same Views, `Particles::ensureCapacity` grows them, and the field descriptors say which fields travel at each halo point.
- **Send-lists**: how they are built (with `DistributedTree` or from domain bounds).
- **Timing**: the time step has two halo points, both fixed by *Time-step pipeline and module boundaries*. The first comes before the tree is built and carries ρ, u, h, p and c. The second comes between passes A and B and carries Ω (and later ∇v). What is still open: how each exchange is carried out, and whether positions move with the first one.
- **Migration**: how Particles move between ranks. Migration happens at step boundaries, identity is the `int64` global id, and arrays may be reordered freely.
- **Mirror ghosts**: how Fortran-style mirror-plane boundary ghosts coexist with MPI halo ghosts.

This is interface-level only; decomposition and load-balancing algorithms are out of scope.

Input from *Output and restart through PDI* (ADR 0007): on restart, each rank reads a contiguous block of the flat global arrays, whatever the new rank count. The **migration step must therefore handle an arbitrary initial distribution**, not just small moves at a step boundary. The same holds for the initial Particles.

Input from *Neighbour search interface* (ADR 0008): every pass uses the symmetric criterion d < max(κh_i, κh_j). An owned i therefore needs as ghosts every remote j with d < κh_i **or** d < κh_j. The halo depth must cover the larger κh on either side of a rank boundary, so the send-list criterion depends on the senders' h as well as the receivers'.
