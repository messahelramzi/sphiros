# MPI ownership and halo exchange

Type: grilling
Status: open
Blocked by: 07, 13

## Question

How are Particles owned across MPI ranks, and how does the halo work? ArborX `DistributedTree` creates no ghosts, so SPHiros owns this layer. Cover:

- **Storage**: where ghost Particles live in the data model (appended after owned Particles?).
- **Send-lists**: how they are built (with `DistributedTree` or from domain bounds).
- **Timing**: the time step has two halo points, both fixed by *Time-step pipeline and module boundaries*. The first comes before the tree is built and carries ρ, u, h, p and c. The second comes between passes A and B and carries Ω (and later ∇v). What is still open: how each exchange is carried out, and whether positions move with the first one.
- **Migration**: how Particles move between ranks.
- **Mirror ghosts**: how Fortran-style mirror-plane boundary ghosts coexist with MPI halo ghosts.

This is interface-level only; decomposition and load-balancing algorithms are out of scope.
