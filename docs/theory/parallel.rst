Parallelism, neighbours and boundaries
======================================

Particles
---------

All Particle data lives in one store, a structure of arrays in device memory, one array per field.
Owned Particles come first; Ghost Particles (copies of neighbours owned elsewhere, and mirror
images) follow them, so an index past the owned count is a ghost. Every Particle carries a
permanent ``global_id`` and its ``part_id``.

Owned Particles are sorted by Part, then along a space-filling curve, once at start-up (and at a
restart). Each Part is then a contiguous range, and the per-Particle choice of EOS rarely diverges
within a GPU warp.

Neighbour search
----------------

The search is ArborX's bounding-volume hierarchy, with a custom query shape that implements the
symmetric criterion :math:`r_{ij} < \max(\kappa h_i, \kappa h_j)` exactly. The pair functions run as
callbacks during the traversal: no neighbour list is stored, and each pair function writes only to
its own Particle, so no atomics are needed. Every pair is delivered exactly once per side, the
Particle itself once.

MPI
---

**Ownership is fixed.** At start-up the Particles are split along a Morton (Z-order) curve into
equal blocks, one per rank, and never migrate. There is no load balancing yet: over a long run with
large motion, rank regions overlap more and the halo grows.

**Halo.** Each step, a distributed ArborX tree over every rank's Particles finds the remote
neighbours each rank needs (with the same symmetric criterion), and their fields are exchanged:
all of the state at halo point 1, Ω again at halo point 2. With
``SPHIROS_ENABLE_GPU_AWARE_MPI`` the exchange passes device buffers to MPI directly.

**Reproducibility.** A run gives the same result on any rank count up to round-off; in 1D the
neighbour sums happen to keep their order and the results are identical bit for bit.

Mirror planes
-------------

A mirror plane closes the domain: each Particle within :math:`\kappa h_\text{max}` of the plane gets
a mirror image across it, after the MPI halo (so images of remote Particles exist too). Where planes
meet, the corner images are made as well. A ``slip`` plane reflects the normal velocity; a
``stick`` plane gives the image the opposite velocity. Planes must be pairwise orthogonal or
parallel.
