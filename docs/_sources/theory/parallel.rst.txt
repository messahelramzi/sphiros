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

Finding neighbours is the costliest part of a step, and it is redone at every step, since Particles
move. Cell lists, the usual choice of weakly compressible codes, bin space into cells of the support's
size; they fail when h varies by orders of magnitude, as in a blast, where the expanded Particles'
supports span many cells. A tree adapts to any h. The reference Fortran code searched a kd-tree with
the largest support as radius, then filtered the candidates [MZ2020-methodology]_; SPHIROS queries
the exact criterion directly.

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
neighbours each rank needs (with the same symmetric criterion), and their fields are exchanged.
Only the Particles whose support meets another rank's box send a query, the box bounding that
rank's supports (gathered from every rank each step): by the symmetric criterion a remote neighbour
is always within that reach, and the other Particles would find only their own rank's pairs. The fields go
in two rounds:
all of the state at halo point 1, Ω (and ∇v for viscous runs) again at halo point 2. With
``SPHIROS_ENABLE_GPU_AWARE_MPI`` the exchange passes device buffers to MPI directly.

**Reproducibility.** A run gives the same result on any rank count up to round-off; in 1D the
neighbour sums happen to keep their order and the results are identical bit for bit.

.. _theory-boundaries:

Boundaries
----------

Near a boundary the kernel's support is cut: the sums miss the Particles that would be beyond it, and
the density and the forces there are wrong. Ghost Particles fill the missing part of the support
[MZ2020-methodology]_.

.. figure:: figures/ghosts_before.*
   :width: 40%

.. figure:: figures/ghosts_after.*
   :width: 40%

   A mirror plane. Top: a Particle (red) near the wall, whose support (circle) crosses it. Bottom:
   each Particle within reach of the plane gets a mirror image (green) on the other side, which
   completes the support. After [MZ2020-methodology]_.


The ghosts of halo point 1 come from three providers, in order: the MPI halo, the periodic images,
then the mirror images. Each sees the ghosts of the providers before it, so a periodic image of a
remote Particle exists, and a mirror image of a periodic one; halo point 2 refreshes them in the same
order.

**Periodic axes.** Before the ghosts are made, Owned Particles that left a periodic range
:math:`[lo, hi)` wrap back into it. Each Particle within the reach :math:`\kappa h_\text{max}` of an
end of the range then gets an image shifted by the period L across it, and where two or three
periodic axes meet, the corner images too (one per subset of the near faces). The reach takes
:math:`h_\text{max}` over every rank, so all ranks agree; L must be at least twice the reach, so no
Particle sees both a neighbour and its image, or the run stops with an error. On several ranks, the
MPI halo also queries the shifted positions of the Owned Particles near the faces, so the remote
Particles that an image needs arrive with the halo.

**Mirror planes** close the domain: each Particle within :math:`\kappa h_\text{max}` of a plane gets
a mirror image across it. Where planes meet, the corner images are made as well. A ``slip`` plane
reflects the normal velocity; a ``stick`` plane gives the image :math:`2\mathbf{v}_w - \mathbf{v}`,
the opposite velocity for a fixed wall (:math:`\mathbf{v}_w = 0`) or a no-slip wall moving at its
tangential velocity :math:`\mathbf{v}_w`. A mirror ghost's ∇v is reflected like its velocity. Planes
must be pairwise orthogonal or parallel and may not cross a periodic axis. A moving wall may meet only
``slip`` planes whose normal is orthogonal to its velocity: elsewhere the corner image would depend
on the order of the two reflections.
