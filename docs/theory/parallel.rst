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

Near a boundary the kernel's support is cut: the sums miss the Particles that would be beyond it, the
weights no longer add up to one, :math:`\sum_j V_j W_{ij} < 1` (:doc:`sph`), and the density and the
forces there are wrong. Ghost Particles fill the missing part of the support [MZ2020-methodology]_. They
are ordinary neighbours in every sum, but they are not advanced in time: they are made again from
their sources at every rate evaluation.

Mirror planes
~~~~~~~~~~~~~

A mirror plane closes the domain (:confval:`boundaries.mirror_planes`). Each Particle j within
:math:`\kappa h_\text{max}` of it gets a mirror image, the ghost g, on the other side. With **n** the
plane's unit normal and :math:`d_j` the Particle's signed distance to the plane along **n**,

.. math::

   \mathbf{x}_g = \mathbf{x}_j - 2\,d_j\,\mathbf{n}.

The ghost copies its source's mass, density, internal energy, pressure and smoothing length, so the
support is completed with the same state on both sides of the plane: the pressure has no normal
gradient there. Only the velocity depends on the kind of wall; its
normal part is reversed in both:

.. list-table::
   :header-rows: 1
   :widths: 12 36 24 28

   * - Type
     - Ghost velocity
     - Tangential part
     - At the wall
   * - ``slip``
     - :math:`\mathbf{v}_g = \mathbf{v}_j - 2(\mathbf{v}_j\cdot\mathbf{n})\,\mathbf{n}`
     - unchanged
     - :math:`v_n = 0`, :math:`\partial v_t/\partial n = 0`
   * - ``stick``
     - :math:`\mathbf{v}_g = 2\mathbf{v}_w - \mathbf{v}_j`
     - reversed about :math:`\mathbf{v}_w`
     - :math:`\mathbf{v} = \mathbf{v}_w`

:math:`\mathbf{v}_w` is the wall's own velocity, tangential to it, and zero for a fixed wall. The last
column follows from the symmetry: at a point of the plane a Particle and its image are equally far, so
they have equal weights and the sum takes the mean of their velocities,
:math:`\tfrac12(\mathbf{v}_j + \mathbf{v}_g)`. That mean has no normal part in either case, so no fluid
flows through the wall; for ``stick`` it is :math:`\mathbf{v}_w`, for ``slip`` the tangential part of
:math:`\mathbf{v}_j`.

.. only:: html

   The animation follows a Particle i near a wall: the part of its support with no Particles, the
   mirror images that fill it, then the ghosts' velocities for a ``slip`` and for a fixed ``stick`` plane.

   .. raw:: html

      <figure class="align-center" style="margin: 0 0 24px">
        <video autoplay loop muted playsinline controls preload="auto" style="width: 100%"
               aria-label="Animation of mirror ghosts at a flat wall: the Particles near the wall are mirrored to complete the support, then the ghosts take the slip and the stick velocities">
          <source src="../_static/sph_ghosts.mp4" type="video/mp4">
          Your browser cannot play this video; the two figures below show its slip and stick stages.
        </video>
      </figure>

.. figure:: figures/sph_ghosts_slip.png
   :alt: Mirror ghosts at a slip wall, the kernel sum, the velocity of a Particle and its ghost, and the tangential velocity profile
   :width: 100%
   :align: center

   A ``slip`` plane. The ghosts (orange) keep the tangential velocity and reverse the normal one, so
   the tangential velocity reaches the wall without a gradient (bottom right).

.. figure:: figures/sph_ghosts_stick.png
   :alt: The same wall with stick ghosts, whose velocities are the opposite of their sources'
   :width: 100%
   :align: center

   A ``stick`` plane at rest. The ghosts take the opposite velocity, so the interpolated tangential
   velocity falls to zero at the wall (bottom right).

In this example (2D, Wendland C2, h = 1.3Δx) Particle i is half a spacing from the wall. The 13 fluid
Particles in its support, itself included, bring the kernel sum to 0.78 only; the 8 ghosts add 0.22,
for a total of 1.00 (top right).

**The viscous stress.** A mirror ghost's ∇v is reflected like its velocity: with
:math:`\mathbf{R} = \mathbf{I} - 2\mathbf{n}\mathbf{n}^\mathsf{T}`, it is
:math:`\mathbf{R}\,\nabla\mathbf{v}\,\mathbf{R}` for ``slip`` and :math:`-\nabla\mathbf{v}\,\mathbf{R}` for
``stick``. The no-slip walls are validated on Couette flow (:doc:`../validation/viscous`).

**Corners.** Where planes meet, a Particle within reach of several also gets the corner images: the
successive reflections in the planes, each with its own velocity rule. Planes must therefore be pairwise
orthogonal or parallel, and may not cross a periodic axis. A moving wall may meet only ``slip`` planes
whose normal is orthogonal to its velocity: elsewhere the corner image would depend on the order of the
two reflections.

Periodic axes
~~~~~~~~~~~~~

Before the ghosts are made, Owned Particles that left a periodic range
:math:`[lo, hi)` wrap back into it. Each Particle within the reach :math:`\kappa h_\text{max}` of an
end of the range then gets an image shifted by the period L across it, and where two or three
periodic axes meet, the corner images too (one per subset of the near faces). The reach takes
:math:`h_\text{max}` over every rank, so all ranks agree; L must be at least twice the reach, so no
Particle sees both a neighbour and its image, or the run stops with an error. On several ranks, the
MPI halo also queries the shifted positions of the Owned Particles near the faces, so the remote
Particles that an image needs arrive with the halo.

Order of the ghosts
~~~~~~~~~~~~~~~~~~~

The ghosts of halo point 1 come from three providers, in order: the MPI halo, the periodic images,
then the mirror images. Each sees the ghosts of the providers before it, so a periodic image of a
remote Particle exists, and a mirror image of a periodic one; halo point 2 refreshes them in the same
order.
