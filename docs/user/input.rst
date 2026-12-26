.. _input-reference:

Input reference
===============

A run is described by one YAML file, given on the command line (:doc:`running`). Parsing is
**strict**: an unknown section or key, a missing required key, an unknown type name, a value of the
wrong kind and a reference to a name that does not exist are all start-up errors. Every message names
the file, the entry and the key, for example::

   sod.yaml: parts[1] 'right': eos: no EOS named 'air'

Every key the parser accepts is listed on this page, under its path in the file: ``a.b`` is key
``b`` of the map ``a``, and ``a[]`` is an item of the list ``a``. The test ``docs_input_reference``
fails if a key is missing here, or if this page documents one the parser does not accept.

.. contents:: Sections
   :local:
   :depth: 1

A complete file
---------------

``examples/sod.yaml``, the 1D Sod shock tube, uses every section:

.. literalinclude:: ../../examples/sod.yaml
   :language: yaml

Conventions
-----------

**States are density and specific internal energy.** Input never gives a pressure: the Part's EOS
computes it. To start from a pressure, convert it yourself; for an ideal gas
:math:`u = p / ((\gamma - 1)\rho)`.

**Vectors have D components**, D being :confval:`simulation.dimension`. A box is a pair of vectors
``[[lo...], [hi...]]``. A vector of the wrong length is an error.

**Units.** SPHiros does no unit conversion: give every value in one consistent system.
:confval:`simulation.units` is only a label, copied into the output.

**Numbers.** A real may be written as an integer (``1`` for ``1.0``); an integer key refuses
``1.5``. Booleans are ``true`` and ``false``.

simulation
----------

.. confval:: simulation
   :type: map, required

   The Simulation's identity and dimension.

.. confval:: simulation.name
   :type: string, required

   A name for the run. It is also the prefix of the checkpoint written when a run stops on
   :confval:`time_integration.dt_min` without a :confval:`checkpoint` section
   (``<name>_checkpoint``).

.. confval:: simulation.dimension
   :type: integer, required

   The spatial dimension D: ``1``, ``2`` or ``3``. Never inferred from the Particles. An executable
   built with a reduced ``SPHIROS_DIMENSIONS`` refuses the others (:doc:`install`).

.. confval:: simulation.units
   :type: string
   :default: empty

   A free-text label for the unit system (``"SI"``, ``"cgs"``), written to the ``Units`` attribute of
   every output file. Nothing is converted.

eos
---

.. confval:: eos
   :type: list of maps, required

   The equations of state, each a named instance that Parts refer to by name. Several Parts may
   share one instance.

.. confval:: eos[].name
   :type: string, required

   The instance's name, unique among the EOS.

.. confval:: eos[].type
   :type: string, required

   The EOS type. The parameters it accepts are below; any other key is an error.

   ``IdealGas``
      :math:`p = (\gamma - 1)\rho u`, clamped below at ``pcutoff``;
      :math:`c = \sqrt{\gamma p / \rho}`. Parameters ``gamma`` (required) and ``pcutoff``.

   ``StiffenedGas``
      :math:`p = (\gamma - 1)\rho u - \gamma p_\infty`, clamped below at ``pcutoff``;
      :math:`c = \sqrt{\gamma (p + p_\infty) / \rho}`. Parameters ``gamma`` and ``pinf`` (required)
      and ``pcutoff``.

.. confval:: eos[].gamma
   :type: real, required

   The ratio of specific heats γ (``IdealGas``, ``StiffenedGas``).

.. confval:: eos[].pinf
   :type: real, required

   The stiffening pressure :math:`p_\infty` (``StiffenedGas`` only).

.. confval:: eos[].pcutoff
   :type: real
   :default: ``0``

   The floor of the pressure: the EOS returns :math:`\max(p, p_\text{cutoff})`.

material_models
---------------

.. confval:: material_models
   :type: list of maps, required

   The material models, named instances like the EOS. They give the deviatoric stress (zero for a
   fluid).

.. confval:: material_models[].name
   :type: string, required

   The instance's name, unique among the material models.

.. confval:: material_models[].type
   :type: string, required

   The model type. Today one exists:

   ``Inviscid``
      An Euler fluid: no deviatoric stress. No parameters.

parts
-----

.. confval:: parts
   :type: list of maps, required

   The Parts: groups of Particles sharing an EOS instance and a material model. At least one is
   required. Particles carry their Part as ``part_id``, the Part's index in this list (from 0).

.. confval:: parts[].name
   :type: string, required

   The Part's name, unique among the Parts; :confval:`particles.lattice[].part` and
   :confval:`particles.file.part_map.<id>.part` refer to it.

.. confval:: parts[].eos
   :type: string, required

   The name of an :confval:`eos` instance.

.. confval:: parts[].material_model
   :type: string, required

   The name of a :confval:`material_models` instance.

particles
---------

.. confval:: particles
   :type: map, required

   The initial Particles: a list of lattice regions, a file, or both.

.. confval:: particles.lattice
   :type: list of maps
   :default: none (give ``lattice``, ``file`` or both)

   Regular lattices, one per region. Each region fills its box with cubic cells of side
   :confval:`particles.lattice[].spacing`, one Particle at the centre of each cell, of mass
   :math:`\rho\,\Delta x^D`.

.. confval:: particles.lattice[].part
   :type: string, required

   The Part of the region's Particles.

.. confval:: particles.lattice[].box
   :type: [[lo...], [hi...]], required

   The region's corners. Along every axis, hi must exceed lo, and hi − lo must be a whole number of
   spacings (to a relative 1e-9).

.. confval:: particles.lattice[].spacing
   :type: real > 0, required

   The cell side :math:`\Delta x`.

.. confval:: particles.lattice[].state
   :type: map, required

   The uniform initial state of the region.

.. confval:: particles.lattice[].state.rho
   :type: real > 0, required

   The density ρ.

.. confval:: particles.lattice[].state.u
   :type: real, required

   The specific internal energy u.

.. confval:: particles.lattice[].state.v
   :type: vector
   :default: zero

   The velocity.

.. confval:: particles.file
   :type: map
   :default: none (give ``lattice``, ``file`` or both)

   Particles read from a VTKHDF ``UnstructuredGrid`` of vertex cells (the layout SPHiros writes,
   :doc:`output`), by rank 0, then distributed. Its point data must hold ``rho`` and ``u`` (and may
   hold ``v``, zero if absent) and an integer array naming each point's Part. A pressure array is
   not read.

.. confval:: particles.file.path
   :type: string, required

   The file. A relative path is relative to the input file's directory.

.. confval:: particles.file.part_field
   :type: string, required

   The name of the integer point-data array that holds each point's file Part id.

.. confval:: particles.file.part_map
   :type: map, required

   Maps each file Part id (an integer key) to a Part and the mass of its Particles. At least one
   entry is required; a point whose id is not mapped is an error.

.. confval:: particles.file.part_map.<id>.part
   :type: string, required

   The Part the points with this id belong to.

.. confval:: particles.file.part_map.<id>.mass
   :type: real > 0, required

   The mass of each of those Particles. The mass is constant per Part: two ids mapped to one Part
   must give the same mass.

solver
------

.. confval:: solver
   :type: map, required

   The spatial discretisation (:doc:`../theory/equations`).

.. confval:: solver.formulation
   :type: string
   :default: ``compressible``

   The formulation. Only ``compressible`` exists.

.. confval:: solver.discretisation
   :type: string
   :default: ``number_density``

   The SPH discretisation: ``number_density``, ``mass`` or ``volume``: the matched density equation,
   momentum equation and Ω mass factor (:doc:`../theory/equations`), also used by the density
   initialiser. They differ only across Parts of different mass; the validation compares them
   (:doc:`../validation/index`).

.. confval:: solver.kernel
   :type: map, required

   The smoothing kernel (:doc:`../theory/kernels`).

.. confval:: solver.kernel.type
   :type: string, required

   ``gaussian`` (support 3h, renormalised over it) or ``cubic_spline`` (support 2h).

.. confval:: solver.kernel.eta
   :type: real > 0
   :default: ``1.2``

   The smoothing-length factor η: :math:`h_i = \eta\,(m_i/\rho_i)^{1/D}`.

.. confval:: solver.dissipation
   :type: map
   :default: the values listed under each key

   The Price/Zisis artificial dissipation of density, momentum and energy
   (:doc:`../theory/dissipation`). Each key is optional. The α set the strengths and the β the
   signal velocities; a term with α = 0 is switched off.

.. confval:: solver.dissipation.alpha_rho
   :type: real
   :default: ``0.5``

   α\ :sub:`ρ`, artificial density diffusion, driven by the pressure difference.

.. confval:: solver.dissipation.beta_rho
   :type: real
   :default: ``1.0``

   β\ :sub:`ρ`, in the density term's signal velocity.

.. confval:: solver.dissipation.alpha_v
   :type: real
   :default: ``1.0``

   α\ :sub:`v`, artificial viscosity.

.. confval:: solver.dissipation.beta_v
   :type: real
   :default: ``2.0``

   β\ :sub:`v`, in the viscosity's signal velocity (and the CFL estimate's).

.. confval:: solver.dissipation.alpha_u
   :type: real
   :default: ``0.5``

   α\ :sub:`u`, artificial conductivity.

.. confval:: solver.dissipation.beta_u
   :type: real
   :default: ``1.0``

   β\ :sub:`u`, in the conductivity's signal velocity.

.. confval:: solver.dissipation.conductivity_across_parts
   :type: boolean
   :default: ``true``

   ``false`` drops the conductivity between Particles of different Parts.

.. confval:: solver.dissipation.viscosity
   :type: string
   :default: ``radial``

   The direction of the viscous force. ``radial`` projects it on the line between the Particles and
   conserves total energy in every dimension. ``full`` uses the full relative velocity: identical in 1D, but in 2D and 3D shear loses kinetic energy without
   heating (:ref:`theory-viscosity`).

.. confval:: solver.initial_density
   :type: map
   :default: ``{method: none}``

   An optional start-up pass that replaces the given densities by kernel sums consistent with the
   smoothing lengths (:ref:`theory-density-initialiser`). It keeps each Particle's initial pressure:
   u is recomputed from the EOS at the new density. It is skipped at a restart.

.. confval:: solver.initial_density.method
   :type: string, required

   ``none`` (no other key is accepted) or ``summation``.

.. confval:: solver.initial_density.shepard
   :type: boolean
   :default: ``true``

   With ``summation``: apply the Shepard filter after the Newton solve.

.. confval:: solver.initial_density.tolerance
   :type: real > 0
   :default: ``1.0e-10``

   With ``summation``: the relative tolerance of the Newton solve for h.

.. confval:: solver.initial_density.max_iterations
   :type: integer > 0
   :default: ``50``

   With ``summation``: the iteration limit. Not converging within it is a start-up error.

time_integration
----------------

.. confval:: time_integration
   :type: map, required

   The time loop (:doc:`../theory/time_integration`). Give exactly one of
   :confval:`time_integration.dt` and :confval:`time_integration.cfl`.

.. confval:: time_integration.scheme
   :type: string
   :default: ``leapfrog``

   The integrator. Only ``leapfrog`` (Liu's leapfrog, with a variable time step) exists.

.. confval:: time_integration.end_time
   :type: real > 0, required

   The final time. The last step is shortened to land on it exactly, and the final state is
   evaluated and observed there.

.. confval:: time_integration.dt
   :type: real > 0
   :default: none (give exactly one of ``dt`` and ``cfl``)

   A fixed time step.

.. confval:: time_integration.cfl
   :type: real > 0
   :default: none (give exactly one of ``dt`` and ``cfl``)

   A variable time step: :math:`\Delta t = C \min_i h_i / v_{\text{sig},i}` over every Particle of
   every rank, C being this value. 0.3 is a safe choice.

.. confval:: time_integration.max_steps
   :type: integer > 0
   :default: no limit

   Stop after this many steps, before ``end_time`` if need be.

.. confval:: time_integration.dt_min
   :type: real > 0
   :default: ``1.0e-30``

   A time step below this, or one that is not finite, stops the run with an error and a checkpoint
   of the state at the current time to restart from and debug (:doc:`checkpoint`). The default only
   catches a collapsed step.

boundaries
----------

.. confval:: boundaries
   :type: map
   :default: none (free boundaries)

   The boundary conditions.

.. confval:: boundaries.mirror_planes
   :type: list of maps
   :default: none

   Mirror planes: every Particle within a kernel support of a plane is reflected across it into a
   Ghost Particle, which closes the domain there. In 2D and 3D the corners where planes meet are
   mirrored too. Planes must be pairwise orthogonal or parallel.

.. confval:: boundaries.mirror_planes[].point
   :type: vector, required

   A point of the plane.

.. confval:: boundaries.mirror_planes[].normal
   :type: vector, required

   The plane's outward normal, pointing out of the fluid. It is normalised to unit length; it must
   not be zero.

.. confval:: boundaries.mirror_planes[].type
   :type: string, required

   ``slip`` reflects the normal velocity component (a free-slip wall); ``stick`` gives the ghost
   the opposite velocity (a no-slip wall).

output
------

.. confval:: output
   :type: map
   :default: no output

   The output files (:doc:`output`): one VTKHDF file per output time, ``<prefix>_NNNNNN.vtkhdf``,
   and the ParaView index ``<prefix>.vtkhdf.series``. Positions, ``global_id`` and ``part_id`` are
   always written.

.. confval:: output.prefix
   :type: string, required

   The path prefix of the files, for example ``out/sod``. Its directory is created.

.. confval:: output.every
   :type: map, required

   When to write: exactly one of :confval:`output.every.steps` and :confval:`output.every.time`.
   Both schedules include the initial state (step 0, time 0). The final state is written only if it
   falls on the schedule: choose ``end_time`` as a multiple of :confval:`output.every.time` to get
   it.

.. confval:: output.every.steps
   :type: integer > 0
   :default: none (give exactly one of ``steps`` and ``time``)

   Write when the step number is a multiple of this.

.. confval:: output.every.time
   :type: real > 0
   :default: none (give exactly one of ``steps`` and ``time``)

   Write at every multiple of this time. The time step is shortened to land on each of them exactly.

.. confval:: output.fields
   :type: list of names
   :default: ``[v, rho, u, h, p, c, omega]``

   The point-data fields to write:

   ==============  ======================================================
   ``mass``        Particle mass m
   ``v``           velocity
   ``rho``         density ρ
   ``u``           specific internal energy u
   ``h``           smoothing length h
   ``p``           pressure p (from the EOS)
   ``c``           sound speed c (from the EOS)
   ``omega``       the grad-h correction Ω
   ``dvdt``        acceleration
   ``drhodt``      density rate
   ``dudt``        internal-energy rate
   ``grad_v``      velocity gradient (when a material model needs it)
   ``sigma_dev``   deviatoric stress (likewise)
   ``s``           evolved deviatoric stress (solids)
   ``dsdt``        its rate (solids)
   ==============  ======================================================

   A field that the run does not hold (``grad_v``, ``sigma_dev``, ``s`` and ``dsdt`` with only
   ``Inviscid`` Parts) is a start-up error.

checkpoint
----------

.. confval:: checkpoint
   :type: map
   :default: no checkpoints

   Checkpoints to restart from (:doc:`checkpoint`): ``<prefix>_SSSSSSSS.vtkhdf``, SSSSSSSS being the
   step. A restart reproduces the uninterrupted run.

.. confval:: checkpoint.prefix
   :type: string, required

   The path prefix of the checkpoint files. Its directory is created.

.. confval:: checkpoint.every
   :type: map, required

   When to write: exactly one of :confval:`checkpoint.every.steps` and
   :confval:`checkpoint.every.time`. No checkpoint is written at the initial time; checkpoints never
   shorten the time step.

.. confval:: checkpoint.every.steps
   :type: integer > 0
   :default: none (give exactly one of ``steps`` and ``time``)

   Write at steps n, 2n, 3n, …

.. confval:: checkpoint.every.time
   :type: real > 0
   :default: none (give exactly one of ``steps`` and ``time``)

   Write at the first step at or after each multiple of this time.

.. confval:: checkpoint.keep
   :type: integer > 0
   :default: ``2``

   How many of the latest checkpoints to keep; older ones of the prefix are deleted.
