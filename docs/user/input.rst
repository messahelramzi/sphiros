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
computes it. The internal energy's key and field name is ``eint``; the equations write it
:math:`e_\text{int}`. To start from a pressure, convert it yourself; for an ideal gas
:math:`e_\text{int} = p / ((\gamma - 1)\rho)`.

**Vectors have D components**, D being :confval:`simulation.dimension`. A box is a pair of vectors
``[[lo...], [hi...]]``. A vector of the wrong length is an error.

**Units.** SPHIROS does no unit conversion: give every value in one consistent system.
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
      :math:`p = (\gamma - 1)\rho e_\text{int}`, clamped below at ``pcutoff``;
      :math:`c = \sqrt{\gamma p / \rho}`. Parameters ``gamma`` (required) and ``pcutoff``.

   ``StiffenedGas``
      :math:`p = (\gamma - 1)\rho e_\text{int} - \gamma p_\infty`, clamped below at ``pcutoff``;
      :math:`c = \sqrt{\gamma (p + p_\infty) / \rho}`. Parameters ``gamma`` and ``pinf`` (required)
      and ``pcutoff``.

   ``Tait``
      A weakly compressible liquid, :math:`p = B\big((\rho/\rho_0)^\gamma - 1\big) + A`, clamped below at
      ``pcutoff``; :math:`c = \sqrt{\gamma B (\rho/\rho_0)^\gamma / \rho}`. Barotropic: p does not depend
      on eint. Parameters ``rho0``, ``B``, ``gamma`` (required), ``A`` and ``pcutoff``.

   ``JWL``
      Detonation products, :math:`p = F\,\big(A(1 - \tfrac{\omega}{R_1 V})e^{-R_1 V}
      + B(1 - \tfrac{\omega}{R_2 V})e^{-R_2 V} + \omega\rho e_\text{int}\big)` with :math:`V = \rho_0/\rho`, and F the
      burn fraction (``v_cj``). Parameters ``rho0``, ``A``, ``B``, ``R1``, ``R2``, ``omega``
      (required) and ``v_cj``.

   ``JWLIsentropic``
      Detonation products along the Chapman–Jouguet isentrope, :math:`p = F\,\big(A e^{-R_1 V}
      + B e^{-R_2 V} + C V^{-(1+\omega)}\big)`. Barotropic. Parameters ``rho0``, ``A``, ``B``, ``C``,
      ``R1``, ``R2``, ``omega`` (required) and ``v_cj``.

   ``MieGruneisen``
      A solid or liquid under shock, in LS-DYNA's form with :math:`\mu = \rho/\rho_0 - 1`: in
      compression :math:`p = \rho_0 c_0^2\mu\big(1 + (1 - \tfrac{\gamma_0}{2})\mu - \tfrac{a}{2}\mu^2\big)/D^2
      + (\gamma_0 + a\mu)\rho_0 e_\text{int}`, :math:`D = 1 - (S_1 - 1)\mu - S_2\tfrac{\mu^2}{1+\mu}
      - S_3\tfrac{\mu^3}{(1+\mu)^2}`; in tension :math:`p = \rho_0 c_0^2\mu + (\gamma_0 + a\mu)\rho_0 e_\text{int}`.
      Parameters ``rho0``, ``c0``, ``gamma0``, ``S1`` (required), ``S2``, ``S3`` and ``a``.

   ``WaterPhaseChange``
      Water as compressed liquid, liquid–vapour mixture at saturation, or vapour, in SI units. The
      temperature T solves the energy balance at every evaluation; then
      :math:`p = K_0\big((\rho/\rho_l)^{\gamma_l} - 1\big) + p_\text{sat}` in the liquid,
      :math:`p_\text{sat}(T)` in the mixture and :math:`(\gamma_v - 1)\rho C_v T` in the vapour, with
      the saturation curves of water: the homogeneous equilibrium model of [Messahel2018]_. Every
      parameter has a default for water: give none for water.
      The output fields ``temperature`` and ``void_fraction`` show the state. Valid from 278 to 565 K.

   The formulas, the sound speeds and the reference parameter sets are in
   :doc:`../theory/equations`. Every EOS works in the units of the input: give its parameters in
   the units of the states.

.. confval:: eos[].gamma
   :type: real, required

   The ratio of specific heats γ (``IdealGas``, ``StiffenedGas``); the exponent γ (``Tait``).

.. confval:: eos[].pinf
   :type: real, required

   The stiffening pressure :math:`p_\infty` (``StiffenedGas`` only).

.. confval:: eos[].pcutoff
   :type: real
   :default: ``0``

   The floor of the pressure: the EOS returns :math:`\max(p, p_\text{cutoff})` (``IdealGas``,
   ``StiffenedGas``, ``Tait``). ``Tait``'s sound speed is that of the unclamped pressure.

.. confval:: eos[].rho0
   :type: real, required

   The reference density :math:`\rho_0` (``Tait``, ``MieGruneisen``); the explosive's initial
   density (``JWL``, ``JWLIsentropic``).

.. confval:: eos[].A
   :type: real
   :default: ``0`` for ``Tait``; required for ``JWL`` and ``JWLIsentropic``

   ``Tait``: the pressure at :math:`\rho_0`. ``JWL``, ``JWLIsentropic``: the first pressure
   coefficient.

.. confval:: eos[].B
   :type: real, required

   ``Tait``: the stiffness. ``JWL``, ``JWLIsentropic``: the second pressure coefficient.

.. confval:: eos[].C
   :type: real, required

   The power-law coefficient (``JWLIsentropic``).

.. confval:: eos[].R1
   :type: real, required

   The first decay rate :math:`R_1` (``JWL``, ``JWLIsentropic``).

.. confval:: eos[].R2
   :type: real, required

   The second decay rate :math:`R_2` (``JWL``, ``JWLIsentropic``).

.. confval:: eos[].omega
   :type: real, required

   The Grüneisen coefficient ω (``JWL``, ``JWLIsentropic``).

.. confval:: eos[].v_cj
   :type: real
   :default: ``1``

   The relative volume :math:`V_\text{CJ} = \rho_0/\rho_\text{CJ}` of the Chapman–Jouguet state, which
   turns on the burn fraction :math:`F = \min\big(\max\big((1 - V)/(1 - V_\text{CJ}),\ 0\big),\ 1\big)`
   (``JWL``, ``JWLIsentropic``): the pressure is :math:`F` times the products', so the explosive takes
   up pressure as it is compressed and is fully burnt at :math:`V_\text{CJ}`. F follows the current
   density, with no history: an explosive that expands past :math:`\rho_0` returns to F = 0. The
   default ``1`` (and any value from 1 up) turns it off, F = 1. Where F = 0, the density
   initialiser keeps the given ``eint``.

.. confval:: eos[].c0
   :type: real, required

   The bulk sound speed :math:`c_0`, the intercept of the shock-velocity fit
   :math:`U_s = c_0 + S_1 u_p + \dots` (``MieGruneisen``).

.. confval:: eos[].gamma0
   :type: real, required

   The Grüneisen coefficient :math:`\gamma_0` (``MieGruneisen``).

.. confval:: eos[].S1
   :type: real, required

   The first slope of the shock-velocity fit (``MieGruneisen``).

.. confval:: eos[].S2
   :type: real
   :default: ``0``

   The second coefficient of the shock-velocity fit (``MieGruneisen``).

.. confval:: eos[].S3
   :type: real
   :default: ``0``

   The third coefficient of the shock-velocity fit (``MieGruneisen``).

.. confval:: eos[].a
   :type: real
   :default: ``0``

   The first-order volume correction to :math:`\gamma_0` (``MieGruneisen``). With a > 0 the Grüneisen
   factor :math:`\gamma_0 + a\mu` falls to 0 in tension, at :math:`\mu = -\gamma_0/a` (ρ ≈ 0.963
   :math:`\rho_0` for the reference Fortran code's water, a = 3): there p stops depending on eint, and
   below it c² may turn negative and is clamped at 0. Keep such a material out of deep tension, or use
   a = 0.

.. confval:: eos[].gamma_v
   :type: real
   :default: ``1.327``

   The vapour's ratio of heat capacities :math:`\gamma_v`. (``WaterPhaseChange``)

.. confval:: eos[].Lv0
   :type: real
   :default: ``2.5013e6``

   The latent heat of vaporisation :math:`L_v` at :math:`T_0`, J/kg. (``WaterPhaseChange``)

.. confval:: eos[].el0
   :type: real
   :default: ``617``

   The liquid's specific internal energy :math:`e_{l0}` at :math:`T_0`, J/kg. (``WaterPhaseChange``)

.. confval:: eos[].cv_v
   :type: real
   :default: ``1410.8``

   The vapour's heat capacity :math:`C_v`, J/(kg K). (``WaterPhaseChange``)

.. confval:: eos[].K0
   :type: real
   :default: ``3.3e8``

   The liquid's stiffness :math:`K_0`, Pa. (``WaterPhaseChange``)

.. confval:: eos[].gamma_l
   :type: real
   :default: ``7.5``

   The liquid's exponent :math:`\gamma_l`. (``WaterPhaseChange``)

.. confval:: eos[].cv_l
   :type: real
   :default: ``4186``

   The liquid's heat capacity :math:`C_l`, J/(kg K). (``WaterPhaseChange``)

.. confval:: eos[].T0
   :type: real
   :default: ``273.15``

   The reference temperature :math:`T_0`, K, of the phases' energies. (``WaterPhaseChange``)

.. confval:: eos[].pc
   :type: real
   :default: ``2.2064e7``

   The critical pressure :math:`p_c`, Pa. (``WaterPhaseChange``)

.. confval:: eos[].Tc
   :type: real
   :default: ``647.096``

   The critical temperature :math:`T_c`, K. (``WaterPhaseChange``)

.. confval:: eos[].rhoc
   :type: real
   :default: ``322``

   The critical density :math:`\rho_c`, kg/m³. (``WaterPhaseChange``)

.. confval:: eos[].psat_a1
   :type: real
   :default: ``-7.85823``

   Coefficient 1 of :math:`\ln(p_\text{sat}/p_c) = (T_c/T)\sum_i a_i\theta^{m_i}`, m = (1, 1.5, 3, 3.5, 4, 7.5), θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].psat_a2
   :type: real
   :default: ``1.83991``

   Coefficient 2 of :math:`\ln(p_\text{sat}/p_c) = (T_c/T)\sum_i a_i\theta^{m_i}`, m = (1, 1.5, 3, 3.5, 4, 7.5), θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].psat_a3
   :type: real
   :default: ``-11.7811``

   Coefficient 3 of :math:`\ln(p_\text{sat}/p_c) = (T_c/T)\sum_i a_i\theta^{m_i}`, m = (1, 1.5, 3, 3.5, 4, 7.5), θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].psat_a4
   :type: real
   :default: ``22.6705``

   Coefficient 4 of :math:`\ln(p_\text{sat}/p_c) = (T_c/T)\sum_i a_i\theta^{m_i}`, m = (1, 1.5, 3, 3.5, 4, 7.5), θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].psat_a5
   :type: real
   :default: ``-15.9393``

   Coefficient 5 of :math:`\ln(p_\text{sat}/p_c) = (T_c/T)\sum_i a_i\theta^{m_i}`, m = (1, 1.5, 3, 3.5, 4, 7.5), θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].psat_a6
   :type: real
   :default: ``1.77516``

   Coefficient 6 of :math:`\ln(p_\text{sat}/p_c) = (T_c/T)\sum_i a_i\theta^{m_i}`, m = (1, 1.5, 3, 3.5, 4, 7.5), θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].rhol_b1
   :type: real
   :default: ``1.99206``

   Coefficient 1 of :math:`\rho_l/\rho_c = 1 + \sum_i b_i\theta^{n_i}`, n = (1, 2, 5, 16, 43, 110)/3, θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].rhol_b2
   :type: real
   :default: ``1.10123``

   Coefficient 2 of :math:`\rho_l/\rho_c = 1 + \sum_i b_i\theta^{n_i}`, n = (1, 2, 5, 16, 43, 110)/3, θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].rhol_b3
   :type: real
   :default: ``-0.512506``

   Coefficient 3 of :math:`\rho_l/\rho_c = 1 + \sum_i b_i\theta^{n_i}`, n = (1, 2, 5, 16, 43, 110)/3, θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].rhol_b4
   :type: real
   :default: ``-1.75263``

   Coefficient 4 of :math:`\rho_l/\rho_c = 1 + \sum_i b_i\theta^{n_i}`, n = (1, 2, 5, 16, 43, 110)/3, θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].rhol_b5
   :type: real
   :default: ``-45.4485``

   Coefficient 5 of :math:`\rho_l/\rho_c = 1 + \sum_i b_i\theta^{n_i}`, n = (1, 2, 5, 16, 43, 110)/3, θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].rhol_b6
   :type: real
   :default: ``-6.75615e5``

   Coefficient 6 of :math:`\rho_l/\rho_c = 1 + \sum_i b_i\theta^{n_i}`, n = (1, 2, 5, 16, 43, 110)/3, θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].rhov_c1
   :type: real
   :default: ``-2.02957``

   Coefficient 1 of :math:`\ln(\rho_v/\rho_c) = \sum_i c_i\theta^{k_i}`, k = (2, 4, 8, 18, 37, 71)/6, θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].rhov_c2
   :type: real
   :default: ``-2.68781``

   Coefficient 2 of :math:`\ln(\rho_v/\rho_c) = \sum_i c_i\theta^{k_i}`, k = (2, 4, 8, 18, 37, 71)/6, θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].rhov_c3
   :type: real
   :default: ``-5.38107``

   Coefficient 3 of :math:`\ln(\rho_v/\rho_c) = \sum_i c_i\theta^{k_i}`, k = (2, 4, 8, 18, 37, 71)/6, θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].rhov_c4
   :type: real
   :default: ``-17.3151``

   Coefficient 4 of :math:`\ln(\rho_v/\rho_c) = \sum_i c_i\theta^{k_i}`, k = (2, 4, 8, 18, 37, 71)/6, θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].rhov_c5
   :type: real
   :default: ``-44.6384``

   Coefficient 5 of :math:`\ln(\rho_v/\rho_c) = \sum_i c_i\theta^{k_i}`, k = (2, 4, 8, 18, 37, 71)/6, θ = 1 − T/T_c (``WaterPhaseChange``).

.. confval:: eos[].rhov_c6
   :type: real
   :default: ``-64.3486``

   Coefficient 6 of :math:`\ln(\rho_v/\rho_c) = \sum_i c_i\theta^{k_i}`, k = (2, 4, 8, 18, 37, 71)/6, θ = 1 − T/T_c (``WaterPhaseChange``).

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

   The model type:

   ``Inviscid``
      An Euler fluid: no deviatoric stress. No parameters.
   ``Newtonian``
      A Newtonian viscous fluid (the Navier–Stokes equations): τ = 2μ(D − ⅓ tr D I), with D the
      symmetric part of ∇v (:ref:`theory-viscous-stress`). Parameter :confval:`material_models[].mu`.
      The time step is also bounded by 0.125 h²ρ/μ.

.. confval:: material_models[].mu
   :type: number ≥ 0, required

   ``Newtonian``: the dynamic viscosity μ, in Pa·s for SI units. 0 gives an Euler fluid computed the Newtonian way.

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

.. confval:: particles.lattice[].state.eint
   :type: real, required

   The specific internal energy.

.. confval:: particles.lattice[].state.v
   :type: vector
   :default: zero

   The velocity.

.. confval:: particles.file
   :type: map
   :default: none (give ``lattice``, ``file`` or both)

   Particles read from a VTKHDF ``UnstructuredGrid`` of vertex cells (the layout SPHIROS writes,
   :doc:`output`), by rank 0, then distributed. Its point data must hold ``rho`` and ``eint`` (and may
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

   The SPH scheme: ``number_density`` (the number density scheme), ``mass`` (the mass scheme) or
   ``volume`` (the volume scheme): the matched density equation, momentum equation and Ω mass factor
   (:doc:`../theory/equations`), also used by the density initialiser. The schemes differ only across
   Parts of different mass; the validation compares them (:doc:`../validation/index`).

.. confval:: solver.kernel
   :type: map, required

   The smoothing kernel (:doc:`../theory/kernels`).

.. confval:: solver.kernel.type
   :type: string, required

   The kernel (:doc:`../theory/kernels`), with its support radius: ``gaussian`` (3h, renormalised
   over it), ``cubic_spline`` (2h), ``quartic_spline`` (2.5h), ``quintic_spline`` (3h),
   ``wendland_c2``, ``wendland_c4``, ``wendland_c6`` and ``sinc`` (2h).

   A kernel the build leaves out (``SPHIROS_KERNELS``) is refused at start-up.

.. confval:: solver.kernel.n
   :type: real ≥ 2
   :default: ``5``

   The exponent of ``sinc``: :math:`W \propto (\sin x / x)^n`, :math:`x = \pi q/2`; a larger n gives a
   sharper kernel. Another kernel refuses the key.

.. confval:: solver.kernel.eta
   :type: real > 0
   :default: the kernel's: 1.5 for ``wendland_c2``, 1.8 for ``wendland_c4`` and ``wendland_c6``, 1.2 for the others

   The smoothing-length factor η: :math:`h_i = \eta\,(m_i/\rho_i)^{1/D}`. The support radius is κh,
   that is κη particle spacings (:ref:`kernel-choice`).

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

.. confval:: solver.dissipation.alpha_eint
   :type: real
   :default: ``0.5``

   α\ :sub:`eint`, artificial conductivity.

.. confval:: solver.dissipation.beta_eint
   :type: real
   :default: ``1.0``

   β\ :sub:`eint`, in the conductivity's signal velocity.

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
   ``eint`` is recomputed from the EOS at the new density. It is skipped at a restart.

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
   the opposite velocity (a no-slip wall), or :math:`2\mathbf{v}_w - \mathbf{v}` for a moving wall.

.. confval:: boundaries.mirror_planes[].velocity
   :type: vector
   :default: 0 (a fixed wall)

   A ``stick`` plane's own velocity :math:`\mathbf{v}_w`, which must be tangential to it: a moving
   no-slip wall, as the upper wall of Couette flow. A ``slip`` plane takes none. A moving wall may
   meet only ``slip`` planes whose normal is orthogonal to its velocity (elsewhere the corner image
   would depend on the order of the reflections).

.. confval:: boundaries.periodic
   :type: list of maps
   :default: none

   Periodic axes, one entry per axis. A Particle within a kernel support of either end of the range
   gets an image shifted by the period across it, and corner images where two periodic axes meet;
   Particles that leave the range re-enter at the other end. Mirror planes may close the other axes
   (periodic in x with walls in y), but no plane may cross a periodic axis. The range must be at least
   two kernel supports long (2κh_max), so that no Particle sees both a neighbour and its image; a run
   whose h grows past that stops with an error. Works on any number of ranks.

   .. code-block:: yaml

      boundaries:
        periodic:      [ {axis: x, range: [0.0, 0.4]} ]
        mirror_planes: [ {point: [0.0, 0.0], normal: [0.0, -1.0], type: stick},
                         {point: [0.0, 1.0], normal: [0.0, 1.0], type: stick, velocity: [0.1, 0.0]} ]

.. confval:: boundaries.periodic[].axis
   :type: string, required

   ``x``, ``y`` or ``z``, one of the simulation's dimensions; each axis at most once.

.. confval:: boundaries.periodic[].range
   :type: [lo, hi], required

   The period's range along the axis, with hi > lo; positions wrap into [lo, hi).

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
   :default: ``[v, rho, eint, h, p, c, omega]``

   The point-data fields to write:

   ==================  ======================================================
   ``mass``            Particle mass m
   ``v``               velocity
   ``rho``             density ρ
   ``eint``            specific internal energy
   ``h``               smoothing length h
   ``p``               pressure p (from the EOS)
   ``c``               sound speed c (from the EOS)
   ``omega``           the grad-h correction Ω
   ``dvdt``            acceleration
   ``drhodt``          density rate
   ``deintdt``         internal-energy rate
   ``grad_v``          velocity gradient (when a material model needs it)
   ``sigma_dev``       deviatoric stress (likewise)
   ``s``               evolved deviatoric stress (solids)
   ``dsdt``            its rate (solids)
   ``temperature``     temperature T (from the EOS; 0 on Parts whose EOS has none)
   ``void_fraction``   void fraction α, 0 liquid, 1 vapour (likewise)
   ==================  ======================================================

   A field that the run does not hold (``grad_v``, ``sigma_dev``, ``s`` and ``dsdt`` with only
   ``Inviscid`` Parts) is a start-up error. ``temperature`` and ``void_fraction`` are computed only
   for the writes, from each Part's EOS (``WaterPhaseChange`` knows them). They are held only when
   some Part's EOS gives them: otherwise they are left out of the files, with a notice, and nothing
   is allocated for them.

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
