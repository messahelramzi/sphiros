One-dimensional shock tubes
===========================

Seven Riemann problems: six two-material shock tubes (cases 01–03: air–air, water–water and
water–air; cases 04–06: a detonation-products explosive against air, Tait water and Grüneisen water)
and ``examples/sod.yaml`` itself. Each runs on a ladder of 400, 800, 1600 and 3200 Particles (sod.yaml:
450 to 3600, its own layout with every spacing divided by 2, 4, 8), with slip walls at both ends.
The cases and the gates are in ``tests/validation/cases_1d.py`` and ``test_gates_1d.py``. Cases
01–03 and Sod have the closed-form exact solution of stiffened gases; cases 04–06 the general-EOS
solver of :doc:`exact`.

The tables give the L1 error of each field per resolution and the observed order (bold).

Sod (``examples/sod.yaml``)
---------------------------

γ = 1.4; ρ = 1, p = 1 on the left, ρ = 0.125, p = 0.1 on the right of x = 0.5, at rest; t = 0.2;
CFL 0.3. Equal Particle masses, so the left side has eight times as many Particles.

.. include:: _generated/table_sod.rst

.. figure:: figures/sod_ladder_profiles.*
   :width: 95%

   Sod at t = 0.2 at 450, 900, 1800 and 3600 Particles against the exact solution.

.. figure:: _generated/order_sod.*
   :width: 60%

   L1 against N. Solid lines are gated (ρ, p); the dashed grey line is order 0.5.

Case 01: air–air
----------------

γ = 5/3; the Sod states (ρ, p = 1, 1 | 0.125, 0.1) at x = 0.5; equal spacing on both sides, so the
masses jump at the contact; t = 0.2. A fixed time step dt = 1e-4 at 400 Particles, halved with each
refinement: a fixed 1e-4 would break the CFL limit at 3200 Particles (dt v\ :sub:`sig`/h ≈ 0.7 at the
contact) and the run blows up; halving keeps the 400 rung's 0.08.

.. include:: _generated/table_01_air_air.rst

.. figure:: figures/01_air_air_profiles.*
   :width: 95%

   Case 01 at t = 0.2, at 400, 800, 1600 and 3200 Particles.

.. figure:: _generated/order_01_air_air.*
   :width: 60%

   L1 against N.

The density converges slowly at the contact (order 0.51, falling from rung to rung): the mass jump
with equal spacing leaves a density blip there, the classic SPH contact error.

Case 02: water–water
--------------------

Stiffened gas (γ = 7.15, :math:`p_\infty` = 3309), ρ = 1 on both sides, p = 1000 | 1 at x = 2.5 in
[0, 5]; t = 0.01; CFL 0.3.

.. include:: _generated/table_02_water_water.rst

.. figure:: figures/02_water_water_profiles.*
   :width: 95%

   Case 02 at t = 0.01, at 400, 800, 1600 and 3200 Particles.

.. figure:: _generated/order_02_water_water.*
   :width: 60%

   L1 against N.

Case 03: water–air
------------------

Water (stiffened gas, γ = 4.4, :math:`p_\infty` = 6e8, ρ = 1000, p = 1e9) against air (γ = 1.4,
ρ = 50, p = 1e5) at x = 0.7: a density ratio of 20 and a pressure ratio of 10\ :sup:`4` across a
material interface; t = 2.29e-4; CFL 0.3.

.. include:: _generated/table_03_water_air.rst

.. figure:: figures/03_water_air_profiles.*
   :width: 95%

   Case 03 at t = 2.29e-4, at 400, 800, 1600 and 3200 Particles.

.. figure:: _generated/order_03_water_air.*
   :width: 60%

   L1 against N.

Case 04: explosive–air
----------------------

TNT detonation products (``JWL``, the reference code's parameters in g, cm, s: :math:`\rho_0` = 1.63,
A = 5.484e12, B = 9.375e10 dyn/cm², :math:`R_1` = 4.94, :math:`R_2` = 1.21, ω = 0.28) at ρ = 1.63,
u = 4.2181595e10 erg/g (p = 7.78e10 dyn/cm², 0.078 Mbar) in [0, 200] cm, against air (γ = 1.4,
ρ = 1.2e-3, p = 1e6 dyn/cm²) in [200, 400] cm: a density ratio of 1358 and a pressure ratio of 78 000;
t = 3e-4 s. A fixed time step, dt = 2e-8 s at 400 Particles, halved with each refinement: the CFL
bound h/v\ :sub:`sig` does not limit the acceleration of the light air Particles at the interface, and
with CFL 0.3 they overshoot by orders of magnitude in the first steps and the run breaks.

.. include:: _generated/table_04_explosive_air.rst

.. figure:: figures/04_explosive_air_profiles.*
   :width: 95%

   Case 04 at t = 3e-4 s, at 400, 800, 1600 and 3200 Particles.

.. figure:: _generated/order_04_explosive_air.*
   :width: 60%

   L1 against N.

Case 05: explosive–water (Tait)
-------------------------------

The reference code's case 05 (``examples/explosive_water.yaml`` at 400 Particles): the TNT of case 04
against water at rest (``Tait``: :math:`\rho_0` = 1, B = 3.31e9 dyn/cm², γ = 7.15, A = 1e6 dyn/cm²,
:math:`p_\text{cutoff}` = 220.2726 dyn/cm²) at ρ = 1, u = 0; t = 4e-4 s; CFL 0.3. Tait is barotropic, so
the water's u evolves but its pressure follows ρ alone.

.. include:: _generated/table_05_explosive_water_tait.rst

.. figure:: figures/05_explosive_water_tait_profiles.*
   :width: 95%

   Case 05 at t = 4e-4 s, at 400, 800, 1600 and 3200 Particles.

.. figure:: _generated/order_05_explosive_water_tait.*
   :width: 60%

   L1 against N.

Case 06: explosive–water (Mie–Grüneisen)
----------------------------------------

The reference code's case 06, in g, cm, µs (pressures in Mbar): an explosive (``JWL``,
:math:`\rho_0` = 1.7, A = 5.4094, B = 0.093726 Mbar, :math:`R_1` = 4.5, :math:`R_2` = 1.1, ω = 0.35) at
ρ = 1.7 with :math:`\rho_0 u` = 0.08 Mbar in [0, 200] cm, against water (``MieGruneisen``,
:math:`\rho_0` = 1, :math:`c_0` = 0.1484 cm/µs, :math:`\gamma_0` = 0.11, :math:`S_1` = 1.979, a = 3) at ρ = 1,
u = 0, p = 0 in [200, 400] cm; t = 350 µs; CFL 0.3.

The end times of cases 04–06 are not the reference code's: each is about three quarters of the time
the fastest wave takes to reach a wall (5.2e-4 s, 4.1e-4 s and 459 µs), so the exact solution of the
Riemann problem still holds at t_end.

.. include:: _generated/table_06_explosive_water_gruneisen.rst

.. figure:: figures/06_explosive_water_gruneisen_profiles.*
   :width: 95%

   Case 06 at t = 350 µs, at 400, 800, 1600 and 3200 Particles.

.. figure:: _generated/order_06_explosive_water_gruneisen.*
   :width: 60%

   L1 against N.

Findings
--------

* **Every gate passes.** Observed orders (ρ, p): Sod 0.74, 1.02; case 01 0.51, 0.98; case 02 0.58,
  0.69; case 03 0.51, 0.85; case 04 0.84, 0.98; case 05 0.63, 0.77; case 06 0.68, 0.96.
* **The explosive cases** converge at least as well as the stiffened-gas ones, with the internal
  energy the slowest field (order 0.46 on case 05, where it carries the contact's start-up error, and
  0.53 on case 06; it is not gated). Case 04's mass ratio of 1358 runs only with a time step small
  enough for the interface acceleration.
* **Conductivity between Parts** (cases 02, 03). With ``conductivity_across_parts: false``, every L1 of cases 02
  and 03 is lower on every rung; on case 03 at 3200 Particles, ρ 0.53 against 3.1, u 2.7e2 against
  3.4e3, p 6.3e5 against 8.9e5, and the orders rise to about 1. It is the recommended setting for
  multi-material runs; the default stays ``true``.
* **The density initialiser** (``initial_density: summation``) is neutral on cases 01–03 (every
  L1 within 1 % at 3200 Particles) and slightly better on Sod (v 2.3e-3 against 2.8e-3 at 3600).
  With ``number_density`` its sum is weighted by the Particle's own mass, as Ω is; until build
  ticket 17 it used the neighbours' masses, and was worse on 01 and 03.

These variants run in the suite for cases 01–03 and Sod and appear in its report; only the defaults
and the discretisations below are gated.

.. _validation-discretisations:

The three discretisations
-------------------------

Every case also runs with ``discretisation: mass`` and ``volume`` (:doc:`../theory/equations`), with
the same gates and baselines of their own. The tables give each discretisation's L1 at the finest
rung and its observed orders; the figures above are ``number_density``'s.

.. rubric:: Sod (equal masses)

.. include:: _generated/compare_sod.rst

.. rubric:: Case 01: air–air (masses 8:1 across the contact)

.. include:: _generated/compare_01_air_air.rst

.. rubric:: Case 02: water–water (equal masses)

.. include:: _generated/compare_02_water_water.rst

.. rubric:: Case 03: water–air (masses 20:1); ``volume`` with the density summation

.. include:: _generated/compare_03_water_air.rst

.. rubric:: Case 04: explosive–air (masses 1358:1)

.. include:: _generated/compare_04_explosive_air.rst

.. rubric:: Case 05: explosive–water, Tait (masses 1.63:1)

.. include:: _generated/compare_05_explosive_water_tait.rst

.. rubric:: Case 06: explosive–water, Mie–Grüneisen (masses 1.7:1)

.. include:: _generated/compare_06_explosive_water_gruneisen.rst

* **Equal masses make the forms agree.** On Sod and case 02 every Particle has the same mass, and
  ``mass`` gives exactly the ``number_density`` errors; ``volume`` differs only slightly (its weights
  are volumes, which the densities make unequal).
* **Across a mass jump ``number_density`` is the most accurate** on case 01 (ρ L1 1.2e-3 against
  1.6e-3 for ``mass`` at 3200 Particles) and comparable on case 03, which is why it is the default.
* **Case 03 with ``volume``** converges in ρ at order 0.40 only: its contact error stalls at the
  finest rung. With the density summation the order is 0.60, so the gated ``volume`` run of case 03
  uses it; the run without it is in the suite's report.
