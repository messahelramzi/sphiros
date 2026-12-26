One-dimensional shock tubes
===========================

Four Riemann problems: three two-material shock tubes (cases 01–03: air–air, water–water and
water–air) and ``examples/sod.yaml`` itself. Each runs on a ladder of 400, 800, 1600 and 3200 Particles (sod.yaml:
450 to 3600, its own layout with every spacing divided by 2, 4, 8), with slip walls at both ends.
The cases and the gates are in ``tests/validation/cases_1d.py`` and ``test_gates_1d.py``.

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

Findings
--------

* **Every gate passes.** Observed orders (ρ, p): Sod 0.74, 1.02; case 01 0.51, 0.98; case 02 0.58,
  0.69; case 03 0.51, 0.85.
* **Conductivity between Parts.** With ``conductivity_across_parts: false``, every L1 of cases 02
  and 03 is lower on every rung; on case 03 at 3200 Particles, ρ 0.53 against 3.1, u 2.7e2 against
  3.4e3, p 6.3e5 against 8.9e5, and the orders rise to about 1. It is the recommended setting for
  multi-material runs; the default stays ``true``.
* **The density initialiser** (``initial_density: summation``) is neutral on cases 01–03 (every
  L1 within 1 % at 3200 Particles) and slightly better on Sod (v 2.3e-3 against 2.8e-3 at 3600).
  With ``number_density`` its sum is weighted by the Particle's own mass, as Ω is; until build
  ticket 17 it used the neighbours' masses, and was worse on 01 and 03.

These variants run in the suite and appear in its report; only the defaults and the discretisations
below are gated.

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

* **Equal masses make the forms agree.** On Sod and case 02 every Particle has the same mass, and
  ``mass`` gives exactly the ``number_density`` errors; ``volume`` differs only slightly (its weights
  are volumes, which the densities make unequal).
* **Across a mass jump ``number_density`` is the most accurate** on case 01 (ρ L1 1.2e-3 against
  1.6e-3 for ``mass`` at 3200 Particles) and comparable on case 03, which is why it is the default.
* **Case 03 with ``volume``** converges in ρ at order 0.40 only: its contact error stalls at the
  finest rung. With the density summation the order is 0.60, so the gated ``volume`` run of case 03
  uses it; the run without it is in the suite's report.
