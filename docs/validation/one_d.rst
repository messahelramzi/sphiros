One-dimensional shock tubes
===========================

Eight Riemann problems: six two-material shock tubes (cases 01–03: air–air, water–water and
water–air; cases 04–06: a detonation-products explosive against air, Tait water and Grüneisen water),
hot water pulled apart until it cavitates (case 07, a ladder of 1000 to 8000 Particles), and
``examples/sod.yaml`` itself. Cases 01–07 are the reference Fortran code's [MZ2020-validation]_
(:ref:`reference-fortran-code`). Each runs on a ladder of 400, 800, 1600 and 3200 Particles (sod.yaml:
450 to 3600, its own layout with every spacing divided by 2, 4, 8), with slip walls at both ends.
The cases and the gates are in ``tests/validation/cases_1d.py`` and ``test_gates_1d.py``. Every
gated run, with each scheme, starts with the initial density smoothing
(``initial_density: {method: summation, shepard: true}``); the runs without it are reported. Cases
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

TNT detonation products (``JWL``, the reference Fortran code's parameters in g, cm, s: :math:`\rho_0` = 1.63,
A = 5.484e12, B = 9.375e10 dyn/cm², :math:`R_1` = 4.94, :math:`R_2` = 1.21, ω = 0.28) at ρ = 1.63,
eint = 4.2181595e10 erg/g (p = 7.78e10 dyn/cm², 0.078 Mbar) in [0, 200] cm, against air (γ = 1.4,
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

The reference Fortran code's case 05 (``examples/explosive_water.yaml`` at 400 Particles): the TNT of
case 04 against water at rest (``Tait``: :math:`\rho_0` = 1, B = 3.31e9 dyn/cm², γ = 7.15, A = 1e6
dyn/cm², :math:`p_\text{cutoff}` = 220.2726 dyn/cm²) at ρ = 1, eint = 0; t = 4e-4 s; CFL 0.3. Tait is
barotropic, so the water's eint evolves but its pressure follows ρ alone.

.. include:: _generated/table_05_explosive_water_tait.rst

.. figure:: figures/05_explosive_water_tait_profiles.*
   :width: 95%

   Case 05 at t = 4e-4 s, at 400, 800, 1600 and 3200 Particles.

.. figure:: _generated/order_05_explosive_water_tait.*
   :width: 60%

   L1 against N.

Case 06: explosive–water (Mie–Grüneisen)
----------------------------------------

The reference Fortran code's case 06, in g, cm, µs (pressures in Mbar): an explosive (``JWL``,
:math:`\rho_0` = 1.7, A = 5.4094, B = 0.093726 Mbar, :math:`R_1` = 4.5, :math:`R_2` = 1.1, ω = 0.35) at
ρ = 1.7 with :math:`\rho_0 e_\text{int}` = 0.08 Mbar in [0, 200] cm, against water (``MieGruneisen``,
:math:`\rho_0` = 1, :math:`c_0` = 0.1484 cm/µs, :math:`\gamma_0` = 0.11, :math:`S_1` = 1.979, a = 3) at ρ = 1,
eint = 0, p = 0 in [200, 400] cm; t = 350 µs; CFL 0.3.

The end times of cases 04–06 are not the reference Fortran code's: each is about three quarters of the time
the fastest wave takes to reach a wall (5.2e-4 s, 4.1e-4 s and 459 µs), so the exact solution of the
Riemann problem still holds at t_end.

.. include:: _generated/table_06_explosive_water_gruneisen.rst

.. figure:: figures/06_explosive_water_gruneisen_profiles.*
   :width: 95%

   Case 06 at t = 350 µs, at 400, 800, 1600 and 3200 Particles.

.. figure:: _generated/order_06_explosive_water_gruneisen.*
   :width: 60%

   L1 against N.

Case 07: water cavitation
-------------------------

Hot water (``WaterPhaseChange``, the default parameters) at 550 K, compressed to
:math:`p = p_\text{sat} + 1` MPa (ρ = 756.27 kg/m³, eint = 1.1595e6 J/kg), fills [−1, 1] m; the left
half moves at −10 m/s, the right half at +10 m/s. Each side rarefies: a liquid fan at
:math:`c_l` ≈ 1820 m/s down to :math:`p_\text{sat}`, then a narrow fan into the liquid–vapour
mixture, which leaves a cavity at rest around x = 0, void fraction 0.181 and p = 5.76 MPa; t = 4e-4 s;
CFL 0.3. The exact solution is the general-EOS solver's with the mixture's thermodynamic sound
speed (the homogeneous equilibrium one, about 51 m/s there): it sets the characteristics, while the
code takes Wood's (about 1000 m/s at α = 0.01) for its dissipation and time step.

The water pushes into the slip walls, and their own waves would spoil the exact solution there, so
the errors are measured in :math:`|x| \le 0.05` m alone, the cavity and its edges: the walls'
waves reach it only after 5.2e-4 s. The cavity is narrow (±0.022 m at t_end, against the liquid
fan's ±0.73 m), because the mixture's sound speed is 36 times below the liquid's.

.. include:: _generated/table_07_water_cavitation.rst

.. figure:: figures/07_water_cavitation_profiles.*
   :width: 95%

   Case 07 at t = 4e-4 s in :math:`|x| \le 0.05` m, at 1000, 2000, 4000 and 8000 Particles.

.. figure:: _generated/order_07_water_cavitation.*
   :width: 60%

   L1 against N.

The cavity forms at every rung: its void fraction is 0.146 at 1000 Particles and 0.157 at 2000
against the exact 0.181, its edges smeared over about 17 mm at 2000. ρ and p converge at order 0.54
and 0.51, just above the
gates' 0.5, likely held back by the cavity's edge, where the sound speed drops from the liquid's
1820 m/s to the mixture's 51 m/s and the dissipation, scaled by Wood's c, spreads it. Each scheme
gives nearly the same errors, as every Particle has the same mass.

Findings
--------

* **Every gate passes.** Observed orders (ρ, p): Sod 0.77, 0.98; case 01 0.51, 0.98; case 02 0.58,
  0.70; case 03 0.51, 0.85; case 04 0.83, 0.98; case 05 0.64, 0.77; case 06 0.68, 0.97; case 07
  0.54, 0.51.
* **The explosive cases** converge at least as well as the stiffened-gas ones, with the internal
  energy the slowest field (order 0.46 on case 05, where it carries the contact's start-up error, and
  0.53 on case 06; it is not gated). Case 04's mass ratio of 1358 runs only with a time step small
  enough for the interface acceleration.
* **Conductivity between Parts** (cases 02, 03). With ``conductivity_across_parts: false``, every L1 of cases 02
  and 03 is lower on every rung; on case 03 at 3200 Particles, ρ 0.53 against 3.1, eint 2.7e2 against
  3.4e3, p 6.3e5 against 8.9e5, and the orders rise to about 1. It is the recommended setting for
  multi-material runs; the default stays ``true``.
* **The initial density smoothing** (``initial_density: summation``), with which every gated run starts,
  is neutral for the number density scheme on cases 01–06 (every L1 within 3 % at 3200 Particles) and
  better on Sod (v 20 % lower at 3600). With the number density scheme its sum is weighted by the
  Particle's own mass, as Ω is; the mass and volume schemes weight it by the neighbours' masses, which
  smears a contact's mass jump (below).

The runs without the smoothing and with ``conductivity_across_parts: false`` are in the suite's
report for cases 01–03 and Sod; only the defaults and the schemes below are gated.

.. _validation-discretisations:

The three schemes
-----------------

Every case also runs with the mass and volume schemes (``discretisation: mass`` and ``volume``,
:doc:`../theory/equations`), with
the same gates and baselines of their own. The tables give each scheme's L1 at the finest
rung and its observed orders, and the figures each one's profiles (the figures above are the
number density scheme's); every run starts with the initial density smoothing.

.. rubric:: Sod (equal masses)

.. include:: _generated/compare_sod.rst

.. figure:: figures/sod_ladder_profiles_mass.*
   :width: 95%

   Sod with the mass scheme (``discretisation: mass``), at every rung, with the initial density
   smoothing.

.. figure:: figures/sod_ladder_profiles_volume.*
   :width: 95%

   Sod with the volume scheme (``discretisation: volume``), at every rung, with the initial density
   smoothing.

.. rubric:: Case 01: air–air (masses 8:1 across the contact)

.. include:: _generated/compare_01_air_air.rst

.. figure:: figures/01_air_air_profiles_mass.*
   :width: 95%

   Case 01 with the mass scheme (``discretisation: mass``), at every rung, with the initial density
   smoothing.

.. figure:: figures/01_air_air_profiles_volume.*
   :width: 95%

   Case 01 with the volume scheme (``discretisation: volume``), at every rung, with the initial density
   smoothing.

.. rubric:: Case 02: water–water (equal masses)

.. include:: _generated/compare_02_water_water.rst

.. figure:: figures/02_water_water_profiles_mass.*
   :width: 95%

   Case 02 with the mass scheme (``discretisation: mass``), at every rung, with the initial density
   smoothing.

.. figure:: figures/02_water_water_profiles_volume.*
   :width: 95%

   Case 02 with the volume scheme (``discretisation: volume``), at every rung, with the initial density
   smoothing.

.. rubric:: Case 03: water–air (masses 20:1)

.. include:: _generated/compare_03_water_air.rst

.. figure:: figures/03_water_air_profiles_mass.*
   :width: 95%

   Case 03 with the mass scheme (``discretisation: mass``), at every rung, with the initial density
   smoothing.

.. figure:: figures/03_water_air_profiles_volume.*
   :width: 95%

   Case 03 with the volume scheme (``discretisation: volume``), at every rung, with the initial density
   smoothing.

.. rubric:: Case 04: explosive–air (masses 1358:1)

.. include:: _generated/compare_04_explosive_air.rst

.. figure:: figures/04_explosive_air_profiles_mass.*
   :width: 95%

   Case 04 with the mass scheme (``discretisation: mass``), at every rung, with the initial density
   smoothing.

.. figure:: figures/04_explosive_air_profiles_volume.*
   :width: 95%

   Case 04 with the volume scheme (``discretisation: volume``), at every rung, with the initial density
   smoothing.

.. rubric:: Case 05: explosive–water, Tait (masses 1.63:1)

.. include:: _generated/compare_05_explosive_water_tait.rst

.. figure:: figures/05_explosive_water_tait_profiles_mass.*
   :width: 95%

   Case 05 with the mass scheme (``discretisation: mass``), at every rung, with the initial density
   smoothing.

.. figure:: figures/05_explosive_water_tait_profiles_volume.*
   :width: 95%

   Case 05 with the volume scheme (``discretisation: volume``), at every rung, with the initial density
   smoothing.

.. rubric:: Case 06: explosive–water, Mie–Grüneisen (masses 1.7:1)

.. include:: _generated/compare_06_explosive_water_gruneisen.rst

.. figure:: figures/06_explosive_water_gruneisen_profiles_mass.*
   :width: 95%

   Case 06 with the mass scheme (``discretisation: mass``), at every rung, with the initial density
   smoothing.

.. figure:: figures/06_explosive_water_gruneisen_profiles_volume.*
   :width: 95%

   Case 06 with the volume scheme (``discretisation: volume``), at every rung, with the initial density
   smoothing.

.. rubric:: Case 07: water cavitation (equal masses)

.. include:: _generated/compare_07_water_cavitation.rst

.. figure:: figures/07_water_cavitation_profiles_mass.*
   :width: 95%

   Case 07 with the mass scheme (``discretisation: mass``), at every rung, with the initial density
   smoothing.

.. figure:: figures/07_water_cavitation_profiles_volume.*
   :width: 95%

   Case 07 with the volume scheme (``discretisation: volume``), at every rung, with the initial density
   smoothing.

* **Equal masses make the schemes agree.** On Sod and case 02 every Particle has the same mass, and the
  mass scheme gives exactly the number density scheme's errors; the volume scheme differs only slightly
  (its weights are volumes, which the densities make unequal).
* **Across a mass jump the number density scheme is the most accurate** on case 01 (ρ L1 1.2e-3 against
  1.8e-3 for the mass and volume schemes at 3200 Particles) and comparable on case 03, which is why it
  is the default.
* **The smoothing costs the mass and volume schemes accuracy at large mass jumps**: on case 01 their L1
  in v at 3200 Particles are 55 % and 42 % higher than without it, and on case 04 (masses 1358:1) the
  mass scheme's v is five times higher, its v order falling to 0.11 (ρ and p, gated, stay at 0.79 and
  0.89). On case 03 it helps the volume scheme: ρ converges at order 0.60 with it, 0.40 without (the
  contact error stalls at the finest rung).
