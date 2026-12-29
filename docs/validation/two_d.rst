Two-dimensional cases
=====================

Two cases test the 2D solver, the mirror planes and their corners. Resolutions are linear, n
Particles per unit length, so the orders compare with 1D's. The cases and gates are in
``tests/validation/cases_2d.py`` and ``test_gates_2d.py``; both use the default, energy-conserving
viscosity and start with the initial density smoothing
(``initial_density: {method: summation, shepard: true}``).

Planar Sod
----------

The Sod states (γ = 1.4) on the strip [0, 1] × [0, 0.05], the contact at x = 0.5, both sides at
spacing 1/n (equal masses would need a spacing ratio of √8), slip mirror planes on all four sides, so
the corner images are exercised; n = 100, 200, 400, 800 (500 to 32 000 Particles), CFL 0.3, t = 0.2.
The exact solution is the 1D one in x. A further gate checks the flow stays planar: :math:`|v_y|`
must stay at round-off (≤ 1e-8 :math:`\max|v_x|`) up to n = 400; at n = 800 it is reported. The
order and planarity gates apply to the number density scheme; the mass and volume schemes are
reported (below).

.. include:: _generated/table_sod_2d.rst

.. figure:: figures/sod_2d_profiles.*
   :width: 95%

   Planar Sod at t = 0.2, the row of Particles at mid-strip, at n = 100, 200, 400 and 800.

.. figure:: _generated/order_sod_2d.*
   :width: 60%

   L1 against n.

Sedov–Taylor blast wave
-----------------------

A point explosion in a cold gas: ρ₀ = 1, p₀ = 1e-5, γ = 1.4, energy E = 1 for the whole plane. By
symmetry only the quarter [0, 1]² is simulated, with mirror planes at x = 0 and y = 0 and walls at
x = 1 and y = 1 (no wave reaches them); the quarter's E/4 is the internal energy of its 2 × 2 corner
Particles. n = 25, 50, 100, 200 (625 to 40 000 Particles), CFL 0.3, t = 0.25, when the shock is at
r ≈ 0.50. The exact solution is computed by ``tests/validation/sedov.py`` (:doc:`exact`); the
velocity compared is the radial one. The density diffusion is off for this case
(``alpha_rho: 0``, below). The internal energy is reported but not gated: the exact eint is infinite at
the centre. ``examples/sedov_2d.yaml`` is this case at n = 100, with snapshots every 0.025 and
without the initial smoothing (:doc:`../user/examples`).

.. include:: _generated/table_sedov_2d.rst

.. figure:: figures/sedov_2d_profiles.*
   :width: 95%

   Sedov–Taylor at t = 0.25 at n = 25, 50, 100 and 200: the Particles binned in radius (the median,
   and the 5–95 % band at n = 200) against the exact solution. The few Particles of the rarefied
   centre scatter.

.. figure:: figures/sedov_2d_density.*
   :width: 60%

   The density at t = 0.25, n = 200, and the exact shock radius.

.. figure:: _generated/order_sedov_2d.*
   :width: 60%

   L1 against n (eint dotted: not gated).

Findings
--------

* **Every gate passes.** Orders (ρ, v, p, eint): planar Sod 0.56, 0.60, 0.60, 0.52; Sedov 0.54, 0.42,
  0.86 (eint diverges, as expected). Planar Sod with the mass scheme: 0.54, 0.53, 0.42, 0.52; with the
  volume scheme: 0.49, 0.50, 0.67, 0.55 (reported, not gated).
* **The initial smoothing** leaves planar Sod's number density scheme errors unchanged (within 2 %, eint
  up to 11 % higher at n = 800) and Sedov's within 4 % but for v at n = 200 (11 % higher). It makes
  planar Sod with the mass and volume schemes 20–50 % worse, the smoothed sum being weighted by the
  neighbours' masses across the 8:1 jump.
* **The viscosity's direction matters in 2D.** With the full-v\ :sub:`ij` viscosity (``viscosity: full``),
  Sedov lost 16–24 % of its energy by t = 0.25, more at higher resolution and independently of the
  time step, and the shock lagged. The radial form conserves energy exactly and became the default
  (:ref:`theory-viscosity`). Planar Sod is unaffected by the choice.
* **Density diffusion drains a blast's interior.** At the default α\ :sub:`ρ` = 0.5, Sedov's
  interior pressure fell to 0.04 against the exact plateau's 0.313 at n = 100, and the pressure L1
  grew with resolution. The case runs with ``alpha_rho: 0``; the default is kept for shock tubes.
  With both changes, Sedov's pressure L1 at n = 200 falls from 1.3e-1 to 7.6e-3.
* **The other schemes lose planarity at the contact.** Planar Sod also runs with the mass and volume
  schemes (``discretisation: mass`` and ``volume``; the masses jump 8:1 at the contact). Their L1
  converge (table below), but a transverse instability grows from round-off at the contact to 16–30 % of
  :math:`\max|v_x|` at n = 400 and 800 (number density scheme: 3e-10 at n = 400). It is a property of
  those forms at a mass jump, and the reason the number density scheme is the default; the planarity and
  order gates hold for the number density scheme only.

  .. include:: _generated/compare_sod_2d.rst

  .. figure:: figures/sod_2d_profiles_mass.*
     :width: 95%

     Planar Sod with the mass scheme (``discretisation: mass``), the mid-strip row of Particles, with the initial
     density smoothing.

  .. figure:: figures/sod_2d_profiles_volume.*
     :width: 95%

     Planar Sod with the volume scheme (``discretisation: volume``), the mid-strip row of Particles, with the initial
     density smoothing.

* **Shear round-off at the contact.** The radial viscosity does not damp shear, so transverse
  round-off grows at the planar Sod contact with resolution: :math:`\max|v_y|/\max|v_x|` =
  8e-14, 3e-10, 4e-2 at n = 200, 400, 800 (6e-3 at n = 800 without the initial smoothing),
  mid-strip (not at the corners). The errors are unaffected.
  Runs repeat bit for bit on one build and thread count, but at n = 800 the amplified round-off makes
  the L1 sensitive to the order of arithmetic (1 % for a reordered build), well inside the 5 %
  regression margin.
