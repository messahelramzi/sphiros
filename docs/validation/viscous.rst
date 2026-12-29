Viscous flows
=============

Three cases test the Navier–Stokes solver (the ``Newtonian`` material model,
:ref:`theory-viscous-stress`), the moving no-slip wall and the periodic boundaries, against exact
solutions of the incompressible equations. They are in ``tests/validation/cases_viscous.py`` and
``test_gates_viscous.py``. Resolutions are linear, n Particles per unit length, n = 20, 40, 80, and the
error is the SPH-volume weighted L1 of the velocity, :math:`|\mathbf{v} - \mathbf{v}_\text{exact}|`.

The fluid is an ideal gas (γ = 1.4) at ρ = 1 and p₀ = 1, so the Mach number is at most 0.085 and the
flows are incompressible to O(Ma²). A larger p₀ is worse: at p₀ = 10 the SPH gradient's error on the
background pressure, once the lattice deforms, outweighs the dynamic pressure a thousandfold and the
Taylor–Green vortex reverses, with or without viscosity. The artificial viscosity is kept at
:math:`\alpha_v = 0.1` (:math:`\alpha_\rho = \alpha_{e_\text{int}} = 0`): the stress, built from the SPH
∇v, does not see a lattice-scale zig-zag, which Couette's impulsive start excites;
:math:`\alpha_v = 0.1` damps it and adds a viscosity of order
:math:`\alpha_v c h / 8 \approx 2\times10^{-4}` at n = 80, against ν = 0.01 to 0.05. Every run starts
with the initial density smoothing.

**Gates.** The velocity's order of convergence is at least 0.5 with the number density scheme for the
shear layer and Taylor–Green; no velocity L1 grows more than 5 % above ``baseline_viscous.json``, in any
scheme. Couette's order is reported, not gated: it sits on the floor below from n = 20.

**The floor.** The errors level off at 5e-4 to 1.5e-3, 0.5–1.5 % of the velocity scale. It is SPH at a
fixed η on a sheared lattice: as the rows slide past each other the kernel sums change with their
offset, an error that does not shrink with the spacing while h / spacing is fixed. A periodic shear
wave :math:`v_x = V\sin 2\pi y`, with no wall, shows it: the amplitude's error swings between
−6.7e-4 and +7.7e-4 as the rows slide, the decay rate right on average; η = 1.5 lowers it about
threefold.

Viscous shear layer
-------------------

:math:`v_x = \pm v_0` (v₀ = 0.1) on either side of y = 0, periodic in x on [0, 0.4], slip walls at
y = ±0.5; ν = 0.01, t = 1. The exact solution is
:math:`v_x = v_0\,\operatorname{erf}\!\big(y / (2\sqrt{\nu t})\big)`; the walls sit where it is flat to
4e-4 of v₀.

.. include:: _generated/table_shear_layer.rst

.. figure:: _generated/order_shear_layer.*
   :width: 60%

   Velocity L1 against n.

Couette flow
------------

Periodic in x on [0, 0.4], a fixed no-slip wall at y = 0 and one moving at v_w = 0.1 at y = H = 1
(``stick`` with ``velocity``), started from rest; ν = 0.05, t = 2, a third of the way to the linear
steady state. The exact solution is
:math:`v_x = v_w\,y/H - (2v_w/\pi)\sum_k \sin\!\big(k\pi(1 - y/H)\big)\,e^{-k^2\pi^2\nu t/H^2}/k`.

.. include:: _generated/table_couette.rst

.. figure:: _generated/order_couette.*
   :width: 60%

   Velocity L1 against n.

Taylor–Green vortex
-------------------

Periodic in x and y on [0, 1]², :math:`\mathbf{v} = V(\sin kx\cos ky, -\cos kx\sin ky)\,e^{-2\nu k^2 t}`
with k = 2π, V = 0.1, and the matching pressure :math:`p_0 + (\rho V^2/4)(\cos 2kx + \cos 2ky)` at t =
0, given as ``eint`` at the uniform density from a particle file (``particles.file``). ν = 0.05, t =
0.25 (amplitude factor 0.37): without viscosity SPH loses amplitude to particle disorder (half of it by
t = 1 at n = 40), so the physical decay must dominate. At n = 80 the fitted amplitude is 0.03746 against
the exact 0.03727.

.. include:: _generated/table_taylor_green.rst

.. figure:: _generated/order_taylor_green.*
   :width: 60%

   Velocity L1 against n.

The three discretisations
-------------------------

With one mass for every Particle the three are nearly the same here; the finest rung and the orders:

.. include:: _generated/compare_taylor_green.rst
