Exact solutions
===============

The reference solutions are computed by small Python modules in ``tests/validation/``, tested on
their own (``ctest -R validation_exact``).

The Riemann problem (``riemann.py``)
------------------------------------

The exact solution of the 1D Riemann problem for ideal and stiffened gases, possibly a different
gas on each side (Toro, *Riemann Solvers and Numerical Methods for Fluid Dynamics*, ch. 4; a
stiffened gas is an ideal gas in :math:`p + p_\infty`, after Ivings, Causon & Toro 1998). The
star-region pressure solves :math:`f_L(p^*) + f_R(p^*) + v_R - v_L = 0`; the solution is then
sampled at :math:`x/t`, giving ρ, v, p and u through every wave. Vacuum is not handled.

Its tests check the star states of Toro's five ideal-gas tests (his Table 4.2), the Sod wave
positions, an independent exact water–air profile (case 03), the Rankine–Hugoniot conditions across
the shocks, the rarefaction fans' isentropy and continuity, the reduction of the stiffened gas to the
ideal gas at :math:`p_\infty = 0`, and the refusal of a vacuum-generating pair.

Sedov–Taylor (``sedov.py``)
---------------------------

The self-similar solution of a point explosion of energy E in a gas of density ρ₀, planar,
cylindrical or spherical (ν = 1, 2, 3). The shock radius is

.. math::

   r_s(t) = \left(\frac{E}{\alpha\,\rho_0}\right)^{1/(\nu + 2)} t^{2/(\nu + 2)},

and behind it the flow depends on :math:`\lambda = r/r_s` only. The module integrates the
similarity ODEs for the reduced velocity, density and pressure inward from the strong-shock jump
conditions at λ = 1 (fourth-order Runge–Kutta), and finds α from the energy integral

.. math::

   \alpha = \sigma_\nu\,\delta^2 \int_0^1 \Big(\frac{g f^2}{2} + \frac{h}{\gamma - 1}\Big)\lambda^{\nu - 1}\,\mathrm{d}\lambda,

with :math:`\delta = 2/(\nu+2)` and :math:`\sigma_\nu = 2, 2\pi, 4\pi`. For γ = 1.4 it gives
α = 0.9841 (cylindrical) and 0.8511 (spherical), Kamm & Timmes' values (2007) to 5e-4; the planar
case is checked by its swept mass. Its tests also check the mass swept by the shock, the jump at the
shock and the central pressure plateau. The solution assumes a strong shock: the counter-pressure
p₀ only fills the gas ahead of it. That is exact as p₀ → 0, hence the cold gas of the 2D case
(p₀ = 1e-5).
