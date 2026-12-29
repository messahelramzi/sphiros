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
sampled at :math:`x/t`, giving ρ, v, p and eint through every wave. Vacuum is not handled.

Its tests check the star states of Toro's five ideal-gas tests (his Table 4.2), the Sod wave
positions, an independent exact water–air profile (case 03), the Rankine–Hugoniot conditions across
the shocks, the rarefaction fans' isentropy and continuity, the reduction of the stiffened gas to the
ideal gas at :math:`p_\infty = 0`, and the refusal of a vacuum-generating pair.

The Riemann problem for any EOS (``riemann_eos.py``)
----------------------------------------------------

For the explosive cases 04–06, the same star-pressure equation with wave curves for any EOS of
``eos_models.py`` (Menikoff & Plohr, *Rev. Mod. Phys.* 61, 1989). Each side is a state
(:math:`\rho_K, v_K, e_{\text{int},K}`) of its own model.

* **A shock** (:math:`p > p_K`) reaches the state on the Hugoniot,
  :math:`e_\text{int} = e_{\text{int},K} + \tfrac12 (p + p_K)(\tau_K - \tau)` with
  :math:`p(1/\tau, e_\text{int}) = p`, found by root-finding from :math:`\tau_K` downwards (the weak
  branch); :math:`f_K = \sqrt{(p - p_K)(\tau_K - \tau)}`.
* **A rarefaction** (:math:`p < p_K`) follows the isentrope
  :math:`\mathrm{d}e_\text{int}/\mathrm{d}\rho = p/\rho^2`, integrated by fourth-order Runge–Kutta in
  :math:`\ln\rho` (steps of 1e-3) with cubic Hermite interpolation between the nodes, whose derivatives
  are exact; :math:`f_K = \int_{\rho_K}^{\rho} c/\rho\,\mathrm{d}\rho`. In the fan, the characteristic
  :math:`v \mp c` passes through :math:`x/t` and :math:`v \mp \int c/\rho\,\mathrm{d}\rho` is constant.

The models give p from their formulas only; their sound speed comes from the thermodynamic identity
:math:`c^2 = \partial p/\partial\rho|_{e_\text{int}} + (p/\rho^2)\,\partial p/\partial e_\text{int}|_\rho`
by complex-step derivatives, so the solver does not share the C++ sound speeds it validates. Its tests
check that it reproduces ``riemann.py``'s closed form for Toro's tests, Sod and the water–air case, that
a JWL without its exponential terms is the ideal gas of γ = 1 + ω, and, on the three explosive cases,
the Rankine–Hugoniot conditions across the shock and the isentrope and characteristics across the fan.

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
