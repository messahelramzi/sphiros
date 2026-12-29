Kernels
=======

A kernel :math:`W(r, h) = \frac{\sigma_D}{h^D} f(q)`, :math:`q = r/h`, has compact support
:math:`\kappa h`. SPHIROS needs W, its gradient :math:`\nabla W = F\,\mathbf{x}_{ij}` and
:math:`\partial W/\partial h` (for Ω), and every one of them is exactly zero for
:math:`r \ge \kappa h`.

.. figure:: figures/kernels_1d.*
   :width: 48%

.. figure:: figures/kernel_gradients_1d.*
   :width: 48%

   Common SPH kernels in 1D on a common support radius, each normalised to integrate to one: the
   kernels (top) and their gradients (bottom): the Gaussian, the cubic (M4), quartic (M5) and quintic
   (M6) B-splines and the Wendland C2 and C4 kernels, all of which SPHIROS provides. After
   [MZ2020-methodology]_.

The choice of kernel trades smoothness and accuracy against the support's size, hence the number
of neighbours and the cost of each pair pass. The B-splines and the truncated Gaussian are not
positive definite in Fourier space, which can let Particles pair up when the neighbour count is
large; the Wendland kernels are, by construction [Dehnen2012]_. A non-negative kernel is second order
in h: the smoothing error is :math:`\tfrac{M_2}{2D} h^2 \nabla^2 f` with the second moment
:math:`M_2 = \int q^2 W\,\mathrm{d}V > 0`, and every kernel here is non-negative. A higher-order
kernel cancels :math:`M_2` and so takes negative values; its gain holds only on well-ordered
Particles, and a summed density can undershoot, or turn negative near shocks. SPHIROS provides none:
the fourth- and sixth-order Gaussians and the fourth-order Wendland kernels break down on the Sod
shock tube or on the 2D Sedov blast, with negative densities at the shock.

SPHIROS provides the two kernels of the reference Fortran code (the Gaussian and the cubic spline)
and the others below; a new kernel is a type to add (:doc:`../developer/extending`). Every one is
normalised analytically or, for ``sinc``, by quadrature of its shape: none is corrected on the
Particles. :confval:`solver.kernel.type` selects it.

Gaussian (``gaussian``)
-----------------------

.. math::

   W = \frac{\sigma_D}{h^D} e^{-q^2}, \qquad
   F = -\frac{2\sigma_D}{h^{D+2}} e^{-q^2}, \qquad
   \frac{\partial W}{\partial h} = \frac{\sigma_D}{h^{D+1}} e^{-q^2}\,(2q^2 - D),

truncated at κ = 3 and **renormalised over that support**:
:math:`\sigma_D = 1/Z_D` with :math:`Z_D = \int_{q<3} e^{-q^2}\,\mathrm{d}V`, so
:math:`Z_1 = \sqrt{\pi}\,\mathrm{erf}\,3`, :math:`Z_2 = \pi(1 - e^{-9})`,
:math:`Z_3 = \pi^{3/2}\mathrm{erf}\,3 - 6\pi e^{-9}`. With the untruncated normalisation
:math:`\pi^{-D/2}` the truncated kernel would integrate to slightly less than one.

Cubic spline (``cubic_spline``)
-------------------------------

.. math::

   f(q) = \tfrac14 (2 - q)_+^3 - (1 - q)_+^3, \qquad (x)_+ = \max(x, 0),

that is :math:`1 - \frac32 q^2 + \frac34 q^3` on [0, 1] and :math:`\frac14(2 - q)^3` on [1, 2], with
κ = 2 and :math:`\sigma_D = 2/3,\ 10/(7\pi),\ 1/\pi` for D = 1, 2, 3, and
:math:`\partial W/\partial h = -\frac{\sigma_D}{h^{D+1}}\,(D f + q f')`.

Quartic and quintic splines (``quartic_spline``, ``quintic_spline``)
---------------------------------------------------------------------

The next B-splines [Price2012]_, closer to a Gaussian at little more cost:

.. math::

   f_{M5}(q) &= (\tfrac52 - q)_+^4 - 5(\tfrac32 - q)_+^4 + 10(\tfrac12 - q)_+^4, \qquad \kappa = 2.5,\\
   f_{M6}(q) &= (3 - q)_+^5 - 6(2 - q)_+^5 + 15(1 - q)_+^5, \qquad \kappa = 3,

with :math:`\sigma_D = 1/24,\ 96/(1199\pi),\ 1/(20\pi)` (M5) and
:math:`1/120,\ 7/(478\pi),\ 1/(120\pi)` (M6) for D = 1, 2, 3. "Quintic" names the polynomial,
not the order, which stays two.

Wendland kernels (``wendland_c2``, ``wendland_c4``, ``wendland_c6``)
--------------------------------------------------------------------

Compactly supported and positive definite [Wendland1995]_ [Dehnen2012]_, κ = 2, with
:math:`s = q/2` and :math:`t = (1 - s)_+`. In 2D and 3D:

.. math::

   f_{C2} = t^4 (1 + 4s), \qquad
   f_{C4} = t^6 (1 + 6s + \tfrac{35}{3}s^2), \qquad
   f_{C6} = t^8 (1 + 8s + 25s^2 + 32s^3),

with :math:`\sigma_2 = 7/(4\pi),\ 9/(4\pi),\ 39/(14\pi)` and
:math:`\sigma_3 = 21/(16\pi),\ 495/(256\pi),\ 1365/(512\pi)`. In 1D the polynomials differ:

.. math::

   f_{C2} = t^3 (1 + 3s), \qquad
   f_{C4} = t^5 (1 + 5s + 8s^2), \qquad
   f_{C6} = t^7 (1 + 7s + 19s^2 + 21s^3),

with :math:`\sigma_1 = 5/8,\ 3/4,\ 55/64`. C2, C4 and C6 count continuous derivatives, not
orders. They do not pair, but C4 and C6 pay off only with many neighbours (about 200 and 400 in 3D
[Dehnen2012]_), and C2 overestimates the density when neighbours are few.

Sinc kernel (``sinc``)
----------------------

A power of the sinc function [Cabezon2008]_, κ = 2:

.. math::

   f(q) = \left(\frac{\sin x}{x}\right)^{\!n}, \qquad x = \frac{\pi q}{2},

the exponent n (:confval:`solver.kernel.n`, at least 2, default 5) setting how sharp it is. Its
:math:`\sigma_D` has no closed form in n: it is integrated once, when the kernel is built, by the
composite Simpson rule (relative error below :math:`10^{-12}`).

.. _kernel-choice:

Choosing a kernel and η
-----------------------

With :math:`h = \eta\,\Delta x`, :math:`\Delta x = (m/\rho)^{1/D}` the local particle spacing, the
support radius κh spans κη spacings. The kernels for shocks, with the η each one wants and the
default :confval:`solver.kernel.eta` takes for it (``(a)_+ = max(a, 0)``, so each f is zero outside
its support):

.. list-table::
   :header-rows: 1
   :widths: 22 14 8 8 10 26 12

   * - Case
     - Kernel
     - D
     - η
     - Support (Δx)
     - f(q)
     - σ\ :sub:`D`
   * - Shocks, general use
     - ``wendland_c2``
     - 1
     - 1.4–1.5
     - 2.8–3.0
     - :math:`(1 - q/2)_+^3 (1 + 3q/2)`
     - 5/8
   * - Shocks, general use
     - ``wendland_c2``
     - 2, 3
     - 1.4–1.5
     - 2.8–3.0
     - :math:`(1 - q/2)_+^4 (1 + 2q)`
     - 7/(4π), 21/(16π)
   * - Noisy post-shock flow, strong shear or mixing
     - ``wendland_c4``
     - 1
     - 1.8
     - 3.6
     - :math:`(1 - q/2)_+^5 (1 + 5q/2 + 2q^2)`
     - 3/4
   * - Noisy post-shock flow, strong shear or mixing
     - ``wendland_c4``
     - 2, 3
     - 1.8
     - 3.6
     - :math:`(1 - q/2)_+^6 (1 + 3q + 35q^2/12)`
     - 9/(4π), 495/(256π)
   * - Shock tube, or matching older papers
     - ``cubic_spline``
     - 1, 2, 3
     - 1.2
     - 2.4
     - :math:`(2 - q)_+^3 - 4(1 - q)_+^3`
     - 1/6, 5/(14π), 1/(4π)
   * - Existing spline code with few neighbours
     - ``quintic_spline``
     - 1, 2, 3
     - 1.0–1.2
     - 3.0–3.6
     - :math:`(3 - q)_+^5 - 6(2 - q)_+^5 + 15(1 - q)_+^5`
     - 1/120, 7/(478π), 1/(120π)

The cubic spline's f here is 4 times that above, and its σ\ :sub:`D` a quarter: the same W. When η is
left out,
each kernel takes its default: 1.5 for ``wendland_c2``, 1.8 for ``wendland_c4`` and
``wendland_c6``, 1.2 for the Gaussian, the other B-splines and ``sinc``.

* **A smaller η in 1D.** In 1D no sideways neighbours are lost, so the reason for a larger η in 2D
  and 3D does not apply. To match the smoothing of a cubic spline at η = 1.2, use C2 at η ≈ 1.12
  (support 2.24Δx) or C4 at η ≈ 1.34 (2.68Δx): a sharper shock, and a fair comparison in a
  shock-tube test. The table's values also work, but spread the shock over more Particles. The
  convergence of the contact is another matter: on the Sod tube (:doc:`../validation/kernels`) the
  Wendland kernels reach an order of 0.5 in ρ at η = 1.8 (0.76), not at 1.2 (0.29–0.43); C2 at 1.5
  gives 0.46.
* **The Wendland kernels in 1D** are other polynomials than in 2D and 3D: changing σ\ :sub:`D` alone
  is not enough.
* **Other definitions of h.** Some papers and codes take h as the whole support radius, so their 2D
  and 3D Wendland C2 reads :math:`(1 - q)^4 (1 + 4q)`; their h is 2h here.
* **Through a shock** the support, counted in local spacings, stays κη: it shrinks with the
  compression, and the number of neighbours stays about the same.

Neighbours
----------

Two Particles interact when :math:`r_{ij} < \max(\kappa h_i, \kappa h_j)`, the Particle itself
included. The criterion is symmetric, so with a varying h every pair term is seen from both sides
and conservation holds. Each pair is found once per side by an exact search (:doc:`parallel`); no
neighbour list is stored.
