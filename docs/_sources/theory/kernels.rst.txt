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
   kernels (top) and their gradients (bottom). The Gaussian and the cubic (M4) B-spline are SPHIROS's;
   the quartic (M5) and quintic (M6) B-splines and the Wendland C2 and C4 kernels are shown for
   comparison. After [MZ2020-methodology]_.

The choice of kernel trades smoothness and accuracy against the support's size, hence the number
of neighbours and the cost of each pair pass. The B-splines and the truncated Gaussian are not
positive definite in Fourier space, which can let Particles pair up when the neighbour count is
large; the Wendland kernels are, by construction [Dehnen2012]_. SPHIROS provides the two kernels of
the reference Fortran code; a new kernel is a type to add (:doc:`../developer/extending`).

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

Neighbours
----------

Two Particles interact when :math:`r_{ij} < \max(\kappa h_i, \kappa h_j)`, the Particle itself
included. The criterion is symmetric, so with a varying h every pair term is seen from both sides
and conservation holds. Each pair is found once per side by an exact search (:doc:`parallel`); no
neighbour list is stored.
