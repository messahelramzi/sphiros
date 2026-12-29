From the continuum to Particles
===============================

This page explains where SPHIROS's equations come from: how SPH turns a continuum into Particles,
why a code for shocks has to be *fully* compressible, and how the three discretisations follow from
one variational principle. The equations themselves, as SPHIROS computes them, are in
:doc:`equations`. The derivation follows the methodology of the reference Fortran code
[MZ2020-methodology]_, after Monaghan [Monaghan2005]_ and Price [Price2012]_.

Smoothing a field
-----------------

Any field f can be written as its own convolution with the Dirac distribution. SPH replaces the
Dirac distribution by a smooth, bell-shaped **kernel** W of width h, the smoothing length:

.. math::

   \tilde f(\mathbf{x}) = \int_\Omega f(\mathbf{y})\,W(\mathbf{x} - \mathbf{y}, h)\,\mathrm{d}\mathbf{y}.

For this to approximate f, the kernel must tend to the Dirac distribution as h → 0 and integrate to
one. It should also have **compact support**: it vanishes beyond a distance κh, so a point feels only
its neighbourhood. With a symmetric kernel the smoothing is second-order accurate in h. A gradient
moves onto the kernel by integration by parts, so only W needs differentiating, never f; the boundary
term drops wherever the support lies inside the domain, and that is why boundaries need special
treatment (:ref:`theory-boundaries`).

.. figure:: figures/kernel_over_particles.png
   :width: 60%
   :align: center

   A kernel :math:`W_h` centred on one Particle of a 2D distribution: only the Particles under it,
   within its support, contribute to the sums at its centre. After [MZ2020-methodology]_.

From integrals to Particles
---------------------------

The medium is then cut into Particles, each with a constant mass :math:`m_j` and a volume
:math:`V_j = m_j/\rho_j`, and the integral becomes a sum over the neighbours within the support:

.. math::

   f_i \approx \sum_j V_j\, f_j\, W_{ij}, \qquad
   \nabla f_i \approx \sum_j V_j\, f_j\, \nabla W_{ij}.

No mesh connects the Particles (figure below): they carry the material, its history and its
interfaces with them, which suits large deformations, fragmentation and the free surfaces of
explosions. The price is that the sums are only approximations of the integrals, exact for no
non-trivial field unless the Particles are many per smoothing length.

.. figure:: figures/mesh_and_particles.png
   :width: 100%
   :align: center

   The same problem, an explosive charge in water next to a structure, discretised with a mesh (left)
   and with Particles (right). After [MZ2020-methodology]_.

The naive gradient above is not even zero for a constant field. Two rewritings fix what matters:
subtracting :math:`f_i` makes the gradient of a constant vanish, and writing
:math:`\nabla p/\rho = \nabla(p/\rho) + (p/\rho^2)\nabla\rho` gives a pressure force whose pair terms
are equal and opposite [Monaghan1992]_, so total momentum is conserved to round-off. The forms
SPHIROS uses are of this conservative kind, but it does not pick them by hand: they come out of the
variational derivation below, with the corrections a varying smoothing length needs.

Weakly and fully compressible SPH
---------------------------------

Most engineering SPH codes are **weakly compressible**: the density barely changes, so h is held
fixed, the kernel depends on the distance alone, and the loss of accuracy of the sums is patched by
renormalising the kernel gradient (a correction matrix per Particle [Randles1996]_) and by
Monaghan's artificial viscosity [Monaghan1983]_. Shocks, detonations and cavitation break that
assumption: density changes by orders of magnitude, and a fixed h either starves the expanded
regions of neighbours or blurs the compressed ones.

SPHIROS is **fully compressible**. Each Particle's smoothing length follows its density,

.. math::

   h_i = \eta\left(\frac{m_i}{\rho_i}\right)^{1/D},

so the number of neighbours stays roughly constant (η sets how many Particles span a kernel). The
kernel then depends on time through h as well as through the distances, and every derivative of W
picks up a term in :math:`\partial W/\partial h`. Neglecting it breaks the conservation of energy;
keeping it consistently is the **grad-h** formulation, with its correction factor Ω.

Three density estimates
-----------------------

SPH can measure density directly, by summing the kernel over the neighbours, in three ways:
weighting by the neighbours' masses (the classic estimate), counting neighbours and multiplying by
the Particle's own mass (a *number density* [Hu2006]_), or weighting by the neighbours' volumes:

.. math::

   \rho_i = \sum_j m_j W_{ij}(h_i), \qquad
   \rho_i = m_i \sum_j W_{ij}(h_i), \qquad
   \rho_i = \rho_i \sum_j V_j W_{ij}(h_i).

The first two resolve shocks well [Price2008]_, but near a boundary the kernel is cut and the sum
underestimates the density, so a summed profile cannot stay flat up to a wall or a free surface.
SPHIROS therefore evolves the density by the **time derivatives** of these estimates, which involve
only the rate of change of the kernel, through the relative velocity and through h:

.. math::

   \frac{\mathrm{d}W_{ij}}{\mathrm{d}t} = \mathbf{v}_{ij}\cdot\nabla W_{ij}(h_i)
     + \frac{\partial W_{ij}}{\partial h_i}\frac{\partial h_i}{\partial\rho_i}\frac{\mathrm{d}\rho_i}{\mathrm{d}t}.

Collecting the :math:`\mathrm{d}\rho_i/\mathrm{d}t` terms on the left gives the continuity equations
of :doc:`equations`, divided by :math:`\Omega_i`. The summation itself remains available once, at
start-up, to smooth an initial state (:ref:`the density initialiser <theory-density-initialiser>`).

The variational principle
-------------------------

The momentum equation that goes with each density estimate is not guessed: it follows from the
Lagrangian of the Particle system, its kinetic energy minus its internal energy,

.. math::

   L = \sum_j m_j\left(\tfrac12|\mathbf{v}_j|^2 - e_{\text{int},j}(\rho_j, s_j)\right).

Each Particle is a small thermodynamic system; with no dissipation its entropy :math:`s_j` is
constant and the first law gives :math:`\mathrm{d}e_\text{int} = (p/\rho^2)\,\mathrm{d}\rho`. The
Euler–Lagrange equations then turn every Particle's dependence on its neighbours' positions,
:math:`\partial\rho_j/\partial\mathbf{x}_i`, into a force. Since h depends on ρ, that derivative
carries the factor :math:`1/\Omega_j`, where Ω gathers the :math:`\partial W/\partial h` terms.

Each density estimate gives its own matched set of Ω, continuity and momentum equations: the *m-scheme*,
the *n-scheme* and the *v-scheme* of the reference Fortran code [MZ2020-methodology]_ [Zisis2015]_,
which are SPHIROS's mass scheme (``mass``), number density scheme (``number_density``, the default) and
volume scheme (``volume``) (:confval:`solver.discretisation`). Because they come from a Lagrangian, each
conserves mass (Particle masses are constant), momentum and total energy exactly in the semi-discrete
equations [Monaghan2005]_ [Price2012]_. With h held fixed and Ω = 1 they fall back to weakly
compressible schemes. The three differ only where the Particle masses differ, that is across a material
interface; there the choice matters (:doc:`../validation/one_d`).

What the principle leaves out
-----------------------------

A Lagrangian describes reversible motion, and a shock is not reversible: kinetic energy has to turn
into heat across it. SPH adds that through artificial dissipation terms, built to complement the
variational schemes and shaped like approximate Riemann solvers [Monaghan1997]_. SPHIROS adds them to
the density, the momentum and the energy (:doc:`dissipation`). The density term was designed with
the reference Fortran code for interfaces between materials, where the density jump is physical and
must not be smoothed away.
