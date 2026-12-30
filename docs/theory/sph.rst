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

For this to approximate f, the kernel must integrate to one and tend to the Dirac distribution as
h → 0:

.. math::

   \int W(\mathbf{x} - \mathbf{y}, h)\,\mathrm{d}\mathbf{y} = 1, \qquad
   \lim_{h\to 0} W(\mathbf{x} - \mathbf{y}, h) = \delta(\mathbf{x} - \mathbf{y}).

It should also have **compact support**: it vanishes beyond a distance κh, so a point feels only its
neighbourhood. And it should be symmetric, a function of the distance alone: the first-order term of
the Taylor expansion of f then integrates to zero, which leaves an error in h²,
:math:`\tilde f = f + O(h^2)` (its coefficient is in :doc:`kernels`).

A gradient moves onto the kernel by integration by parts,

.. math::

   \widetilde{\nabla f}(\mathbf{x}) = \int_\Omega \nabla f(\mathbf{y})\,W(\mathbf{x} - \mathbf{y}, h)\,\mathrm{d}\mathbf{y}
     = \int_\Omega f(\mathbf{y})\,\nabla_{\mathbf{x}} W(\mathbf{x} - \mathbf{y}, h)\,\mathrm{d}\mathbf{y},

so only W needs differentiating, never f. The boundary term is dropped here: it is zero wherever the
support lies inside the domain, and not elsewhere, which is why boundaries need special treatment
(:ref:`theory-boundaries`).

.. figure:: figures/kernel_over_particles.png
   :width: 60%
   :align: center

   A kernel :math:`W_h` centred on one Particle of a 2D distribution: only the Particles under it,
   within its support, contribute to the sums at its centre. After [MZ2020-methodology]_.

From integrals to Particles
---------------------------

The medium is then cut into Particles. Particle j carries a constant mass :math:`m_j` and occupies the
volume :math:`V_j = m_j/\rho_j`, which takes the place of :math:`\mathrm{d}\mathbf{y}`: the integral
becomes a sum over the Particles within the support, the *neighbours*,

.. math::

   \int_\Omega f(\mathbf{y})\,W(\mathbf{x}_i - \mathbf{y}, h)\,\mathrm{d}\mathbf{y}
   \;\longrightarrow\;
   \langle f\rangle_i = \sum_j \frac{m_j}{\rho_j}\, f_j\, W_{ij}, \qquad
   W_{ij} = W(r_{ij}, h).

With f = ρ the density in the denominator cancels, and the sum becomes
:math:`\rho_i = \sum_j m_j W_{ij}`: the density follows from the masses and positions alone.

The sum, term by term
~~~~~~~~~~~~~~~~~~~~~

Each factor of the sum comes from one part of the integral:

.. list-table::
   :header-rows: 1
   :widths: 22 22 56

   * - In the integral
     - In the sum
     - Meaning
   * - :math:`\int_\Omega`
     - :math:`\sum_j`
     - the domain becomes the Particles; those outside the support add nothing
   * - :math:`\mathrm{d}\mathbf{y}`
     - :math:`m_j/\rho_j`
     - the volume Particle j stands for
   * - :math:`f(\mathbf{y})`
     - :math:`f_j`
     - the field, known only at the Particles
   * - :math:`W(\mathbf{x}_i - \mathbf{y}, h)`
     - :math:`W(r_{ij}, h)`
     - the weight, which falls with the distance to Particle i

.. only:: html

   The animation builds the sum for one Particle i among disordered ones. The kernel first selects the
   neighbours; their contributions are then added one by one, nearest first, with the weight of each
   on the kernel's curve (top right) and the running sum approaching the exact value (bottom right).

   .. raw:: html

      <figure class="align-center" style="margin: 0 0 24px">
        <video autoplay loop muted playsinline controls preload="auto" style="width: 100%"
               aria-label="Animation of the SPH sum: the contributions of the neighbours of Particle i are added one by one, nearest first">
          <source src="../_static/sph_summation.mp4" type="video/mp4">
          Your browser cannot play this video; the figure further down shows its last frame.
        </video>
      </figure>

The nearest Particles make most of the sum. In this example (2D, Wendland C2, h = 1.3Δx; its end state
is the :ref:`figure below <fig-sph-summation>`) the support holds 21 Particles. Particle i itself gives
31 % of the result, and the nine nearest, i included, give 98 %. The outer ones weigh little, which is
what lets a neighbour enter or leave the support as the Particles move without a jump in the sum.

Neighbours instead of elements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A mesh-based method also writes a field as a sum of values times local functions. What differs is
where the neighbours come from.

.. figure:: figures/mesh_vs_sph.*
   :alt: The same domain discretised by a triangular mesh and by SPH Particles
   :width: 100%
   :align: center

   The same domain discretised with a mesh (left) and with Particles (right). On the mesh, node i
   interacts with the nodes of the elements that share it. In SPH, Particle i interacts with every
   Particle inside its kernel support, here of radius 2h (κ = 2) and shaded by the value of W, with no
   connectivity to store.

* **On a mesh**, the shape functions :math:`N_j` are built on the elements. They sum to one everywhere
  and interpolate the nodal values, but they are only as good as the elements' shapes: a mesh that
  follows a strongly deforming material tangles, and one that stays fixed has to transport the
  material, and its interfaces, through the cells.
* **In SPH**, the neighbours are whichever Particles lie within the support at that moment, found
  again by a search as they move (:doc:`parallel`). The Particles carry the material, its history and
  its interfaces with them, which suits large deformations, fragmentation and the free surfaces of
  explosions.

The price is twofold. There are more neighbours: with h = ηΔx, Δx being the Particle spacing, the
support holds about :math:`2\kappa\eta` Particles in 1D, :math:`\pi(\kappa\eta)^2` in 2D and
:math:`\tfrac43\pi(\kappa\eta)^3` in 3D, itself included. That is 5, 18 and 58 for the cubic spline at
η = 1.2. And the sum does not interpolate: :math:`\langle f\rangle_i` is a smoothed value, in general
not :math:`f_i`.

What the sum costs in accuracy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two approximations have been made, each with its own error: the *smoothing*, of order h², and the
*summation*, which depends on how many Particles the support holds and how regularly they are arranged.
Expanding :math:`f_j` about :math:`\mathbf{x}_i` shows the second [Price2012]_:

.. math::

   \langle f\rangle_i = f_i \sum_j V_j W_{ij}
     + \nabla f_i\cdot\sum_j V_j\,(\mathbf{x}_j - \mathbf{x}_i)\,W_{ij} + O(h^2).

The integral makes the first sum one and the second zero. The Particles do so only approximately:
closely on a regular lattice, less well when they are disordered, and not at all where the support is
cut by a boundary (at a flat free surface the first sum is near one half). Refining Δx at a fixed η
reduces the smoothing error, but not the error due to disorder, which needs more neighbours, that is a
larger η (:ref:`kernel-choice`).

.. _fig-sph-summation:

.. figure:: figures/sph_summation.png
   :alt: The neighbours of Particle i coloured by contribution, their kernel weights, and the running sum
   :width: 100%
   :align: center

   The complete sum at Particle i, over the 21 Particles inside the support of radius 2h. Darker orange
   means a larger contribution. Right: the weight of each neighbour on the kernel's curve (top), and the
   running sum, nearest first, against the exact value (bottom).

In the figure the sum gives 1.214 for an exact 1.192, an error of 1.9 %, and the expansion tells where
it comes from:

.. list-table::
   :header-rows: 1
   :widths: 50 26 24

   * - Term
     - Value
     - Share of :math:`f_i`
   * - :math:`f_i\big(\sum_j V_j W_{ij} - 1\big)`, with :math:`\sum_j V_j W_{ij} = 1.023`
     - +0.0272
     - +2.3 %
   * - :math:`\nabla f_i\cdot\sum_j V_j(\mathbf{x}_j - \mathbf{x}_i)W_{ij}`
     - +0.0011
     - +0.1 %
   * - the rest, :math:`O(h^2)`
     - −0.0063
     - −0.5 %
   * - Total, :math:`\langle f\rangle_i - f_i`
     - +0.0221
     - +1.9 %

Most of it is the first term: the weights add up to 1.023 instead of one, because the Particles are
disordered. Dividing by that sum removes the term; this is the Shepard filter, which SPHIROS offers for
the initial density (:ref:`theory-density-initialiser`).

Three ways to write a gradient
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Differentiating the kernel in the sum gives the direct estimate

.. math::

   \nabla f_i \approx \sum_j V_j\, f_j\, \nabla W_{ij},

which is not even zero for a constant field, because :math:`\sum_j V_j\nabla W_{ij}` vanishes only on
a symmetric arrangement. Two rewritings each repair one property [Monaghan1992]_.

*The difference form* subtracts :math:`f_i` times that sum:

.. math::

   \nabla f_i \approx \sum_j V_j\,(f_j - f_i)\,\nabla W_{ij}.

It is exactly zero for a constant field, whatever the arrangement. Applied to the velocity it gives
:math:`(\nabla\cdot\mathbf{v})_i \approx -\sum_j V_j\,\mathbf{v}_{ij}\cdot\nabla W_{ij}`, so a uniform
motion leaves the density unchanged: this is the form of the continuity equation.

*The symmetric form* starts from :math:`\nabla p/\rho = \nabla(p/\rho) + (p/\rho^2)\nabla\rho` and
applies the direct estimate to both gradients:

.. math::

   \left(\frac{\nabla p}{\rho}\right)_i \approx \sum_j m_j\left(\frac{p_i}{\rho_i^2} + \frac{p_j}{\rho_j^2}\right)\nabla W_{ij}.

The bracket is the same seen from i or from j, while :math:`\nabla W_{ij} = -\nabla W_{ji}`. The forces
of a pair are therefore equal and opposite, and total momentum is conserved to round-off: this is the
form of the momentum equation. It is not zero for a constant pressure on disordered Particles.

No form has both properties, so SPH uses each where its property matters:

.. list-table::
   :header-rows: 1
   :widths: 22 26 26 26

   * - Form
     - Zero for a constant field
     - Equal and opposite pairs
     - Used for
   * - Direct
     - no
     - no
     - neither equation
   * - Difference
     - yes
     - no
     - continuity
   * - Symmetric
     - no
     - yes
     - momentum

The choice is not free either: the continuity equation fixes the momentum equation that conserves
energy with it. SPHIROS does not pair them by hand; both come out of the variational derivation below,
with the corrections a varying smoothing length needs.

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
Euler–Lagrange equations then turn every Particle's dependence on its neighbours' positions into a
force:

.. math::

   m_i\frac{\mathrm{d}\mathbf{v}_i}{\mathrm{d}t}
     = -\sum_j m_j\,\frac{p_j}{\rho_j^2}\,\frac{\partial\rho_j}{\partial\mathbf{x}_i}.

Only :math:`\partial\rho_j/\partial\mathbf{x}_i` depends on the density estimate. Since h depends on
ρ, it carries the factor :math:`1/\Omega_j`, where Ω gathers the :math:`\partial W/\partial h` terms.
For the mass-weighted estimate, Particle i enters its own density through every neighbour, and each
neighbour's density through itself; the two contributions give

.. math::

   \frac{\mathrm{d}\mathbf{v}_i}{\mathrm{d}t} = -\sum_j m_j\left[
     \frac{p_i}{\Omega_i\rho_i^2}\nabla W_{ij}(h_i) + \frac{p_j}{\Omega_j\rho_j^2}\nabla W_{ij}(h_j)\right],

which is the symmetric form above, now with each side's own h and Ω.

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
