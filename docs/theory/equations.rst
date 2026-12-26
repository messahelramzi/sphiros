Governing equations and their discretisation
============================================

The Euler equations
-------------------

SPHiros solves the compressible Euler equations in Lagrangian form,

.. math::

   \frac{\mathrm{d}\rho}{\mathrm{d}t} = -\rho\,\nabla\cdot\mathbf{v}, \qquad
   \frac{\mathrm{d}\mathbf{v}}{\mathrm{d}t} = \frac{1}{\rho}\nabla\cdot\boldsymbol{\sigma}, \qquad
   \frac{\mathrm{d}u}{\mathrm{d}t} = \frac{1}{\rho}\,\boldsymbol{\sigma}:\nabla\mathbf{v}, \qquad
   \frac{\mathrm{d}\mathbf{x}}{\mathrm{d}t} = \mathbf{v},

with the stress :math:`\boldsymbol{\sigma} = -p\mathbf{I} + \mathbf{s}`, the pressure from each
Part's equation of state, :math:`p = p(\rho, u)`, and the deviatoric stress :math:`\mathbf{s}` from
its material model (zero for ``Inviscid``, the only model today). The state is always density and
internal energy; the pressure is derived.

Equations of state
------------------

``IdealGas``
   :math:`p = \max\big((\gamma - 1)\rho u,\ p_\text{cutoff}\big)`, :math:`c = \sqrt{\gamma p/\rho}`.

``StiffenedGas``
   :math:`p = \max\big((\gamma - 1)\rho u - \gamma p_\infty,\ p_\text{cutoff}\big)`,
   :math:`c = \sqrt{\gamma (p + p_\infty)/\rho}`. Water is modelled with γ = 4.4,
   :math:`p_\infty` = 6e8 Pa (or γ = 7.15, :math:`p_\infty` = 3309 in scaled units).

Each EOS also inverts itself, :math:`u(\rho, p)`, for the density initialiser.

Smoothing length
----------------

The smoothing length follows the density algebraically,

.. math::

   h_i = \eta\left(\frac{m_i}{\rho_i}\right)^{1/D},

with η = 1.2 by default (:confval:`solver.kernel.eta`). There is no iteration between h and ρ: ρ is
evolved by the continuity equation and h follows it.

The grad-h correction Ω
-----------------------

Since h depends on ρ, the kernel gradients pick up a correction factor

.. math::

   \Omega_i = 1 - \frac{\partial h_i}{\partial \rho_i}\sum_j m_*\,\frac{\partial W_{ij}(h_i)}{\partial h},
   \qquad \frac{\partial h_i}{\partial \rho_i} = -\frac{h_i}{D\rho_i},

with :math:`m_* = m_i` for the ``number_density`` discretisation (:math:`m_j` for the others). The
sum runs over every neighbour, the Particle itself included.

Density
-------

The density evolves by the discretised continuity equation (``number_density``):

.. math::

   \frac{\mathrm{d}\rho_i}{\mathrm{d}t} = \frac{m_i}{\Omega_i}\sum_j \mathbf{v}_{ij}\cdot\nabla W_{ij}(h_i)
   \;+\; \text{density diffusion}.

The ``mass`` and ``volume`` discretisations are the matched forms; the parser knows them, the solver
does not run them yet.

Momentum and energy
-------------------

.. math::

   \frac{\mathrm{d}\mathbf{v}_i}{\mathrm{d}t} = \frac{1}{m_i}\sum_j\left[
     \frac{\boldsymbol{\sigma}_i V_i^2}{\Omega_i}\nabla W_{ij}(h_i)
   + \frac{\boldsymbol{\sigma}_j V_j^2}{\Omega_j}\nabla W_{ij}(h_j)\right]
   + \text{viscosity},

which for an inviscid fluid is
:math:`-\frac{1}{m_i}\sum_j\big[p_i V_i^2/\Omega_i\,\nabla W_{ij}(h_i) + p_j V_j^2/\Omega_j\,\nabla W_{ij}(h_j)\big]`.
The pair terms are antisymmetric, so total momentum is conserved exactly. The internal energy
follows the compression work, taken from the continuity rate before diffusion:

.. math::

   \frac{\mathrm{d}u_i}{\mathrm{d}t} = \frac{p_i}{\rho_i^2}\left(\frac{\mathrm{d}\rho_i}{\mathrm{d}t}\right)_\text{continuity}
   + \frac{1}{\rho_i}\,\mathbf{s}_i:\mathbf{D}_i + \text{viscous heating and conduction}.

The dissipation terms are in :doc:`dissipation`.

Several Parts
-------------

Particles of different Parts interact through the same pair terms; each side uses its own Part's
EOS values. Only the artificial conductivity can be switched off between Parts
(:confval:`solver.dissipation.conductivity_across_parts`): on the water–air cases it lowers every
error (:doc:`../validation/one_d`).

.. _theory-density-initialiser:

Density initialiser
-------------------

A lattice gives each Particle the density of its region, which is not the kernel sum of its
neighbours' masses: at a density jump the two disagree. The optional density initialiser
(:confval:`solver.initial_density`) makes them consistent before the first step:

1. For each Particle, solve for h by Newton iteration
   :math:`\eta^D m_i/h^D = \sum_j m_j W(r_{ij}, h)`, then set :math:`\rho_i = m_i(\eta/h_i)^D`.
   The neighbour search is rebuilt at every iteration; the loop stops at the relative tolerance or
   fails after ``max_iterations``.
2. Optionally apply the Shepard filter,
   :math:`\rho_i \leftarrow \rho_i/\sum_j V_j W_{ij}`.
3. Keep the initial pressure: :math:`u_i` is recomputed from the EOS at the new density.

The sums run over all neighbours, whatever their Part. On the 1D validation cases it does not
improve the results (it smears the mass jump at the contact).
