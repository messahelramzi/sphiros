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

Density and momentum: the three discretisations
-----------------------------------------------

The :confval:`solver.discretisation` selects a matched set: the mass factor of Ω, the continuity
equation and the momentum equation. Below, :math:`\nabla W_i = \nabla W_{ij}(h_i)`,
:math:`\nabla W_j = \nabla W_{ij}(h_j)`, :math:`V_j = m_j/\rho_j`, and the momentum is written for an
inviscid fluid (σ = −pI). Density diffusion and viscosity are added to each in the same way
(:doc:`dissipation`).

``number_density`` (the default), with :math:`m_* = m_i`:

.. math::

   \frac{\mathrm{d}\rho_i}{\mathrm{d}t} = \frac{m_i}{\Omega_i}\sum_j \mathbf{v}_{ij}\cdot\nabla W_i,
   \qquad
   \frac{\mathrm{d}\mathbf{v}_i}{\mathrm{d}t} = -\frac{1}{m_i}\sum_j\left[
     \frac{p_i V_i^2}{\Omega_i}\nabla W_i + \frac{p_j V_j^2}{\Omega_j}\nabla W_j\right].

For a general material the momentum has σ in place of −p:
:math:`\frac{1}{m_i}\sum_j\big[\boldsymbol{\sigma}_i V_i^2/\Omega_i\,\nabla W_i + \boldsymbol{\sigma}_j V_j^2/\Omega_j\,\nabla W_j\big]`.

``mass``, with :math:`m_* = m_j`:

.. math::

   \frac{\mathrm{d}\rho_i}{\mathrm{d}t} = \frac{1}{\Omega_i}\sum_j m_j\,\mathbf{v}_{ij}\cdot\nabla W_i,
   \qquad
   \frac{\mathrm{d}\mathbf{v}_i}{\mathrm{d}t} = -\sum_j m_j\left[
     \frac{p_i}{\Omega_i\rho_i^2}\nabla W_i + \frac{p_j}{\Omega_j\rho_j^2}\nabla W_j\right].

``volume``, with :math:`m_* = m_j`:

.. math::

   \frac{\mathrm{d}\rho_i}{\mathrm{d}t} = \frac{\rho_i}{\Omega_i}\sum_j V_j\,\mathbf{v}_{ij}\cdot\nabla W_i,
   \qquad
   \frac{\mathrm{d}\mathbf{v}_i}{\mathrm{d}t} = -\frac{1}{\rho_i}\sum_j V_j\left[
     \frac{p_i}{\Omega_i}\nabla W_i + \frac{p_j}{\Omega_j}\nabla W_j\right].

With one mass for every Particle, ``mass`` and ``number_density`` are the same equations; the three
differ where the masses differ, which (masses being constant per Part) is across Parts. In each, the
pair terms are antisymmetric, so total momentum is conserved exactly, and the energy equation below
matches the continuity equation, so total energy is conserved too.

Energy
------

The internal energy follows the compression work, taken from the continuity rate before diffusion
(in every discretisation):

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
   :math:`\eta^D m_i/h^D = \sum_j m_* W(r_{ij}, h)`, then set :math:`\rho_i = m_i(\eta/h_i)^D`.
   :math:`m_*` is the discretisation's mass factor, as in Ω: with ``number_density`` the sum is
   :math:`m_i` times the number density, with ``mass`` and ``volume`` the summation density.
   The neighbour search is rebuilt at every iteration; the loop stops at the relative tolerance or
   fails after ``max_iterations``.
2. Optionally apply the Shepard filter,
   :math:`\rho_i \leftarrow \rho_i/\sum_j V_j W_{ij}`.
3. Keep the initial pressure: :math:`u_i` is recomputed from the EOS at the new density.

The sums run over all neighbours, whatever their Part. On the 1D validation cases it does not
improve the results (it smears the mass jump at the contact).
