Artificial dissipation
======================

Shocks need dissipation. SPHIROS uses the Price/Zisis form: artificial
viscosity on the momentum, artificial conductivity on the energy and artificial diffusion on the
density, all driven by a signal velocity and switched on only between approaching Particles.

The variational equations (:doc:`sph`) are reversible; across a shock, kinetic energy must become
heat. Weakly compressible codes add Monaghan's artificial viscosity [Monaghan1983]_, a pressure-like
term that acts in compression, like the von Neumann–Richtmyer viscosity of grid codes. SPHIROS
follows instead the generic form of Monaghan and Price [Monaghan1997]_ [Price2008]_ [Price2012]_: for
each conserved quantity, a diffusion of its difference across the pair, scaled by a signal velocity,
with the structure of an approximate Riemann solver. The heating term restores the total energy that
the viscosity removes from the kinetic energy.

The density term is the reference Fortran code's addition for interfaces between materials
[MZ2020-methodology]_: without it, a shock reaching a material interface leaves spurious pressure
spikes, because the continuity equation assumes the density is differentiable there. Diffusing the
density itself would smear a jump that is physical, so the term diffuses the **pressure** difference,
divided by a signal velocity to keep the units of a density rate. It vanishes at a contact in
pressure equilibrium.

For a pair with :math:`v_r = \mathbf{v}_{ij}\cdot\hat{\mathbf{r}}`, :math:`\bar\rho = (\rho_i + \rho_j)/2`
and :math:`\hat F = \hat{\mathbf{r}}\cdot\tfrac12\big(\nabla W_{ij}(h_i) + \nabla W_{ij}(h_j)\big)`,
the signal velocities are

.. math::

   v_{\text{sig},k} = \sqrt{c_i^2 + \beta_k v_r^2} + \sqrt{c_j^2 + \beta_k v_r^2} - v_r,
   \qquad k \in \{\rho, v, e_\text{int}\}.

For approaching pairs (:math:`\mathbf{v}_{ij}\cdot\mathbf{x}_{ij} < 0`):

.. math::

   \Delta\frac{\mathrm{d}\rho_i}{\mathrm{d}t} &= \sum_j \frac{m_j}{\bar\rho}\,
       \alpha_\rho\frac{p_i - p_j}{v_{\text{sig},\rho}}\,\hat F,\\
   \Delta\frac{\mathrm{d}\mathbf{v}_i}{\mathrm{d}t} &= \sum_j \frac{m_j}{\bar\rho}\,
       \alpha_v v_{\text{sig},v}\, v_r\hat{\mathbf{r}}\,\hat F,\\
   \Delta\frac{\mathrm{d}e_{\text{int},i}}{\mathrm{d}t} &= -\sum_j \frac{m_j}{\bar\rho}\Big(
       \tfrac12\alpha_v v_{\text{sig},v} v_r^2 - \chi_{ij}\,\alpha_{e_\text{int}} v_{\text{sig},e_\text{int}}(e_{\text{int},i} - e_{\text{int},j})\Big)\hat F,

where :math:`\chi_{ij}` is 1, or 0 for Particles of different Parts when
:confval:`solver.dissipation.conductivity_across_parts` is ``false``.

The density diffusion is driven by the pressure difference, not the density difference, so it
vanishes at a contact in pressure equilibrium. The defaults are α\ :sub:`ρ` = 0.5,
β\ :sub:`ρ` = 1, α\ :sub:`v` = 1, β\ :sub:`v` = 2, α\ :sub:`eint` = 0.5, β\ :sub:`eint` = 1
(:confval:`solver.dissipation`).

.. _theory-viscosity:

The viscosity's direction
-------------------------

The momentum term above acts along the line between the Particles, :math:`v_r\hat{\mathbf{r}}`
(``viscosity: radial``, the default). ``viscosity: full`` uses the full relative velocity
:math:`\mathbf{v}_{ij}` instead. In 1D the two are the same.

In 2D and 3D they differ in energy. Every pair term is antisymmetric, so momentum is conserved
either way. The work the viscosity does on the kinetic energy is
:math:`\tfrac12\sum_{ij} c_{ij} v_r^2` for the radial form, and the heating term returns exactly
that, :math:`\tfrac12\alpha_v v_\text{sig} v_r^2`: total energy is conserved. With the full
:math:`\mathbf{v}_{ij}` the work is :math:`\tfrac12\sum_{ij} c_{ij}|\mathbf{v}_{ij}|^2`, and its
shear part leaves the system unheated. On the 2D Sedov–Taylor blast the full form lost 16–24 % of
the energy by the end, more at higher resolution and independently of the time step, and the shock
lagged (its radius goes as :math:`E^{1/4}`). Hence the radial default (:doc:`../validation/two_d`).

The radial form does not damp shear, so in a planar flow transverse round-off is free to grow at a
contact: on planar Sod in 2D, :math:`\max|v_y|/\max|v_x|` reaches 6e-3 at the finest resolution,
without effect on the errors.

The time-step bound
-------------------

Pass B also finds, for each Particle, :math:`v_{\text{sig},i} = \max_j v_{\text{sig},v}` over its
pairs (itself included, so :math:`2c_i` at rest), and the minimum of :math:`h_i/v_{\text{sig},i}`
over all Particles bounds the time step (:doc:`time_integration`).
