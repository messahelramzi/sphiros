Theory manual
=============

How SPH turns a continuum into Particles (:doc:`sph`), the equations SPHIROS solves and how it
discretises them. SPHIROS is an explicit, fully compressible
SPH code with a variable smoothing length and the grad-h correction, with Price/Zisis artificial
dissipation and an energy-conserving viscosity (:ref:`theory-viscosity`).

**Notation.** Particle i has mass :math:`m_i`, position :math:`\mathbf{x}_i`, velocity
:math:`\mathbf{v}_i`, density :math:`\rho_i`, specific internal energy :math:`e_{\text{int},i}` and
smoothing length :math:`h_i`; its EOS gives the pressure :math:`p_i` and the sound speed :math:`c_i`.
Differences are :math:`\mathbf{x}_{ij} = \mathbf{x}_i - \mathbf{x}_j`,
:math:`r_{ij} = |\mathbf{x}_{ij}|`, :math:`\hat{\mathbf{r}} = \mathbf{x}_{ij}/r_{ij}` and
:math:`\mathbf{v}_{ij} = \mathbf{v}_i - \mathbf{v}_j`; :math:`V_j = m_j/\rho_j` is a Particle's volume
and :math:`\nabla W_{ij}(h) = \nabla_i W(r_{ij}, h)`. D is the dimension.

.. toctree::
   :maxdepth: 2

   sph
   equations
   kernels
   dissipation
   time_integration
   parallel
