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
its material model: zero for ``Inviscid`` (the Euler equations) and the viscous stress for
``Newtonian`` (the Navier–Stokes equations, :ref:`theory-viscous-stress`). The state is always density
and internal energy; the pressure is derived.

Equations of state
------------------

``IdealGas``
   :math:`p = \max\big((\gamma - 1)\rho u,\ p_\text{cutoff}\big)`, :math:`c = \sqrt{\gamma p/\rho}`.

``StiffenedGas``
   :math:`p = \max\big((\gamma - 1)\rho u - \gamma p_\infty,\ p_\text{cutoff}\big)`,
   :math:`c = \sqrt{\gamma (p + p_\infty)/\rho}`. Water is modelled with γ = 4.4,
   :math:`p_\infty` = 6e8 Pa (or γ = 7.15, :math:`p_\infty` = 3309 in scaled units).

``Tait``
   :math:`p = \max\big(B((\rho/\rho_0)^\gamma - 1) + A,\ p_\text{cutoff}\big)`,
   :math:`c = \sqrt{\gamma B (\rho/\rho_0)^\gamma/\rho}`, the sound speed of the unclamped pressure.
   Barotropic. The reference code's water, in g, cm, s: :math:`\rho_0` = 1, B = 3.31e9 dyn/cm²,
   γ = 7.15, A = 1e6 dyn/cm², :math:`p_\text{cutoff}` = 220.2726 dyn/cm².

``JWL``
   With the relative volume :math:`V = \rho_0/\rho`,

   .. math::

      p = F\,\big(g(V) + \omega\rho u\big), \qquad
      g(V) = A\Big(1 - \frac{\omega}{R_1 V}\Big)e^{-R_1 V} + B\Big(1 - \frac{\omega}{R_2 V}\Big)e^{-R_2 V},

   and the sound speed from :math:`c^2 = \partial p/\partial\rho|_u + (p/\rho^2)\,\partial p/\partial u|_\rho`,

   .. math::

      c^2 = F\Big(\omega u - \frac{V}{\rho}\,g'(V)\Big) + F'\big(g + \omega\rho u\big)
            + F^2\,\frac{\omega\,(g + \omega\rho u)}{\rho},

   clamped at 0. F is the burn fraction (:confval:`eos[].v_cj`), 1 by default. The reference code's
   sets: TNT in g, cm, s, :math:`\rho_0` = 1.63, A = 5.484e12, B = 9.375e10 dyn/cm², :math:`R_1` =
   4.94, :math:`R_2` = 1.21, ω = 0.28; an explosive in g, cm, µs, :math:`\rho_0` = 1.7, A = 5.4094,
   B = 0.093726 Mbar, :math:`R_1` = 4.5, :math:`R_2` = 1.1, ω = 0.35.

``JWLIsentropic``
   The JWL isentrope through the Chapman–Jouguet state,
   :math:`p = F\,p_s(V)`, :math:`p_s = A e^{-R_1 V} + B e^{-R_2 V} + C V^{-(1+\omega)}`, and
   :math:`c^2 = F\,\mathrm{d}p_s/\mathrm{d}\rho + F' p_s` with
   :math:`\mathrm{d}p_s/\mathrm{d}\rho = (V/\rho)\big(A R_1 e^{-R_1 V} + B R_2 e^{-R_2 V} + C(1+\omega)V^{-(2+\omega)}\big)`.
   Barotropic. The reference code's PBX 9501 in g, cm, µs: :math:`\rho_0` = 1.84, A = 8.545,
   B = 0.20493, C = 0.00754 Mbar, :math:`R_1` = 4.6, :math:`R_2` = 1.35, ω = 0.25,
   :math:`V_\text{CJ}` = 0.7403311.

``MieGruneisen``
   With :math:`\mu = \rho/\rho_0 - 1`, :math:`p = f(\mu) + (\gamma_0 + a\mu)\rho_0 u`, where

   .. math::

      f(\mu) = \begin{cases}
        \dfrac{\rho_0 c_0^2\,\mu\,\big(1 + (1 - \gamma_0/2)\mu - (a/2)\mu^2\big)}
               {\big(1 - (S_1 - 1)\mu - S_2\frac{\mu^2}{1+\mu} - S_3\frac{\mu^3}{(1+\mu)^2}\big)^2} & \mu > 0
               \text{ (compression)},\\
        \rho_0 c_0^2\,\mu & \mu \le 0 \text{ (tension)},
      \end{cases}

   and :math:`c^2 = \big(f'(\mu) + a\rho_0 u\big)/\rho_0 + p(\gamma_0 + a\mu)\rho_0/\rho^2`, clamped at 0.
   Both branches meet at μ = 0 with f = 0 and :math:`f' = \rho_0 c_0^2`, so p and c are continuous.
   The reference code's water in g, cm, µs: :math:`\rho_0` = 1, :math:`c_0` = 0.1484 cm/µs,
   :math:`\gamma_0` = 0.11, :math:`S_1` = 1.979, a = 3.

The burn fraction
   ``JWL`` and ``JWLIsentropic`` scale their pressure by LS-DYNA's
   :math:`F = \min\big(\max\big((1 - V)/(1 - V_\text{CJ}),\ 0\big),\ 1\big)`, with
   :math:`F' = \mathrm{d}F/\mathrm{d}\rho = V/(\rho(1 - V_\text{CJ}))` where F is not clamped and 0 where
   it is. It follows the current density: there is no burn history, so an explosive that expands
   back past :math:`\rho_0` loses its pressure. Without :confval:`eos[].v_cj`, F = 1.

Each EOS also inverts itself, :math:`u(\rho, p)`, for the density initialiser. Where p does not
depend on u (``Tait``, ``JWLIsentropic``, a ``JWL`` with F = 0), the initialiser keeps the given u,
and the pressure follows the summed density.

The sound speeds are checked in the unit tests against the thermodynamic identity, by finite
differences in C++ and by complex-step derivatives in an independent Python model
(``tests/validation/eos_models.py``).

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

.. _theory-viscous-stress:

The viscous stress
------------------

A ``Newtonian`` Part of dynamic viscosity μ (:confval:`material_models`) has the deviatoric stress

.. math::

   \boldsymbol{\tau} = 2\mu\left(\mathbf{D} - \tfrac13\operatorname{tr}(\mathbf{D})\,\mathbf{I}\right),
   \qquad \mathbf{D} = \tfrac12\left(\nabla\mathbf{v} + \nabla\mathbf{v}^\mathsf{T}\right),

so :math:`\boldsymbol{\sigma} = -p\mathbf{I} + \boldsymbol{\tau}`, with no bulk viscosity (Stokes's
hypothesis). The ⅓ holds in 1D and 2D too: SPHiros's 1D and 2D are planar 3D flows. The stress is
instantaneous: nothing is evolved.

**The velocity gradient** is estimated in pass A with the weights of each discretisation's continuity
equation, so that :math:`\operatorname{tr}\nabla\mathbf{v}_i = -(\mathrm{d}\rho_i/\mathrm{d}t)/\rho_i`
exactly:

.. math::

   \nabla\mathbf{v}_i = -\frac{V_i}{\Omega_i}\sum_j \mathbf{v}_{ij}\otimes\nabla W_i \;(\texttt{number\_density}),\quad
   -\frac{1}{\rho_i\Omega_i}\sum_j m_j\,\mathbf{v}_{ij}\otimes\nabla W_i \;(\texttt{mass}),\quad
   -\frac{1}{\Omega_i}\sum_j V_j\,\mathbf{v}_{ij}\otimes\nabla W_i \;(\texttt{volume}).

Halo point 2 carries ∇v to the ghosts (a mirror ghost's is reflected), and stage 7 computes τ on
owned and ghost Particles alike. Pass B adds τ to each discretisation's momentum equation with the
weights of its pressure term (σ in place of −p above), and the energy equation gains the heating

.. math::

   \left(\frac{\mathrm{d}u_i}{\mathrm{d}t}\right)_\text{viscous} = \frac{1}{\rho_i}\,\boldsymbol{\tau}_i:\nabla\mathbf{v}_i .

With the matched estimators the kinetic energy pass B removes is exactly this heating, so total energy
is conserved to round-off (``tests/spatial_solvers/rates.cpp``). An inviscid run compiles none of it:
the ∇v and stress terms are a separate instantiation of the passes, chosen once per evaluation, so the
Euler rates are unchanged bit for bit. The time step gains the viscous bound
(:doc:`time_integration`).

The stress is built from the SPH ∇v, which does not see a lattice-scale zig-zag. A small artificial
viscosity damps that mode (the validation cases use :math:`\alpha_v = 0.1`,
:doc:`../validation/viscous`).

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
