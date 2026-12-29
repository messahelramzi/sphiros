Governing equations and their discretisation
============================================

The Euler equations
-------------------

SPHIROS solves the compressible Euler equations in Lagrangian form,

.. math::

   \frac{\mathrm{d}\rho}{\mathrm{d}t} = -\rho\,\nabla\cdot\mathbf{v}, \qquad
   \frac{\mathrm{d}\mathbf{v}}{\mathrm{d}t} = \frac{1}{\rho}\nabla\cdot\boldsymbol{\sigma}, \qquad
   \frac{\mathrm{d}e_\text{int}}{\mathrm{d}t} = \frac{1}{\rho}\,\boldsymbol{\sigma}:\nabla\mathbf{v}, \qquad
   \frac{\mathrm{d}\mathbf{x}}{\mathrm{d}t} = \mathbf{v},

with the stress :math:`\boldsymbol{\sigma} = -p\mathbf{I} + \mathbf{s}`, the pressure from each Part's
equation of state, :math:`p = p(\rho, e_\text{int})`, and the deviatoric stress :math:`\mathbf{s}` from
its material model: zero for ``Inviscid`` (the Euler equations) and the viscous stress for ``Newtonian``
(the Navier–Stokes equations, :ref:`theory-viscous-stress`). The state is always density and internal
energy; the pressure is derived.

Equations of state
------------------

``IdealGas`` :math:`p = \max\big((\gamma - 1)\rho e_\text{int},\ p_\text{cutoff}\big)`,
:math:`c = \sqrt{\gamma p/\rho}`.

``StiffenedGas``
   :math:`p = \max\big((\gamma - 1)\rho e_\text{int} - \gamma p_\infty,\ p_\text{cutoff}\big)`,
   :math:`c = \sqrt{\gamma (p + p_\infty)/\rho}`. Water is modelled with γ = 4.4,
   :math:`p_\infty` = 6e8 Pa (or γ = 7.15, :math:`p_\infty` = 3309 in scaled units).

``Tait``
   :math:`p = \max\big(B((\rho/\rho_0)^\gamma - 1) + A,\ p_\text{cutoff}\big)`,
   :math:`c = \sqrt{\gamma B (\rho/\rho_0)^\gamma/\rho}`, the sound speed of the unclamped pressure.
   Barotropic. The reference Fortran code's water, in g, cm, s: :math:`\rho_0` = 1, B = 3.31e9 dyn/cm²,
   γ = 7.15, A = 1e6 dyn/cm², :math:`p_\text{cutoff}` = 220.2726 dyn/cm².

``JWL``
   With the relative volume :math:`V = \rho_0/\rho`,

   .. math::

      p = F\,\big(g(V) + \omega\rho e_\text{int}\big), \qquad
      g(V) = A\Big(1 - \frac{\omega}{R_1 V}\Big)e^{-R_1 V} + B\Big(1 - \frac{\omega}{R_2 V}\Big)e^{-R_2 V},

   and the sound speed from
   :math:`c^2 = \partial p/\partial\rho|_{e_\text{int}} + (p/\rho^2)\,\partial p/\partial e_\text{int}|_\rho`,

   .. math::

      c^2 = F\Big(\omega e_\text{int} - \frac{V}{\rho}\,g'(V)\Big) + F'\big(g + \omega\rho e_\text{int}\big)
            + F^2\,\frac{\omega\,(g + \omega\rho e_\text{int})}{\rho},

   clamped at 0. F is the burn fraction (:confval:`eos[].v_cj`), 1 by default. The reference Fortran code's
   sets: TNT in g, cm, s, :math:`\rho_0` = 1.63, A = 5.484e12, B = 9.375e10 dyn/cm², :math:`R_1` =
   4.94, :math:`R_2` = 1.21, ω = 0.28; an explosive in g, cm, µs, :math:`\rho_0` = 1.7, A = 5.4094,
   B = 0.093726 Mbar, :math:`R_1` = 4.5, :math:`R_2` = 1.1, ω = 0.35.

``JWLIsentropic``
   The JWL isentrope through the Chapman–Jouguet state,
   :math:`p = F\,p_s(V)`, :math:`p_s = A e^{-R_1 V} + B e^{-R_2 V} + C V^{-(1+\omega)}`, and
   :math:`c^2 = F\,\mathrm{d}p_s/\mathrm{d}\rho + F' p_s` with
   :math:`\mathrm{d}p_s/\mathrm{d}\rho = (V/\rho)\big(A R_1 e^{-R_1 V} + B R_2 e^{-R_2 V} + C(1+\omega)V^{-(2+\omega)}\big)`.
   Barotropic. The reference Fortran code's PBX 9501 in g, cm, µs: :math:`\rho_0` = 1.84, A = 8.545,
   B = 0.20493, C = 0.00754 Mbar, :math:`R_1` = 4.6, :math:`R_2` = 1.35, ω = 0.25,
   :math:`V_\text{CJ}` = 0.7403311.

``MieGruneisen``
   With :math:`\mu = \rho/\rho_0 - 1`, :math:`p = f(\mu) + (\gamma_0 + a\mu)\rho_0 e_\text{int}`, where

   .. math::

      f(\mu) = \begin{cases}
        \dfrac{\rho_0 c_0^2\,\mu\,\big(1 + (1 - \gamma_0/2)\mu - (a/2)\mu^2\big)}
               {\big(1 - (S_1 - 1)\mu - S_2\frac{\mu^2}{1+\mu} - S_3\frac{\mu^3}{(1+\mu)^2}\big)^2} & \mu > 0
               \text{ (compression)},\\
        \rho_0 c_0^2\,\mu & \mu \le 0 \text{ (tension)},
      \end{cases}

   and :math:`c^2 = \big(f'(\mu) + a\rho_0 e_\text{int}\big)/\rho_0 + p(\gamma_0 + a\mu)\rho_0/\rho^2`,
   clamped at 0. Both branches meet at μ = 0 with f = 0 and :math:`f' = \rho_0 c_0^2`, so p and c are
   continuous. The reference Fortran code's water in g, cm, µs: :math:`\rho_0` = 1, :math:`c_0` = 0.1484
   cm/µs, :math:`\gamma_0` = 0.11, :math:`S_1` = 1.979, a = 3.

``WaterPhaseChange``
   Water as compressed liquid, liquid–vapour mixture at saturation, or vapour, in SI units: the
   homogeneous equilibrium model (HEM) of Saurel et al. [Saurel1999]_ for water, as formulated by
   Messahel et al. [Messahel2018]_. In the mixture the two phases share one velocity, one pressure
   and one temperature, the saturation ones: :math:`p = p_\text{sat}(T)`, and the mixture's density
   and energy are averages of the saturated liquid's and vapour's. The saturation curves are the
   Oldenbourg polynomials [Schmidt1989]_; with :math:`\theta = 1 - T/T_c`,

   .. math::

      \ln\frac{p_\text{sat}}{p_c} = \frac{T_c}{T}\sum_{i=1}^6 a_i\theta^{m_i}, \qquad
      \frac{\rho_l}{\rho_c} = 1 + \sum_{i=1}^6 b_i\theta^{n_i}, \qquad
      \ln\frac{\rho_v}{\rho_c} = \sum_{i=1}^6 c_i\theta^{k_i},

   with m = (1, 1.5, 3, 3.5, 4, 7.5), n = (1, 2, 5, 16, 43, 110)/3, k = (2, 4, 8, 18, 37, 71)/6 and
   the coefficients of :confval:`eos[].psat_a1` and the keys after it. They give
   :math:`p_\text{sat}` = 101 417 Pa, :math:`\rho_l` = 958.35 and :math:`\rho_v` = 0.5980 kg/m³ at
   373.15 K (IAPWS: 101 418 Pa, 958.35, 0.5976). The void fraction and the vapour's mass fraction are

   .. math::

      \alpha = \min\Big(\max\Big(\frac{\rho - \rho_l}{\rho_v - \rho_l},\ 0\Big),\ 1\Big), \qquad
      y = \min(\alpha\rho_v/\rho,\ 1),

   and the temperature solves the energy balance

   .. math::

      e_\text{int} = (1 - y)\,e_l(T) + y\,e_v(T), \qquad e_l = C_l(T - T_0) + e_{l0}, \qquad
      e_v = C_v(T - T_0) + e_{l0} + L_v,

   with a fixed count of evaluations. In a pure phase the balance is linear in T: T is the liquid's
   :math:`T_0 + (e_\text{int} - e_{l0})/C_l` or the vapour's
   :math:`T_0 + (e_\text{int} - e_{l0} - L_v)/C_v`, taken when the state is that phase there (the
   balance increases with T, so that root is the only one). In a mixture the balance is smooth and
   convex up to the phase boundary at ρ, :math:`T_k` with :math:`\rho_v(T_k) = \rho` below
   :math:`\rho_c` or :math:`\rho_l(T_k) = \rho` above, and has a kink there; 8 Newton iterations on
   :math:`\ln\rho_\text{sat}(T) = \ln\rho` find :math:`T_k`, then 8 on the balance from just below it
   converge without crossing the kink (a Newton started across it can cycle). They reach round-off over
   278–565 K in every phase; near the critical point the balance has two roots, so the model is
   documented for 278–565 K. Then, by phase,

   .. math::

      p = \begin{cases}
        K_0\big((\rho/\rho_l)^{\gamma_l} - 1\big) + p_\text{sat} & \alpha = 0 \text{ (liquid)},\\
        p_\text{sat}(T) & 0 < \alpha < 1 \text{ (mixture)},\\
        (\gamma_v - 1)\rho C_v T & \alpha = 1 \text{ (vapour)}.
      \end{cases}

   In the liquid :math:`c^2 = \gamma_l\tilde p/\rho + p/(\rho^2 C_l)\,\big(p_\text{sat}' -
   \gamma_l\tilde p\,\rho_l'/\rho_l\big)` with :math:`\tilde p = K_0(\rho/\rho_l)^{\gamma_l}` and the
   derivatives along T: the thermodynamic sound speed. In the vapour :math:`c^2 = \gamma_v p/\rho`. In
   the mixture, Wood's (or Wallis's [Wallis1969]_) formula :math:`1/(\rho c^2) = \alpha/(\rho_v c_v^2) + (1 - \alpha)/(\rho_l c_l^2)`
   with each phase's :math:`c^2` at its saturation state. Wood's c is above the mixture's
   thermodynamic one (the homogeneous equilibrium sound speed: at α = 0.01, 20 times lower at 550 K
   and nearly 400 times at 300 K), which sets the waves; the code takes Wood's for the dissipation and the time step.

   The pressure is continuous from the liquid into the mixture, at :math:`\rho = \rho_l`. Into the
   vapour it jumps up from :math:`p_\text{sat}` to :math:`(\gamma_v - 1)\rho_v C_v T`: 0.1 % at
   300 K, 0.8 % at 350 K, 15 % at 500 K and 31 % at 550 K, as the ideal-gas vapour with a constant
   heat capacity leaves the saturation curve with rising T. Prefer the model for liquid and mixture
   states, and for vapour at moderate temperatures.

   It follows [Messahel2018]_ in every equation but one, the liquid's sound speed: the paper's
   :math:`c_l^2 = \gamma_l(p + K_0)/\rho` is a Tait liquid's at a fixed saturation state, while
   SPHIROS also differentiates :math:`p_\text{sat}` and :math:`\rho_l` along T, as above. The
   paper's vapour law :math:`p = \rho R T`, R = 461.5 J/(kg K), is the one above, since
   :math:`(\gamma_v - 1) C_v` = 461.3 J/(kg K). Three defaults differ from the paper's values
   (:math:`\gamma_l` = 7.15, :math:`C_l` = 4180 J/(kg K), :math:`L_v` = 2.7533e6 J/kg there).
   The defaults:
   :math:`\gamma_v` = 1.327, :math:`L_v` = 2.5013e6 J/kg, :math:`e_{l0}` = 617 J/kg,
   :math:`C_v` = 1410.8 and :math:`C_l` = 4186 J/(kg K), :math:`K_0` = 3.3e8 Pa, :math:`\gamma_l` = 7.5,
   :math:`T_0` = 273.15 K, :math:`p_c` = 2.2064e7 Pa, :math:`T_c` = 647.096 K,
   :math:`\rho_c` = 322 kg/m³.

The burn fraction
   ``JWL`` and ``JWLIsentropic`` scale their pressure by LS-DYNA's
   :math:`F = \min\big(\max\big((1 - V)/(1 - V_\text{CJ}),\ 0\big),\ 1\big)`, with
   :math:`F' = \mathrm{d}F/\mathrm{d}\rho = V/(\rho(1 - V_\text{CJ}))` where F is not clamped and 0 where
   it is. It follows the current density: there is no burn history, so an explosive that expands
   back past :math:`\rho_0` loses its pressure. Without :confval:`eos[].v_cj`, F = 1.

Each EOS also inverts itself, :math:`e_\text{int}(\rho, p)`, for the density initialiser.
``WaterPhaseChange`` bisects on T over [278 K, :math:`T_c`), where p rises with T at fixed ρ (below 277
K the liquid's density rises with T, and its pressure falls), then takes eint from the balance. Where p
does not depend on eint (``Tait``, ``JWLIsentropic``, a ``JWL`` with F = 0), the initialiser keeps the
given eint, and the pressure follows the summed density.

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

with :math:`m_* = m_i` for the number density scheme (:math:`m_j` for the others). The
sum runs over every neighbour, the Particle itself included.

Density and momentum: the three schemes
---------------------------------------

The :confval:`solver.discretisation` selects the scheme, a matched set: the mass factor of Ω, the
continuity equation and the momentum equation. Below, :math:`\nabla W_i = \nabla W_{ij}(h_i)`,
:math:`\nabla W_j = \nabla W_{ij}(h_j)`, :math:`V_j = m_j/\rho_j`, and the momentum is written for an
inviscid fluid (σ = −pI). Density diffusion and viscosity are added to each in the same way
(:doc:`dissipation`).

The number density scheme, ``number_density`` (the default), with :math:`m_* = m_i`:

.. math::

   \frac{\mathrm{d}\rho_i}{\mathrm{d}t} = \frac{m_i}{\Omega_i}\sum_j \mathbf{v}_{ij}\cdot\nabla W_i,
   \qquad
   \frac{\mathrm{d}\mathbf{v}_i}{\mathrm{d}t} = -\frac{1}{m_i}\sum_j\left[
     \frac{p_i V_i^2}{\Omega_i}\nabla W_i + \frac{p_j V_j^2}{\Omega_j}\nabla W_j\right].

For a general material the momentum has σ in place of −p:
:math:`\frac{1}{m_i}\sum_j\big[\boldsymbol{\sigma}_i V_i^2/\Omega_i\,\nabla W_i + \boldsymbol{\sigma}_j V_j^2/\Omega_j\,\nabla W_j\big]`.

The mass scheme, ``mass``, with :math:`m_* = m_j`:

.. math::

   \frac{\mathrm{d}\rho_i}{\mathrm{d}t} = \frac{1}{\Omega_i}\sum_j m_j\,\mathbf{v}_{ij}\cdot\nabla W_i,
   \qquad
   \frac{\mathrm{d}\mathbf{v}_i}{\mathrm{d}t} = -\sum_j m_j\left[
     \frac{p_i}{\Omega_i\rho_i^2}\nabla W_i + \frac{p_j}{\Omega_j\rho_j^2}\nabla W_j\right].

The volume scheme, ``volume``, with :math:`m_* = m_j`:

.. math::

   \frac{\mathrm{d}\rho_i}{\mathrm{d}t} = \frac{\rho_i}{\Omega_i}\sum_j V_j\,\mathbf{v}_{ij}\cdot\nabla W_i,
   \qquad
   \frac{\mathrm{d}\mathbf{v}_i}{\mathrm{d}t} = -\frac{1}{\rho_i}\sum_j V_j\left[
     \frac{p_i}{\Omega_i}\nabla W_i + \frac{p_j}{\Omega_j}\nabla W_j\right].

With one mass for every Particle, the mass and number density schemes are the same equations; the three
differ where the masses differ, which (masses being constant per Part) is across Parts. In each, the
pair terms are antisymmetric, so total momentum is conserved exactly, and the energy equation below
matches the continuity equation, so total energy is conserved too.

Energy
------

The internal energy follows the compression work, taken from the continuity rate before diffusion
(in every scheme):

.. math::

   \frac{\mathrm{d}e_{\text{int},i}}{\mathrm{d}t} = \frac{p_i}{\rho_i^2}\left(\frac{\mathrm{d}\rho_i}{\mathrm{d}t}\right)_\text{continuity}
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
hypothesis). The ⅓ holds in 1D and 2D too: SPHIROS's 1D and 2D are planar 3D flows. The stress is
instantaneous: nothing is evolved.

**The velocity gradient** is estimated in pass A with the weights of each scheme's continuity
equation, so that :math:`\operatorname{tr}\nabla\mathbf{v}_i = -(\mathrm{d}\rho_i/\mathrm{d}t)/\rho_i`
exactly:

.. math::

   \nabla\mathbf{v}_i = -\frac{V_i}{\Omega_i}\sum_j \mathbf{v}_{ij}\otimes\nabla W_i \;(\texttt{number\_density}),\quad
   -\frac{1}{\rho_i\Omega_i}\sum_j m_j\,\mathbf{v}_{ij}\otimes\nabla W_i \;(\texttt{mass}),\quad
   -\frac{1}{\Omega_i}\sum_j V_j\,\mathbf{v}_{ij}\otimes\nabla W_i \;(\texttt{volume}).

Halo point 2 carries ∇v to the ghosts (a mirror ghost's is reflected), and stage 7 computes τ on
owned and ghost Particles alike. Pass B adds τ to each scheme's momentum equation with the
weights of its pressure term (σ in place of −p above), and the energy equation gains the heating

.. math::

   \left(\frac{\mathrm{d}e_{\text{int},i}}{\mathrm{d}t}\right)_\text{viscous} = \frac{1}{\rho_i}\,\boldsymbol{\tau}_i:\nabla\mathbf{v}_i .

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
   :math:`m_*` is the scheme's mass factor, as in Ω: with the number density scheme the sum is
   :math:`m_i` times the number density, with the mass and volume schemes the summation density.
   The neighbour search is rebuilt at every iteration; the loop stops at the relative tolerance or
   fails after ``max_iterations``.
2. Optionally apply the Shepard filter,
   :math:`\rho_i \leftarrow \rho_i/\sum_j V_j W_{ij}`.
3. Keep the initial pressure: :math:`e_{\text{int},i}` is recomputed from the EOS at the new density.

The sums run over all neighbours, whatever their Part. Every validation run starts with it, with the
Shepard filter: with the number density scheme it is neutral on the 1D cases and better on Sod,
while the mass and volume schemes, whose sums weight the neighbours' masses, smear a contact's mass jump
(:doc:`../validation/one_d`). The input default is ``none``.
