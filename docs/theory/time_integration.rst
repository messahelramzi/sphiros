Time integration
================

The leapfrog
------------

SPHIROS integrates with the leapfrog of Liu's SPH code, generalised to a variable time step. With
f standing for ρ, eint and v, :math:`\Delta t_{n-1}` the previous step and :math:`\Delta t_n` this one,
each step is:

1. **Predict** the state at :math:`t^n` from the half step:
   :math:`f^n = f^{n-1/2} + \tfrac12\Delta t_{n-1}\,\dot f^{n-1}`.
2. **Evaluate** the rates :math:`\dot f^n` at :math:`(\mathbf{x}^n, f^n)` (below), with the time-step
   bound.
3. **Observe**: output and checkpoints read the state, every field at :math:`t^n`.
4. **Update** the half step,
   :math:`f^{n+1/2} = f^{n-1/2} + \tfrac12(\Delta t_{n-1} + \Delta t_n)\,\dot f^n`, and **drift**,
   :math:`\mathbf{x}^{n+1} = \mathbf{x}^n + \Delta t_n\,\mathbf{v}^{n+1/2}`.

The first step starts from the initial state: :math:`f^{1/2} = f^0 + \tfrac12\Delta t_0\,\dot f^0`.
There is one rate evaluation per step; at a fixed time step it is the classic leapfrog of Liu and
Liu [Liu2003]_.

The leapfrog is a central difference in time: the rates at :math:`t^n` advance the half-step values
from :math:`t^{n-1/2}` to :math:`t^{n+1/2}`, so the scheme is second-order accurate, explicit, and
costs one rate evaluation per step. Being explicit, it is stable only if information does not cross
more than a fraction of a smoothing length per step: the Courant–Friedrichs–Lewy bound below.

The time step
-------------

With :confval:`time_integration.cfl` C,

.. math::

   \Delta t_n = \min\left(C \min_i \frac{h_i}{v_{\text{sig},i}},\;
                 C_\nu \min_i \frac{h_i^2}{\nu_i}\right), \qquad C_\nu = 0.125,

the minima over every Particle of every rank, from the evaluation at :math:`t^n`. The second is the
viscous bound of explicit diffusion, with :math:`\nu_i = \mu/\rho_i` the kinematic viscosity of a
``Newtonian`` Part (:ref:`theory-viscous-stress`); it is +∞ without one, so an inviscid run's step is
the CFL step alone. Checkpoints keep both bounds. With
:confval:`time_integration.dt` the step is fixed. Either way it is shortened to land exactly on
``end_time`` and on each output time of ``output.every.time``. A run of N steps evaluates and
observes N + 1 states, the initial and the final included.

The rate evaluation
-------------------

Each evaluation runs these stages:

== =============================================== ==============================================
1  h from ρ                                        every owned Particle
2  the EOS: p and c                                every owned Particle, each by its Part's EOS
3  ghost refresh: the MPI halo, the periodic       the ghosts get m, x, v, ρ, eint, h, p, c; the
   images, then the mirror ghosts                  owned positions wrap into the periodic ranges
4  build the neighbour search                      over owned and ghost Particles
5  pass A over the pairs                           Ω's sum, the continuity rate (and ∇v)
6  finish Ω (and ∇v); update them on the ghosts    halo point 2
7  the material model                              the deviatoric stress τ of owned and ghost
                                                   Particles and its heating (viscous Parts)
8  pass B over the pairs                           accelerations, energy rates, dissipation,
                                                   the time-step bound
9  assemble the rates                              every owned Particle
== =============================================== ==============================================

Two passes are needed because pass B uses Ω of the neighbours.
