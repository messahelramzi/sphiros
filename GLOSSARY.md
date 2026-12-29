# SPHiros

SPHiros is a Smoothed Particle Hydrodynamics (SPH) hydrocode for fluids and solids, built to run on a range of HPC hardware.

## Language

**Simulation**:
A single run of SPHiros, set up by one input file. It contains one or more Parts.
_Avoid_: Case, job, run

**Part**:
A named group of Particles that share one material description, including one EOS. A Simulation may contain several Parts, each with a different EOS.
_Avoid_: Body, block, region, particle set

**Particle**:
One SPH interpolation point. It carries the field values (density, velocity, internal energy, …) at its position, and it belongs to exactly one Part.
_Avoid_: Node, point, part

**Equation of state (EOS)**:
A closure relation that gives a material's pressure and speed of sound from its density and internal energy. A Simulation declares named EOS instances, each Part refers to exactly one of them by name, and several Parts may share the same EOS.
_Avoid_: Material law, state law

**Owned Particle**:
A Particle that the local process advances in time. Every Particle is owned by exactly one process at any moment.
_Avoid_: Real particle, local particle, interior particle

**Ideal gas EOS**:
The EOS p = (γ − 1) ρ u, for a gas with a constant ratio of specific heats γ.
_Avoid_: Linear gas, gamma-law gas, perfect gas

**Stiffened gas EOS**:
The EOS p = (γ − 1) ρ u − γ p∞. It extends the Ideal gas EOS to liquids and dense media through a stiffening pressure p∞.
_Avoid_: Tait EOS (a different law)

**Tait EOS**:
The EOS p = B((ρ/ρ₀)^γ − 1) + A of a weakly compressible liquid. It is a Barotropic EOS.

**JWL EOS**:
The Jones–Wilkins–Lee EOS of detonation products, p = A(1 − ω/(R₁V))e^{−R₁V} + B(1 − ω/(R₂V))e^{−R₂V} + ωρu, with V = ρ₀/ρ the relative volume. Its isentropic form, p = A e^{−R₁V} + B e^{−R₂V} + C V^{−(1+ω)}, is a Barotropic EOS. Either may carry a Burn fraction.
_Avoid_: JWL equation (it is an EOS like the others)

**Mie–Grüneisen EOS**:
The EOS of a solid or liquid under shock, p = f(μ) + (γ₀ + aμ)ρ₀u with μ = ρ/ρ₀ − 1, its cold part f fitted to a shock-velocity Hugoniot in compression and linear in tension (LS-DYNA's form).
_Avoid_: Gruneisen EOS (without Mie), shock EOS

**Water phase-change EOS**:
The EOS of water as compressed liquid, liquid–vapour mixture at saturation, or vapour (`WaterPhaseChange`). The temperature solves an energy balance at every evaluation; in the mixture the pressure is the saturation pressure p_sat(T). Stateless: the phase follows from (ρ, u) alone.
_Avoid_: cavitation model (cavitation is what it lets happen), two-phase EOS (there is one fluid)

**Void fraction**:
The volume fraction α of vapour in water, 0 in the liquid, 1 in the vapour: α = clamp((ρ − ρ_l)/(ρ_v − ρ_l), 0, 1) with the saturation densities at T. An output field, with the temperature, computed only for the writes and held only when some Part's EOS gives it.
_Avoid_: vapour fraction (that is y, the mass fraction), quality

**Barotropic EOS**:
An EOS whose pressure depends on the density only, not on the internal energy. The internal energy still evolves, but the EOS ignores it, and the density initialiser keeps it as given.

**Burn fraction**:
The factor F = clamp((1 − V)/(1 − V_CJ), 0, 1) that scales a JWL EOS's pressure, from 0 for the unreacted explosive to 1 at the Chapman–Jouguet relative volume V_CJ. In SPHiros it follows the current density and keeps no history.
_Avoid_: Burn ratio, reaction progress (that has its own rate law)

**Kernel**:
The weighting function that spreads a Particle's field values over its neighbours. Its reach is set by the Smoothing length.
_Avoid_: Smoothing function, weight function, compute kernel (that means a GPU launch)

**Smoothing length**:
The length scale h of a Particle's Kernel. It varies from Particle to Particle and from one Time step to the next.
_Avoid_: Kernel radius, support (the support is a multiple of h), resolution

**Material model**:
The constitutive relation that gives a Part its full stress. The EOS supplies the pressure, and the Material model adds any deviatoric stress from shear, elasticity or plasticity. A Simulation declares named Material model instances, and each Part refers to exactly one of them.
_Avoid_: Constitutive law, material law, rheology

**Newtonian fluid**:
The viscous Material model: its deviatoric stress is 2μ times the deviatoric part of the strain rate, so its Parts follow the Navier–Stokes equations. The inviscid one is Inviscid.
_Avoid_: Viscous model, Navier–Stokes model

**Ghost Particle**:
A read-only copy of a Particle that the local process does not own. It comes from another MPI rank, from a periodic boundary (shifted by the period) or from a mirror boundary (reflected), and it belongs to the same Part as the Particle it copies.
_Avoid_: Halo particle, virtual particle, dummy particle

**Moving wall**:
A stick mirror plane with a tangential velocity v_w of its own: its Ghost Particles get 2v_w − v, a no-slip wall moving at v_w.
_Avoid_: Lid, sliding wall

**Periodic boundary**:
An axis whose range repeats: a Particle near one end of the range has a Ghost Particle shifted by the period beyond the other end, and a Particle that leaves the range re-enters at the other end.
_Avoid_: Cyclic boundary, wrap-around

**Pair interaction**:
The contribution that one neighbouring Particle j makes to the rates of a Particle i, through the kernel. Each pair interaction updates only Particle i.
_Avoid_: Bond, link, contact

**Profiling region**:
A named span of a run, one per phase (a step, a rate evaluation, its passes, a halo exchange), that the Kokkos Tools report the time of; regions nest, and each holds the labelled kernels it ran. Opened with `ProfilingRegion`.
_Avoid_: Timer, section, scope

**Reference Fortran code**:
The SPH code of Messahel and Zisis (2020, four chapters of *Multiphysics Modelling of Fluid-Particulate Systems*; README and docs/references.rst) whose formulation, equations of state, parameter sets and 1D validation cases SPHiros follows. It is not distributed with SPHiros, and SPHiros does not reproduce its results.
_Avoid_: the Fortran, the reference, the reference code, comp_sph_fortran

**Time step**:
One advance of every owned Particle from time t to t + dt.
_Avoid_: Iteration, cycle, increment

**Clock**:
The state of a run's time loop: the time tⁿ, the step count n, the previous time step and the CFL bound from the latest rate evaluation. Checkpoints save it.
_Avoid_: Timer, state

**Checkpoint**:
A file holding everything a Simulation needs to go on exactly from one step: the Particles' constant, evolved and half-step fields, their latest rates, and the Clock. Written during the run, and by the dt_min stop.
_Avoid_: Dump, save file, restart file

**Restart**:
Going on with a Simulation from a Checkpoint (`--restart`), on any number of processes.
_Avoid_: Resume, reload

**Discretisation**:
The SPH form of the continuity and momentum equations, one per Simulation: `number_density` (the default), `mass` or `volume`. Each brings its own weighting of the neighbours' contributions (by count, mass or volume) and the matching grad-h factor. They differ only where neighbouring Particles have different masses, that is across Parts.
_Avoid_: Formulation (that is `compressible`), SPH variant, scheme

**Artificial viscosity**:
The dissipation that turns kinetic energy into internal energy across shocks: a pair term on dv/dt and its heating on du/dt, for approaching pairs. SPHiros applies it along the line between the two Particles (`radial`, the default), so the heating returns exactly the work it takes; `full` applies it along the full relative velocity, which loses the shear work in 2D and 3D.
_Avoid_: Shock viscosity, AV, numerical viscosity

**Resolution ladder**:
One validation case run at successively finer resolutions, each twice the last (in 1D, cases 01–03 at 400 to 3200 Particles and sod.yaml at 450 to 3600; in 2D, Particles per unit length), to measure the error against the exact solution and its order of convergence.
_Avoid_: Refinement study, sweep

**Validation gate**:
A check CI enforces on a resolution ladder: an order of convergence of at least 0.5 (for ρ and p on the shock cases, for the velocity on the viscous ones) and no error more than 5 % above its stored baseline; on planar Sod in 2D, a transverse velocity that stays at round-off.
_Avoid_: Threshold, benchmark
