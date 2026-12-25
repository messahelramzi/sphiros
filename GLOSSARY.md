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

**Kernel**:
The weighting function that spreads a Particle's field values over its neighbours. Its reach is set by the Smoothing length.
_Avoid_: Smoothing function, weight function, compute kernel (that means a GPU launch)

**Smoothing length**:
The length scale h of a Particle's Kernel. It varies from Particle to Particle and from one Time step to the next.
_Avoid_: Kernel radius, support (the support is a multiple of h), resolution

**Material model**:
The constitutive relation that gives a Part its full stress. The EOS supplies the pressure, and the Material model adds any deviatoric stress from shear, elasticity or plasticity. A Simulation declares named Material model instances, and each Part refers to exactly one of them.
_Avoid_: Constitutive law, material law, rheology

**Ghost Particle**:
A read-only copy of a Particle that the local process does not own. It comes either from a mirror boundary or from another MPI rank, and it belongs to the same Part as the Particle it copies.
_Avoid_: Halo particle, virtual particle, dummy particle

**Pair interaction**:
The contribution that one neighbouring Particle j makes to the rates of a Particle i, through the kernel. Each pair interaction updates only Particle i.
_Avoid_: Bond, link, contact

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

**Artificial viscosity**:
The dissipation that turns kinetic energy into internal energy across shocks: a pair term on dv/dt and its heating on du/dt, for approaching pairs. SPHiros applies it along the line between the two Particles (`radial`, the default), so the heating returns exactly the work it takes; `fortran` is the full-velocity form of the Fortran code.
_Avoid_: Shock viscosity, AV, numerical viscosity
