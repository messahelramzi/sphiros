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
A closure relation that gives a material's pressure and speed of sound from its density and internal energy. A Simulation declares EOS instances, each Part refers to exactly one of them by id, and several Parts may share the same EOS.
_Avoid_: Material law, state law

**Owned Particle**:
A Particle that the local process advances in time. Every Particle is owned by exactly one process at any moment.
_Avoid_: Real particle, local particle, interior particle

**Ghost Particle**:
A read-only copy of a Particle that the local process does not own. It comes either from a mirror boundary or from another MPI rank, and it belongs to the same Part as the Particle it copies.
_Avoid_: Halo particle, virtual particle, dummy particle

**Pair interaction**:
The contribution that one neighbouring Particle j makes to the rates of a Particle i, through the kernel. Each pair interaction updates only Particle i.
_Avoid_: Bond, link, contact

**Time step**:
One advance of every owned Particle from time t to t + dt.
_Avoid_: Iteration, cycle, increment
