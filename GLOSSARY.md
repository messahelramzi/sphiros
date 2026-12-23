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
