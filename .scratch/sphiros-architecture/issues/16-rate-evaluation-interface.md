# Rate-evaluation interface

Type: grilling
Status: open
Blocked by: 09

## Question

What is the signature of the seam between `Leapfrog` and the Spatial solver? From *Time-step pipeline and module boundaries* and *Particle data model*: evolved state and derived fields live in `Particles`, the rates (dv/dt, dρ/dt, du/dt) are owned-only fields, and the half-step values are integrator-owned evolved state. Decide:
- whether the Spatial solver takes `Particles&` and writes rate fields in place, or takes explicit state and rate bundles;
- how it returns the CFL estimate (the global minimum of h/v_sig);
- what `Leapfrog` passes in at each sub-stage: which positions and velocities (full-step or half-step) the rate evaluation sees;
- how observers get the synchronised state.

*Spatial dimension* (ADR 0005) is resolved: D is a template parameter of `Particles<D>`, the Spatial solver and `Leapfrog`, so it appears in this signature as a template parameter.
