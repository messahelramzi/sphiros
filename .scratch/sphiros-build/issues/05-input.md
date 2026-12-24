# Strict YAML input, lattice generator and start-up dispatch

Type: build
Status: open
Blocked by: 02, 03, 04

## Goal

Turn a spec-§10 YAML file into an initialised `Particles<D>` and the chosen template instantiation.

Spec: [spec.md](../../sphiros-architecture/spec.md) §10, §4; [ADR 0010](../../../docs/adr/0010-vtkhdf-for-input-output-and-checkpoints.md).

## Scope

- Parse every section in spec §10 with strict errors (file, entry, key); generic parameter parsing through the type lists; name → (tag, slot) and Part → dense `part_id`.
- `dimension` required; vectors checked against it.
- Lattice generator per region: mass = ρ × spacing^D; `state: {rho, p | u, v}` with exactly one of p/u, p → u through `energyFromPressure`.
- VTKHDF file input on rank 0 through HDF5 (ADR 0010): `part_field`, `part_map: {<id>: {part, mass}}` with a constant mass per Part, per-Particle `rho` and `u` required, `v` optional. Remove meshio, pybind11 and `examples/sphere.pvtu`.
- The host start-up `switch` over D and the one-per-Simulation choices (kernel, discretisation, integrator).
- CLI11: `sphiros <input.yaml> [--restart <file>]`.
- Rewrite `examples/sod.yaml` to the schema.

## Acceptance criteria

- [ ] The spec-§10 example parses; each class of error (unknown key, missing parameter, unknown type, dangling name, both p and u) has a test with the expected message.
- [ ] The lattice for `sod.yaml` has the expected count, masses and u.

## Out of scope

- Density initialiser (after Sod).
