# Strict YAML input, lattice generator and start-up dispatch

Type: build
Status: done
Blocked by: 02, 03, 04

## Goal

Turn a spec-§10 YAML file into an initialised `Particles<D>` and the chosen template instantiation.

Spec: [spec.md](../../sphiros-architecture/spec.md) §10, §4; [ADR 0010](../../../docs/adr/0010-vtkhdf-for-input-output-and-checkpoints.md).

## Scope

- Parse every section in spec §10 with strict errors (file, entry, key); generic parameter parsing through the type lists; name → (tag, slot) and Part → dense `part_id`.
- `dimension` required; vectors checked against it.
- Lattice generator per region: mass = ρ × spacing^D; `state: {rho, u, v}`: density and internal energy, never pressure (the EOS computes p).
- VTKHDF file input on rank 0 through HDF5 (ADR 0010): `part_field`, `part_map: {<id>: {part, mass}}` with a constant mass per Part, per-Particle `rho` and `u` required, `v` optional. Remove meshio, pybind11 and `examples/sphere.pvtu`.
- The host start-up `switch` over D and the one-per-Simulation choices (kernel, discretisation, integrator).
- CLI11: `sphiros <input.yaml> [--restart <file>]`.
- Rewrite `examples/sod.yaml` to the schema.

## Acceptance criteria

- [x] The spec-§10 example parses; each class of error (unknown key, missing parameter, unknown type, dangling name, a pressure state) has a test with the expected message.
- [x] The lattice for `sod.yaml` has the expected count, masses and u.

## Out of scope

- Density initialiser (after Sod).

## Done

- `src/input/`: `simulation_input.hpp` (`SimulationInput`, `InputError`, `parse`, `parseFile`), `parse.cpp` (strict schema, generic parameter parsing through the EOS and material-model type lists, name → (tag, slot), dense `part_id`), `initial_particles.hpp` (`buildParticles<D>`: lattice at cell centres, then VTKHDF file Particles; `particleOptions`).
- `src/io/vtkhdf_reader.{hpp,cpp}`: `readVTKHDF` through the HDF5 C API, every piece, two-phase (ADR 0010). `src/particles/point_cloud.hpp`: the plain host arrays between `io` and `input`.
- `src/driver/`: `startup.hpp` (`dispatch` over D × kernel × discretisation × integrator; trimmed combinations are start-up errors), `command_line.hpp` (CLI11). `src/common/choices.hpp`: `Discretisation`, `Integrator`.
- `src/sphiros.cpp`: CLI → input → file → dispatch → Particles on rank 0, prints a summary; `--restart` reports ticket 13.
- File input per ADR 0010 (decided during this ticket): VTKHDF instead of meshio, constant mass per Part in `part_map`, per-Particle `rho` and `u`, optional `v`. meshio, pybind11 and `examples/sphere.pvtu` removed.
- States are density and internal energy everywhere; pressure is rejected as an unknown key (user, after review).
- Decisions: errors read `<file>: <entry>: <key>: <message>`; lattice boxes must be whole multiples of the spacing; defaults are the reference Fortran code's dissipation values and η = 1.2; kernel input names are the snake_case type names; `boundaries`, `output`, `checkpoint` optional.
- Combination traits (ADR 0004): no current type declares a requirement, so there is nothing to check yet.
- Tests: `input_parse` (11), `initial_particles` (4), `vtkhdf_reader` (4), `startup` (4). OpenMP 103/103; `initial_particles` and `startup` also pass on CUDA.
