# From input to types

Type: grilling
Status: resolved
Blocked by: 03, 06
Assignee: Ramzi MESSAHEL

## Question

How do runtime YAML choices (several Parts, different EOS types, solver and integrator selection) become concrete compile-time CRTP types? Options include `std::variant` + visit, a type-list instantiation with a runtime switch, per-Part loops over typed containers, or compile-time configuration. What is the cost in compile time and binary size?

Input from *CRTP dispatch granularity* (ADR 0002): device dispatch is a tag + `switch` over a **compile-time list of EOS types**, and EOS parameters are captured by value in per-type fixed-capacity arrays. This ticket must decide:
- where that type list is declared;
- how YAML EOS entries map to (type tag, slot);
- the per-type capacity and what happens when it is exceeded;
- whether the same scheme covers material models and kernels.

## Answer

Resolved by grilling on 2026-12-24. The ADR is `docs/adr/0004-closed-type-lists-from-input.md`. The glossary now refers to EOS instances by name and gained Material model, Ideal gas EOS and Stiffened gas EOS.

- **Two kinds of choice.**
  - **Mixed per Particle: EOS and material model.** Each family has a compile-time type list, a tag + `switch` inside kernels, and per-type tables captured by value (ADR 0002). Each Particle reaches its EOS and material model through its Part (Part → EOS and Part → material-model tables).
  - **One per Simulation: kernel, formulation, integrator, external forces.** These are chosen by a runtime `switch` on the host at start-up, which calls a Spatial solver template already instantiated for that combination. The reference Fortran code's single global kernel choice confirms kernels are one per Simulation.
- **Type lists.** One handwritten list per family in a header, for example `eos/eos_types.hpp` with `TypeList<IdealGas, StiffenedGas>`.
  - The tag is the index in the list.
  - The device dispatch is generated from the list (a fold over its indices), with no `std::tuple` or `std::variant` in device code, and a CUDA CI build checks it.
  - Each type declares `static constexpr const char* name`.
- **Capacity.** A fixed per-type instance capacity (for example 8). Exceeding it is a start-up error naming the type and the limit, and a CMake option can raise it.
- **Parameters.** Each type declares its scalar parameters by name, with optional defaults, and is constructible from them. `input` parses all types generically through the list. Types that need more than scalars get a specialised parser in `input`. Type headers never include yaml-cpp.
- **Input shape.** Each EOS and each material-model instance is one named map: `{name, type, params…}`. Parts refer to them by name. `input` maps names to the internal (tag, slot) and Parts to a dense `part_id`, so users never see internal indices. Today's parallel lists in `sod.yaml` (`type: [..]`, `eos_id: [..]`) go away.
- **Strict parsing.** Unknown keys, missing required parameters, unknown type names and dangling references are start-up errors that name the file, the entry and the key.
- **Combinations.** Types declare requirements as compile-time traits. `input` checks every Part and the Simulation-wide choices against them at start-up. There is nothing to check yet (Euler only).
- **Cost.** Every one-per-Simulation combination is instantiated (kernels × formulations × dimensions × integrators), and CMake options such as `SPHIROS_KERNELS` can trim each list. EOS and material types add almost nothing.
- **Naming.** The p = (γ−1)ρu EOS is called **IdealGas** in code and input. The build will rename `EOSLinearGas` (`src/eos/eos_linear_gas.hpp`, `tests/eos/eos_linear_gas.cpp`, `src/sphiros.cpp`).
