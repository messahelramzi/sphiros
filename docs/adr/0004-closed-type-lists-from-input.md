# Runtime input maps onto closed, compile-time type lists

Status: accepted

SPHIROS supports a **fixed set of extension types in each build**. Each family (EOS, material model, kernel, formulation, integrator, external force) has one handwritten type list in a header. A type's index in that list is its tag. Each type declares a `name` and its named scalar parameters, so the `input` module parses every type generically without the type headers including yaml-cpp.

Choices fall into two kinds:

- **Mixed per Particle (EOS, material model).** A Simulation may use several types at once. Instances are named in the input and mapped by `input` to an internal (tag, slot). They are stored in per-type, fixed-capacity tables captured by value. Kernels select them through a tag + `switch` generated from the list (ADR 0002). Each Particle reaches its EOS and material model through its Part.
- **One per Simulation (kernel, formulation, integrator, external forces).** These are chosen once, on the host at start-up, by a runtime `switch` that calls a Spatial solver template already instantiated for that combination.

We chose this because it is the only scheme that keeps device code free of virtuals and `std::variant` (ADR 0002) and still lets one input file mix EOS types across Parts.

## Considered options

- **`std::variant` + `std::visit` holding the objects.** This is acceptable on the host, but it is not portable in device code, and the device needs the dispatch.
- **A plugin or factory registry with virtual objects.** Rejected: there are no virtuals in device code, and SYCL forbids them.
- **Choosing everything at compile time (one binary per input).** Rejected: a single build could not run Sod and a multi-material case without recompiling.

## Consequences

- **Adding a type.** You write its class and add one entry to its family's list. A type that needs more than scalar parameters (for example a tabulated EOS read from a file) also needs a specialised parser in `input`.
- **Combinations.** Every combination of the one-per-Simulation choices is instantiated, so compile time and binary size grow with that product, multiplied by the number of dimensions supported. CMake options can trim any list.
- **Capacity.** Each type has a fixed instance capacity (for example 8). Exceeding it is a start-up error, and a CMake option can raise it.
- **Strict input.** Unknown keys, missing parameters, unknown type names, dangling name references and invalid combinations are start-up errors. Combinations are checked against compile-time traits declared on the types.
- **Portability check.** The generated device dispatch must not use `std::tuple` or `std::variant`, and a CUDA CI build checks it.
