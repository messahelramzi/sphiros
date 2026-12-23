# From input to types

Type: grilling
Status: open
Blocked by: 03, 06

## Question

How do runtime YAML choices (several Parts, different EOS types, solver and integrator selection) become concrete compile-time CRTP types? Options include `std::variant` + visit, a type-list instantiation with a runtime switch, per-Part loops over typed containers, or compile-time configuration. What is the cost in compile time and binary size?

Input from *CRTP dispatch granularity* (ADR 0002): device dispatch is a tag + `switch` over a **compile-time list of EOS types**, and EOS parameters are captured by value in per-type fixed-capacity arrays. This ticket must decide:
- where that type list is declared;
- how YAML EOS entries map to (type tag, slot);
- the per-type capacity and what happens when it is exceeded;
- whether the same scheme covers material models and kernels.
