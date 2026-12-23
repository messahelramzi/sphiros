# From input to types

Type: grilling
Status: open
Blocked by: 03, 06

## Question

How do runtime YAML choices (several Parts, different EOS types, solver and integrator selection) become concrete compile-time CRTP types? Options include `std::variant` + visit, a type-list instantiation with a runtime switch, per-Part loops over typed containers, or compile-time configuration. What is the cost in compile time and binary size?
