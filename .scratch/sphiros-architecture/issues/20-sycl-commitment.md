# SYCL commitment

Type: grilling
Status: open
Blocked by: 

## Question

Is SYCL a required backend, a nice-to-have that constrains the code now, or dropped? The map's standing constraint says nice-to-have. If it stays, virtual functions, function pointers, recursion and any variant are permanently excluded from kernels (DEV-01 already enforces this). Decide also:
- whether a SYCL compile-only CI job is needed;
- whether ArborX, Kokkos and PDI versions must support SYCL (feeds *Toolchain and dependency pins*).
