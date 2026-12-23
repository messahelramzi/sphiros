# Kernel and smoothing-length interface

Type: grilling
Status: open
Blocked by: 06

## Question

What does the kernel extension point require from every kernel: W and ∇W only, or also ∂W/∂h for the grad-h Ω term? How is the smoothing length updated: algebraically from the evolved ρ (as in the Fortran), iterated with ρ to consistency, or as a pluggable policy? Is the density scheme (continuity vs. summation) a separate extension point or part of the spatial solver?

Input from *CRTP dispatch granularity* (ADR 0002): kernels are per-pair `KOKKOS_FUNCTION` methods (W, ∇W, and possibly ∂W/∂h) called inside the pass A and pass B callbacks. They never launch kernels.

Input from *Spatial dimension* (ADR 0005): D is a compile-time parameter. Kernel normalisation σ_D and the exponent in h ∝ (m/ρ)^{1/D} can be `constexpr` per D.

Input from *Reference parity and validation policy* (ADR 0006):
- the kernels in scope are the Gaussian and the cubic spline;
- the truncated Gaussian is **renormalised** over its 3h support (defect #4);
- defect #3 is this ticket's: ∂W/∂h must exist for every kernel, whereas the Fortran has it for the Gaussian only (`kernel.f90:446`).
