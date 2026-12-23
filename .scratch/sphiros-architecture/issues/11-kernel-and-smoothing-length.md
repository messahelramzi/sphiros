# Kernel and smoothing-length interface

Type: grilling
Status: open
Blocked by: 06

## Question

What does the kernel extension point require from every kernel: W and ∇W only, or also ∂W/∂h for the grad-h Ω term? How is the smoothing length updated: algebraically from the evolved ρ (as in the Fortran), iterated with ρ to consistency, or as a pluggable policy? Is the density scheme (continuity vs. summation) a separate extension point or part of the spatial solver?
