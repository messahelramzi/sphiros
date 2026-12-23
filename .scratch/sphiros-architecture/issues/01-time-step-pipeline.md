# Time-step pipeline and module boundaries

Type: grilling
Status: open
Blocked by: 

## Question

What are SPHiros's modules and extension points, and what is the call sequence of one time step (neighbour search → density → EOS → forces/material model → integration → output)? Who owns the loop and which way do dependencies point? Use the Fortran call graph (`comp_sph_fortran/source/sph_solver.f90` etc.) as reference only.
