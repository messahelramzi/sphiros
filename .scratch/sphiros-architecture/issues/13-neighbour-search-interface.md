# Neighbour search interface

Type: grilling
Status: open
Blocked by: 01, 11

## Question

What is SPHiros's neighbour-search seam, and what policies sit behind it? Cover:

- **Interface**: whether ArborX sits behind a `NeighbourSearch` interface.
- **Neighbour definition**: gather (h_i) or symmetric (max(h_i, h_j), as in the Fortran). Symmetric needs sphere-shaped tree leaves.
- **List shape**: full list, or half list with atomic scatter.
- **Rebuild policy**: rebuild every step or a Verlet skin. ArborX offers no refit.
- **Memory**: the CRS memory budget and what drives `setBufferSize`.
- **Precision**: float or double for the search tree.

See *ArborX neighbour search* for the facts.
