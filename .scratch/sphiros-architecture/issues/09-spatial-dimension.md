# Spatial dimension

Type: grilling
Status: open
Blocked by: 07

## Question

Is the spatial dimension (1D Sod, 2D, 3D sphere) a compile-time template parameter, a runtime value, or a build option? How does that choice ripple through the data model, kernels and neighbour search?

Input from *Particle data model* (ADR 0003): vector and tensor fields are rank-2 `View<Real*[D]>`. This ticket decides whether D is a compile-time extent, a runtime extent (`View<Real**>`), or fixed at 3.
