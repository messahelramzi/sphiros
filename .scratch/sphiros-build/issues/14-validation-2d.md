# 2D planar Sod and Sedov

Type: build
Status: open
Blocked by: 11

## Goal

Extend validation to 2D.

Spec: [spec.md](../../sphiros-architecture/spec.md) §12.

## Scope

- Planar Sod on a 2D lattice with mirror planes (corners exercised), exact reference from the 1D Riemann solver.
- Sedov–Taylor in 2D (cylindrical) with the exact self-similar solution added to the tooling.
- Equivalent resolution ladder and the same gates.

## Acceptance criteria

- [ ] Both 2D cases pass their gates in CI (OpenMP).

## Out of scope

- Fortran 2D cases.
