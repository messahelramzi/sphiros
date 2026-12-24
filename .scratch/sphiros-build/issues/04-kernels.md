# Kernel types and the kernel test

Type: build
Status: done
Blocked by: 01

## Goal

The two SPH kernels behind the per-point kernel interface.

Spec: [spec.md](../../sphiros-architecture/spec.md) §4.3.

## Scope

- CRTP base; `W(r, h)`, `gradWFactor(r, h)`, `dWdh(r, h)`; `constexpr` κ and σ_D per D; `KernelType` concept.
- Gaussian (κ = 3, renormalised over its 3h support) and cubic spline (κ = 2).
- All three functions return exactly 0 for r ≥ κh (DEV-05).

## Acceptance criteria

- [x] A test templated over the kernel type list, for D = 1, 2, 3: zero at and beyond κh; ∫W = 1; `dWdh` matches a finite difference; ∇W(0) = 0.

## Done

- `src/kernels/`: `kernel_base.hpp` (CRTP base, `KernelType` concept checked for D = 1, 2, 3, κ a positive compile-time constant), `gaussian.hpp`, `cubic_spline.hpp`, `kernel_types.hpp` (`KernelTypes = <Gaussian, CubicSpline>`). D is a template parameter of the functions; kernels have no parameters (η belongs to the smoothing length).
- Formulas match `comp_sph_fortran/source/kernel.f90` (`wij`, `dwdxi`, `dwdhi`), except: the Gaussian σ_D is renormalised over q < 3 (defect #4); the cubic spline gains ∂W/∂h (defect #3); every value is exactly 0 for r ≥ κh (DEV-05).
- Branch-free (G-02): support cut and arm selection are 0/1 masks; the cubic spline is (2 − q)₊³/4 − (1 − q)₊³, and needs no support mask since 2h is exact.
- Tests (`tests/kernels/`): `kernel_properties` (30, typed over the kernel type list × D, evaluated in a Kokkos kernel), `kernel_fortran_parity` (transcribed Fortran reference, hand values), `kernel_concept` (rejects missing ∂W/∂h, missing or run-time κ, not trivially copyable). Passing on OpenMP and on CUDA (RTX 3080).
