# Kernel types and the kernel test

Type: build
Status: open
Blocked by: 01

## Goal

The two SPH kernels behind the per-point kernel interface.

Spec: [spec.md](../../sphiros-architecture/spec.md) §4.3.

## Scope

- CRTP base; `W(r, h)`, `gradWFactor(r, h)`, `dWdh(r, h)`; `constexpr` κ and σ_D per D; `KernelType` concept.
- Gaussian (κ = 3, renormalised over its 3h support) and cubic spline (κ = 2).
- All three functions return exactly 0 for r ≥ κh (DEV-05).

## Acceptance criteria

- [ ] A test templated over the kernel type list, for D = 1, 2, 3: zero at and beyond κh; ∫W = 1; `dWdh` matches a finite difference; ∇W(0) = 0.
