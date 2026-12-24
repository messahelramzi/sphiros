# HDF5 checkpoint and exact restart

Type: build
Status: open
Blocked by: 10, 12

## Goal

Stop and resume a run exactly.

Spec: [spec.md](../../sphiros-architecture/spec.md) §11, §6.1.

## Scope

- Checkpoint through PDI: flat global arrays ordered by rank of constant and evolved fields, half-step values, previous rates, plus time, step and dt_{n−1}; `checkpoint: {prefix, every, keep}`.
- `--restart`: two-phase read (count, then data), contiguous block per rank, then the one-time partition and the (Part, cell) sort; no extra rate evaluation.

## Acceptance criteria

- [ ] A run interrupted and restarted gives bit-identical output to an uninterrupted run on the same rank count; restart on a different rank count reproduces results within round-off.
