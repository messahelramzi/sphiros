# Fortran 1D pressure profiles

The final pressure profiles of comp_sph_fortran's 1D_examples 01, 02 and 03 at 400, 800, 1600 and 3200
Particles, copied unchanged from `run_directory.tar.gz` (`1D_examples/<case>/results/sph_*_pressure_<n>.txt`;
first line: the Particle count and the column count, then x and p per Particle).

Their times are those of the Fortran runs that produced them, checked on 2026-12-24 by rerunning the
400-Particle cases from a scratch copy of the Fortran (gfortran 15, Open MPI 5.0.10):

| case | t of the file | rerun vs archive |
|---|---|---|
| 01 air–air | 0.2001 (dt 1e-4, 2001 steps) | mean \|Δp\| 4.5e-4 |
| 02 water–water | 0.0100001 (dt 1e-7) | max \|Δx\| 1.8e-5, mean \|Δp\| 0.32 (p up to 1000) |
| 03 water–air | 2.291e-4 (dt 1e-7) | max \|Δx\| 5e-4, mean \|Δp\| 0.23% of 1e9 |

The archived `param.inc` of cases 02 and 03 hold other durations (03: 0.2 with dt 1e-5); the times above
are those that reproduce the archived results, and 2.29e-4 is the time of case 03's exact profile.
`tests/validation/test_gates_1d.py` uses them for the gate "pressure L1 ≤ Fortran + 10%".
