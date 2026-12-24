# 1D validation report (build ticket 11, 2026-12-24)

Written by `test_gates_1d.py::test_report` (copied from the run directory); the gates use baseline_1d.json.
L1 at t_end (cell-width weighted), per resolution.

## 01_air_air

| variant | N | ρ | v | p | u | Fortran p |
|---|---|---|---|---|---|---|
| default | 400 | 3.4633e-03 | 7.6828e-03 | 4.9465e-03 | 1.5440e-02 | 4.9535e-03 |
| default | 800 | 1.9103e-03 | 3.9819e-03 | 2.4444e-03 | 9.7132e-03 | 2.4650e-03 |
| default | 1600 | 1.4311e-03 | 2.0370e-03 | 1.2508e-03 | 6.4817e-03 | 1.2773e-03 |
| default | 3200 | 1.1685e-03 | 9.8199e-04 | 6.4761e-04 | 4.7415e-03 | 6.6446e-04 |
| default | order | 0.512 | 0.987 | 0.977 | 0.569 | |
| initial_density: summation | 400 | 6.5660e-03 | 1.4712e-02 | 6.5839e-03 | 2.3024e-02 | 4.9535e-03 |
| initial_density: summation | 800 | 3.9961e-03 | 7.1574e-03 | 3.3152e-03 | 1.4192e-02 | 2.4650e-03 |
| initial_density: summation | 1600 | 2.5668e-03 | 3.6036e-03 | 1.6355e-03 | 9.6200e-03 | 1.2773e-03 |
| initial_density: summation | 3200 | 1.6763e-03 | 1.8305e-03 | 8.1629e-04 | 6.3958e-03 | 6.6446e-04 |
| initial_density: summation | order | 0.655 | 1.001 | 1.005 | 0.610 | |

## 02_water_water

| variant | N | ρ | v | p | u | Fortran p |
|---|---|---|---|---|---|---|
| default | 400 | 1.3221e-03 | 1.0967e-01 | 1.7859e+01 | 2.8400e+00 | 1.7902e+01 |
| default | 800 | 8.9139e-04 | 6.9657e-02 | 1.1295e+01 | 1.9888e+00 | 1.1333e+01 |
| default | 1600 | 5.9494e-04 | 4.3173e-02 | 6.9996e+00 | 1.3931e+00 | 7.0279e+00 |
| default | 3200 | 3.9527e-04 | 2.6234e-02 | 4.2602e+00 | 9.8490e-01 | 4.2218e+00 |
| default | order | 0.581 | 0.688 | 0.689 | 0.510 | |
| conductivity_across_parts: false | 400 | 7.0315e-04 | 1.0803e-01 | 1.7568e+01 | 3.6152e-01 | 1.7902e+01 |
| conductivity_across_parts: false | 800 | 4.4862e-04 | 6.8656e-02 | 1.1120e+01 | 2.3562e-01 | 1.1333e+01 |
| conductivity_across_parts: false | 1600 | 2.7971e-04 | 4.2589e-02 | 6.8761e+00 | 1.4748e-01 | 7.0279e+00 |
| conductivity_across_parts: false | 3200 | 1.6852e-04 | 2.5511e-02 | 4.1159e+00 | 8.9933e-02 | 4.2218e+00 |
| conductivity_across_parts: false | order | 0.686 | 0.694 | 0.697 | 0.670 | |
| initial_density: summation | 400 | 1.3230e-03 | 1.0968e-01 | 1.7860e+01 | 2.8458e+00 | 1.7902e+01 |
| initial_density: summation | 800 | 8.9280e-04 | 6.9651e-02 | 1.1295e+01 | 1.9965e+00 | 1.1333e+01 |
| initial_density: summation | 1600 | 5.9717e-04 | 4.3147e-02 | 6.9968e+00 | 1.4025e+00 | 7.0279e+00 |
| initial_density: summation | 3200 | 3.9702e-04 | 2.5846e-02 | 4.1966e+00 | 9.9057e-01 | 4.2218e+00 |
| initial_density: summation | order | 0.579 | 0.695 | 0.696 | 0.508 | |

## 03_water_air

| variant | N | ρ | v | p | u | Fortran p |
|---|---|---|---|---|---|---|
| default | 400 | 9.2132e+00 | 1.1699e+01 | 5.2159e+06 | 1.1171e+04 | 5.2297e+06 |
| default | 800 | 6.0114e+00 | 7.3470e+00 | 2.8000e+06 | 7.5180e+03 | 3.1806e+06 |
| default | 1600 | 4.5028e+00 | 4.7820e+00 | 1.5482e+06 | 4.6047e+03 | 2.3986e+06 |
| default | 3200 | 3.1250e+00 | 3.2887e+00 | 8.9049e+05 | 3.3544e+03 | 2.1399e+06 |
| default | order | 0.510 | 0.611 | 0.851 | 0.591 | |
| conductivity_across_parts: false | 400 | 5.0096e+00 | 7.5581e+00 | 5.0240e+06 | 2.8699e+03 | 5.2297e+06 |
| conductivity_across_parts: false | 800 | 2.4265e+00 | 3.8571e+00 | 2.5400e+06 | 1.3314e+03 | 3.1806e+06 |
| conductivity_across_parts: false | 1600 | 1.1314e+00 | 1.8552e+00 | 1.2715e+06 | 6.0099e+02 | 2.3986e+06 |
| conductivity_across_parts: false | 3200 | 5.3197e-01 | 8.6511e-01 | 6.3370e+05 | 2.7271e+02 | 2.1399e+06 |
| conductivity_across_parts: false | order | 1.081 | 1.044 | 0.996 | 1.133 | |
| initial_density: summation | 400 | 1.2978e+01 | 1.5196e+01 | 5.2779e+06 | 1.7404e+04 | 5.2297e+06 |
| initial_density: summation | 800 | 9.2160e+00 | 9.9295e+00 | 2.9268e+06 | 9.6239e+03 | 3.1806e+06 |
| initial_density: summation | 1600 | 5.8336e+00 | 6.0619e+00 | 1.5860e+06 | 6.2529e+03 | 2.3986e+06 |
| initial_density: summation | 3200 | 3.7564e+00 | 4.0802e+00 | 9.1862e+05 | 4.1588e+03 | 2.1399e+06 |
| initial_density: summation | order | 0.603 | 0.640 | 0.845 | 0.682 | |

## sod

| variant | N | ρ | v | p | u | Fortran p |
|---|---|---|---|---|---|---|
| default | 450 | 6.9423e-03 | 2.2551e-02 | 6.8182e-03 | 3.6258e-02 | - |
| default | 900 | 4.0724e-03 | 1.1009e-02 | 3.2664e-03 | 2.1791e-02 | - |
| default | 1800 | 2.4432e-03 | 5.5262e-03 | 1.6173e-03 | 1.3574e-02 | - |
| default | 3600 | 1.5054e-03 | 2.8161e-03 | 8.2403e-04 | 8.6350e-03 | - |
| default | order | 0.735 | 1.000 | 1.016 | 0.689 | |
| initial_density: summation | 450 | 7.2900e-03 | 1.8940e-02 | 6.7522e-03 | 3.2414e-02 | - |
| initial_density: summation | 900 | 4.0502e-03 | 9.6311e-03 | 3.4003e-03 | 1.9784e-02 | - |
| initial_density: summation | 1800 | 2.3832e-03 | 4.8350e-03 | 1.7092e-03 | 1.2508e-02 | - |
| initial_density: summation | 3600 | 1.4638e-03 | 2.2621e-03 | 8.8237e-04 | 7.9610e-03 | - |
| initial_density: summation | order | 0.771 | 1.019 | 0.980 | 0.674 | |
