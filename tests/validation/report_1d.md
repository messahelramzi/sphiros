# 1D validation report (build tickets 11 and 17, refreshed 2026-12-26)

Written by `test_gates_1d.py::test_report` (copied from the run directory); the gates use baseline_1d.json.
L1 at t_end (cell-width weighted), per resolution.

## 01_air_air

| variant | N | ρ | v | p | u |
|---|---|---|---|---|---|
| default | 400 | 3.4633e-03 | 7.6828e-03 | 4.9465e-03 | 1.5440e-02 |
| default | 800 | 1.9103e-03 | 3.9819e-03 | 2.4444e-03 | 9.7132e-03 |
| default | 1600 | 1.4311e-03 | 2.0370e-03 | 1.2508e-03 | 6.4817e-03 |
| default | 3200 | 1.1685e-03 | 9.8199e-04 | 6.4761e-04 | 4.7415e-03 |
| default | order | 0.512 | 0.987 | 0.977 | 0.569 |
| discretisation: mass | 400 | 6.0782e-03 | 7.7576e-03 | 6.1562e-03 | 2.0749e-02 |
| discretisation: mass | 800 | 3.6614e-03 | 4.0400e-03 | 3.1795e-03 | 1.3087e-02 |
| discretisation: mass | 1600 | 2.2904e-03 | 2.0092e-03 | 1.6046e-03 | 8.3812e-03 |
| discretisation: mass | 3200 | 1.5622e-03 | 9.7665e-04 | 8.0613e-04 | 5.7359e-03 |
| discretisation: mass | order | 0.656 | 0.998 | 0.979 | 0.621 |
| discretisation: volume | 400 | 6.4381e-03 | 8.4895e-03 | 6.3112e-03 | 2.2105e-02 |
| discretisation: volume | 800 | 3.8959e-03 | 4.2262e-03 | 3.3117e-03 | 1.3746e-02 |
| discretisation: volume | 1600 | 2.4307e-03 | 2.0638e-03 | 1.6961e-03 | 8.6783e-03 |
| discretisation: volume | 3200 | 1.6656e-03 | 1.0209e-03 | 8.9212e-04 | 5.9572e-03 |
| discretisation: volume | order | 0.653 | 1.020 | 0.943 | 0.634 |
| discretisation: volume, initial_density: summation | 400 | 7.6741e-03 | 1.0662e-02 | 5.4779e-03 | 2.4070e-02 |
| discretisation: volume, initial_density: summation | 800 | 4.5901e-03 | 5.4119e-03 | 2.7293e-03 | 1.5211e-02 |
| discretisation: volume, initial_density: summation | 1600 | 2.8950e-03 | 2.7405e-03 | 1.3588e-03 | 1.0222e-02 |
| discretisation: volume, initial_density: summation | 3200 | 1.8484e-03 | 1.4499e-03 | 7.4179e-04 | 6.5103e-03 |
| discretisation: volume, initial_density: summation | order | 0.683 | 0.962 | 0.966 | 0.623 |
| initial_density: summation | 400 | 3.4746e-03 | 7.7033e-03 | 4.9289e-03 | 1.5519e-02 |
| initial_density: summation | 800 | 1.9208e-03 | 3.9921e-03 | 2.4423e-03 | 9.7496e-03 |
| initial_density: summation | 1600 | 1.4390e-03 | 2.0358e-03 | 1.2507e-03 | 6.4954e-03 |
| initial_density: summation | 3200 | 1.1723e-03 | 9.8241e-04 | 6.4719e-04 | 4.7528e-03 |
| initial_density: summation | order | 0.512 | 0.988 | 0.975 | 0.571 |

## 02_water_water

| variant | N | ρ | v | p | u |
|---|---|---|---|---|---|
| default | 400 | 1.3221e-03 | 1.0967e-01 | 1.7859e+01 | 2.8400e+00 |
| default | 800 | 8.9139e-04 | 6.9657e-02 | 1.1295e+01 | 1.9888e+00 |
| default | 1600 | 5.9494e-04 | 4.3173e-02 | 6.9996e+00 | 1.3931e+00 |
| default | 3200 | 3.9527e-04 | 2.6234e-02 | 4.2602e+00 | 9.8490e-01 |
| default | order | 0.581 | 0.688 | 0.689 | 0.510 |
| discretisation: mass | 400 | 1.3221e-03 | 1.0967e-01 | 1.7859e+01 | 2.8400e+00 |
| discretisation: mass | 800 | 8.9139e-04 | 6.9657e-02 | 1.1295e+01 | 1.9888e+00 |
| discretisation: mass | 1600 | 5.9494e-04 | 4.3173e-02 | 6.9996e+00 | 1.3931e+00 |
| discretisation: mass | 3200 | 3.9527e-04 | 2.6234e-02 | 4.2602e+00 | 9.8490e-01 |
| discretisation: mass | order | 0.581 | 0.688 | 0.689 | 0.510 |
| discretisation: volume | 400 | 1.3221e-03 | 1.0967e-01 | 1.7858e+01 | 2.8416e+00 |
| discretisation: volume | 800 | 8.9155e-04 | 6.9575e-02 | 1.1284e+01 | 1.9868e+00 |
| discretisation: volume | 1600 | 5.9515e-04 | 4.3154e-02 | 7.0020e+00 | 1.3929e+00 |
| discretisation: volume | 3200 | 3.9540e-04 | 2.6023e-02 | 4.2267e+00 | 9.8307e-01 |
| discretisation: volume | order | 0.581 | 0.691 | 0.693 | 0.511 |
| discretisation: volume, initial_density: summation | 400 | 1.3230e-03 | 1.0968e-01 | 1.7859e+01 | 2.8475e+00 |
| discretisation: volume, initial_density: summation | 800 | 8.9309e-04 | 6.9584e-02 | 1.1288e+01 | 1.9950e+00 |
| discretisation: volume, initial_density: summation | 1600 | 5.9694e-04 | 4.3179e-02 | 7.0024e+00 | 1.4031e+00 |
| discretisation: volume, initial_density: summation | 3200 | 3.9870e-04 | 2.5963e-02 | 4.2157e+00 | 9.9843e-01 |
| discretisation: volume, initial_density: summation | order | 0.577 | 0.692 | 0.694 | 0.504 |
| conductivity_across_parts: false | 400 | 7.0315e-04 | 1.0803e-01 | 1.7568e+01 | 3.6152e-01 |
| conductivity_across_parts: false | 800 | 4.4862e-04 | 6.8656e-02 | 1.1120e+01 | 2.3562e-01 |
| conductivity_across_parts: false | 1600 | 2.7971e-04 | 4.2589e-02 | 6.8761e+00 | 1.4748e-01 |
| conductivity_across_parts: false | 3200 | 1.6852e-04 | 2.5511e-02 | 4.1159e+00 | 8.9933e-02 |
| conductivity_across_parts: false | order | 0.686 | 0.694 | 0.697 | 0.670 |
| initial_density: summation | 400 | 1.3230e-03 | 1.0968e-01 | 1.7860e+01 | 2.8458e+00 |
| initial_density: summation | 800 | 8.9280e-04 | 6.9651e-02 | 1.1295e+01 | 1.9965e+00 |
| initial_density: summation | 1600 | 5.9717e-04 | 4.3147e-02 | 6.9968e+00 | 1.4025e+00 |
| initial_density: summation | 3200 | 3.9702e-04 | 2.5846e-02 | 4.1966e+00 | 9.9057e-01 |
| initial_density: summation | order | 0.579 | 0.695 | 0.696 | 0.508 |

## 03_water_air

| variant | N | ρ | v | p | u |
|---|---|---|---|---|---|
| default | 400 | 9.2132e+00 | 1.1699e+01 | 5.2159e+06 | 1.1171e+04 |
| default | 800 | 6.0114e+00 | 7.3470e+00 | 2.8000e+06 | 7.5180e+03 |
| default | 1600 | 4.5028e+00 | 4.7820e+00 | 1.5482e+06 | 4.6047e+03 |
| default | 3200 | 3.1226e+00 | 3.2787e+00 | 8.8973e+05 | 3.3506e+03 |
| default | order | 0.510 | 0.612 | 0.851 | 0.592 |
| discretisation: mass | 400 | 8.9411e+00 | 1.1748e+01 | 5.6728e+06 | 9.8877e+03 |
| discretisation: mass | 800 | 6.1574e+00 | 7.7933e+00 | 3.0966e+06 | 7.2036e+03 |
| discretisation: mass | 1600 | 4.3203e+00 | 5.1290e+00 | 1.6676e+06 | 5.0857e+03 |
| discretisation: mass | 3200 | 2.9815e+00 | 3.3821e+00 | 9.2895e+05 | 3.5464e+03 |
| discretisation: mass | order | 0.526 | 0.599 | 0.872 | 0.494 |
| discretisation: volume | 400 | 8.6007e+00 | 1.1640e+01 | 5.3892e+06 | 1.1400e+04 |
| discretisation: volume | 800 | 6.2445e+00 | 7.8430e+00 | 2.8413e+06 | 7.8832e+03 |
| discretisation: volume | 1600 | 4.6211e+00 | 5.3656e+00 | 1.5788e+06 | 5.4545e+03 |
| discretisation: volume | 3200 | 3.7860e+00 | 3.9593e+00 | 9.4990e+05 | 3.7100e+03 |
| discretisation: volume | order | 0.399 | 0.522 | 0.836 | 0.539 |
| discretisation: volume, initial_density: summation | 400 | 1.4443e+01 | 1.8268e+01 | 5.3946e+06 | 2.0011e+04 |
| discretisation: volume, initial_density: summation | 800 | 1.0886e+01 | 1.3148e+01 | 3.1473e+06 | 1.2881e+04 |
| discretisation: volume, initial_density: summation | 1600 | 6.8055e+00 | 6.8973e+00 | 1.6150e+06 | 7.3303e+03 |
| discretisation: volume, initial_density: summation | 3200 | 4.2529e+00 | 4.7429e+00 | 9.8013e+05 | 4.5313e+03 |
| discretisation: volume, initial_density: summation | order | 0.597 | 0.677 | 0.834 | 0.724 |
| conductivity_across_parts: false | 400 | 5.0096e+00 | 7.5581e+00 | 5.0240e+06 | 2.8699e+03 |
| conductivity_across_parts: false | 800 | 2.4265e+00 | 3.8571e+00 | 2.5400e+06 | 1.3314e+03 |
| conductivity_across_parts: false | 1600 | 1.1314e+00 | 1.8552e+00 | 1.2715e+06 | 6.0099e+02 |
| conductivity_across_parts: false | 3200 | 5.3201e-01 | 8.6517e-01 | 6.3374e+05 | 2.7272e+02 |
| conductivity_across_parts: false | order | 1.081 | 1.044 | 0.996 | 1.133 |
| initial_density: summation | 400 | 9.2300e+00 | 1.1727e+01 | 5.2301e+06 | 1.1298e+04 |
| initial_density: summation | 800 | 6.0172e+00 | 7.3259e+00 | 2.8056e+06 | 7.5135e+03 |
| initial_density: summation | 1600 | 4.5080e+00 | 4.7894e+00 | 1.5539e+06 | 4.5872e+03 |
| initial_density: summation | 3200 | 3.1279e+00 | 3.2974e+00 | 8.9238e+05 | 3.3475e+03 |
| initial_density: summation | order | 0.510 | 0.610 | 0.851 | 0.598 |

## sod

| variant | N | ρ | v | p | u |
|---|---|---|---|---|---|
| default | 450 | 6.9423e-03 | 2.2551e-02 | 6.8182e-03 | 3.6258e-02 |
| default | 900 | 4.0724e-03 | 1.1009e-02 | 3.2664e-03 | 2.1791e-02 |
| default | 1800 | 2.4432e-03 | 5.5262e-03 | 1.6173e-03 | 1.3574e-02 |
| default | 3600 | 1.5054e-03 | 2.8161e-03 | 8.2403e-04 | 8.6350e-03 |
| default | order | 0.735 | 1.000 | 1.016 | 0.689 |
| discretisation: mass | 450 | 6.9423e-03 | 2.2551e-02 | 6.8182e-03 | 3.6258e-02 |
| discretisation: mass | 900 | 4.0724e-03 | 1.1009e-02 | 3.2664e-03 | 2.1791e-02 |
| discretisation: mass | 1800 | 2.4432e-03 | 5.5262e-03 | 1.6173e-03 | 1.3574e-02 |
| discretisation: mass | 3600 | 1.5054e-03 | 2.8161e-03 | 8.2403e-04 | 8.6350e-03 |
| discretisation: mass | order | 0.735 | 1.000 | 1.016 | 0.689 |
| discretisation: volume | 450 | 6.3924e-03 | 2.0385e-02 | 6.8957e-03 | 3.2690e-02 |
| discretisation: volume | 900 | 3.8618e-03 | 1.0361e-02 | 3.5613e-03 | 2.0066e-02 |
| discretisation: volume | 1800 | 2.4291e-03 | 5.3051e-03 | 1.8861e-03 | 1.2857e-02 |
| discretisation: volume | 3600 | 1.5907e-03 | 2.8197e-03 | 1.0712e-03 | 8.4859e-03 |
| discretisation: volume | order | 0.669 | 0.953 | 0.898 | 0.648 |
| discretisation: volume, initial_density: summation | 450 | 6.8022e-03 | 1.8386e-02 | 6.8924e-03 | 3.1474e-02 |
| discretisation: volume, initial_density: summation | 900 | 3.8991e-03 | 9.4508e-03 | 3.5795e-03 | 1.9414e-02 |
| discretisation: volume, initial_density: summation | 1800 | 2.4099e-03 | 4.8497e-03 | 1.8981e-03 | 1.2475e-02 |
| discretisation: volume, initial_density: summation | 3600 | 1.5653e-03 | 2.5829e-03 | 1.0734e-03 | 8.2750e-03 |
| discretisation: volume, initial_density: summation | order | 0.705 | 0.946 | 0.896 | 0.642 |
| initial_density: summation | 450 | 7.2900e-03 | 1.8940e-02 | 6.7522e-03 | 3.2414e-02 |
| initial_density: summation | 900 | 4.0502e-03 | 9.6311e-03 | 3.4003e-03 | 1.9784e-02 |
| initial_density: summation | 1800 | 2.3832e-03 | 4.8350e-03 | 1.7092e-03 | 1.2508e-02 |
| initial_density: summation | 3600 | 1.4638e-03 | 2.2621e-03 | 8.8237e-04 | 7.9610e-03 |
| initial_density: summation | order | 0.771 | 1.019 | 0.980 | 0.674 |
