# 1D validation report (17 and 18; initial density smoothing on, refreshed 2026-12-27)

Written by `test_gates_1d.py::test_report` (copied from the run directory); the gates use baseline_1d.json.

L1 at t_end (cell-width weighted), per resolution.

## 01_air_air

| variant | N | ρ | v | p | eint |
|---|---|---|---|---|---|
| default | 400 | 3.4746e-03 | 7.7033e-03 | 4.9289e-03 | 1.5519e-02 |
| default | 800 | 1.9208e-03 | 3.9921e-03 | 2.4423e-03 | 9.7496e-03 |
| default | 1600 | 1.4390e-03 | 2.0358e-03 | 1.2507e-03 | 6.4954e-03 |
| default | 3200 | 1.1723e-03 | 9.8241e-04 | 6.4719e-04 | 4.7528e-03 |
| default | order | 0.512 | 0.988 | 0.975 | 0.571 |
| discretisation: mass | 400 | 7.5406e-03 | 1.2344e-02 | 6.1414e-03 | 2.7460e-02 |
| discretisation: mass | 800 | 4.6185e-03 | 6.0155e-03 | 3.0784e-03 | 1.6358e-02 |
| discretisation: mass | 1600 | 2.8271e-03 | 3.0061e-03 | 1.5339e-03 | 1.0856e-02 |
| discretisation: mass | 3200 | 1.8121e-03 | 1.5121e-03 | 7.7019e-04 | 6.7014e-03 |
| discretisation: mass | order | 0.688 | 1.009 | 0.999 | 0.670 |
| discretisation: volume | 400 | 7.6741e-03 | 1.0662e-02 | 5.4779e-03 | 2.4070e-02 |
| discretisation: volume | 800 | 4.5901e-03 | 5.4119e-03 | 2.7293e-03 | 1.5211e-02 |
| discretisation: volume | 1600 | 2.8950e-03 | 2.7405e-03 | 1.3588e-03 | 1.0222e-02 |
| discretisation: volume | 3200 | 1.8484e-03 | 1.4499e-03 | 7.4179e-04 | 6.5103e-03 |
| discretisation: volume | order | 0.683 | 0.962 | 0.966 | 0.623 |
| discretisation: volume, initial_density: none | 400 | 6.4381e-03 | 8.4895e-03 | 6.3112e-03 | 2.2105e-02 |
| discretisation: volume, initial_density: none | 800 | 3.8959e-03 | 4.2262e-03 | 3.3117e-03 | 1.3746e-02 |
| discretisation: volume, initial_density: none | 1600 | 2.4307e-03 | 2.0638e-03 | 1.6961e-03 | 8.6783e-03 |
| discretisation: volume, initial_density: none | 3200 | 1.6656e-03 | 1.0209e-03 | 8.9212e-04 | 5.9572e-03 |
| discretisation: volume, initial_density: none | order | 0.653 | 1.020 | 0.943 | 0.634 |
| initial_density: none | 400 | 3.4633e-03 | 7.6828e-03 | 4.9465e-03 | 1.5440e-02 |
| initial_density: none | 800 | 1.9103e-03 | 3.9819e-03 | 2.4444e-03 | 9.7132e-03 |
| initial_density: none | 1600 | 1.4311e-03 | 2.0370e-03 | 1.2508e-03 | 6.4817e-03 |
| initial_density: none | 3200 | 1.1685e-03 | 9.8199e-04 | 6.4761e-04 | 4.7415e-03 |
| initial_density: none | order | 0.512 | 0.987 | 0.977 | 0.569 |

## 02_water_water

| variant | N | ρ | v | p | eint |
|---|---|---|---|---|---|
| default | 400 | 1.3230e-03 | 1.0968e-01 | 1.7860e+01 | 2.8458e+00 |
| default | 800 | 8.9280e-04 | 6.9651e-02 | 1.1295e+01 | 1.9965e+00 |
| default | 1600 | 5.9717e-04 | 4.3147e-02 | 6.9968e+00 | 1.4025e+00 |
| default | 3200 | 3.9702e-04 | 2.5846e-02 | 4.1966e+00 | 9.9057e-01 |
| default | order | 0.579 | 0.695 | 0.696 | 0.508 |
| discretisation: mass | 400 | 1.3230e-03 | 1.0968e-01 | 1.7860e+01 | 2.8458e+00 |
| discretisation: mass | 800 | 8.9280e-04 | 6.9651e-02 | 1.1295e+01 | 1.9965e+00 |
| discretisation: mass | 1600 | 5.9717e-04 | 4.3147e-02 | 6.9968e+00 | 1.4025e+00 |
| discretisation: mass | 3200 | 3.9702e-04 | 2.5846e-02 | 4.1966e+00 | 9.9057e-01 |
| discretisation: mass | order | 0.579 | 0.695 | 0.696 | 0.508 |
| discretisation: volume | 400 | 1.3230e-03 | 1.0968e-01 | 1.7859e+01 | 2.8475e+00 |
| discretisation: volume | 800 | 8.9309e-04 | 6.9584e-02 | 1.1288e+01 | 1.9950e+00 |
| discretisation: volume | 1600 | 5.9694e-04 | 4.3179e-02 | 7.0024e+00 | 1.4031e+00 |
| discretisation: volume | 3200 | 3.9870e-04 | 2.5963e-02 | 4.2157e+00 | 9.9843e-01 |
| discretisation: volume | order | 0.577 | 0.692 | 0.694 | 0.504 |
| discretisation: volume, initial_density: none | 400 | 1.3221e-03 | 1.0967e-01 | 1.7858e+01 | 2.8416e+00 |
| discretisation: volume, initial_density: none | 800 | 8.9155e-04 | 6.9575e-02 | 1.1284e+01 | 1.9868e+00 |
| discretisation: volume, initial_density: none | 1600 | 5.9515e-04 | 4.3154e-02 | 7.0020e+00 | 1.3929e+00 |
| discretisation: volume, initial_density: none | 3200 | 3.9540e-04 | 2.6023e-02 | 4.2267e+00 | 9.8307e-01 |
| discretisation: volume, initial_density: none | order | 0.581 | 0.691 | 0.693 | 0.511 |
| conductivity_across_parts: false | 400 | 7.0315e-04 | 1.0804e-01 | 1.7569e+01 | 3.6170e-01 |
| conductivity_across_parts: false | 800 | 4.4955e-04 | 6.8664e-02 | 1.1119e+01 | 2.3997e-01 |
| conductivity_across_parts: false | 1600 | 2.8137e-04 | 4.2603e-02 | 6.8774e+00 | 1.5479e-01 |
| conductivity_across_parts: false | 3200 | 1.7069e-04 | 2.5526e-02 | 4.1172e+00 | 9.9451e-02 |
| conductivity_across_parts: false | order | 0.680 | 0.693 | 0.697 | 0.622 |
| initial_density: none | 400 | 1.3221e-03 | 1.0967e-01 | 1.7859e+01 | 2.8400e+00 |
| initial_density: none | 800 | 8.9139e-04 | 6.9657e-02 | 1.1295e+01 | 1.9888e+00 |
| initial_density: none | 1600 | 5.9494e-04 | 4.3173e-02 | 6.9996e+00 | 1.3931e+00 |
| initial_density: none | 3200 | 3.9527e-04 | 2.6234e-02 | 4.2602e+00 | 9.8490e-01 |
| initial_density: none | order | 0.581 | 0.688 | 0.689 | 0.510 |

## 03_water_air

| variant | N | ρ | v | p | eint |
|---|---|---|---|---|---|
| default | 400 | 9.2300e+00 | 1.1727e+01 | 5.2301e+06 | 1.1298e+04 |
| default | 800 | 6.0172e+00 | 7.3259e+00 | 2.8056e+06 | 7.5135e+03 |
| default | 1600 | 4.5080e+00 | 4.7894e+00 | 1.5539e+06 | 4.5872e+03 |
| default | 3200 | 3.1270e+00 | 3.2849e+00 | 8.9234e+05 | 3.3503e+03 |
| default | order | 0.510 | 0.612 | 0.851 | 0.597 |
| discretisation: mass | 400 | 1.2113e+01 | 1.4675e+01 | 4.1339e+06 | 1.5259e+04 |
| discretisation: mass | 800 | 7.2543e+00 | 8.3130e+00 | 2.1922e+06 | 8.8926e+03 |
| discretisation: mass | 1600 | 4.5364e+00 | 5.3082e+00 | 1.2624e+06 | 5.6324e+03 |
| discretisation: mass | 3200 | 3.0736e+00 | 3.6392e+00 | 7.7583e+05 | 3.8170e+03 |
| discretisation: mass | order | 0.661 | 0.668 | 0.804 | 0.666 |
| discretisation: volume | 400 | 1.4443e+01 | 1.8268e+01 | 5.3946e+06 | 2.0011e+04 |
| discretisation: volume | 800 | 1.0886e+01 | 1.3148e+01 | 3.1473e+06 | 1.2881e+04 |
| discretisation: volume | 1600 | 6.7977e+00 | 6.8911e+00 | 1.6039e+06 | 7.2738e+03 |
| discretisation: volume | 3200 | 4.2504e+00 | 4.7177e+00 | 9.7614e+05 | 4.4860e+03 |
| discretisation: volume | order | 0.597 | 0.679 | 0.837 | 0.730 |
| discretisation: volume, initial_density: none | 400 | 8.6007e+00 | 1.1640e+01 | 5.3892e+06 | 1.1400e+04 |
| discretisation: volume, initial_density: none | 800 | 6.2445e+00 | 7.8430e+00 | 2.8413e+06 | 7.8832e+03 |
| discretisation: volume, initial_density: none | 1600 | 4.6212e+00 | 5.3652e+00 | 1.5786e+06 | 5.4540e+03 |
| discretisation: volume, initial_density: none | 3200 | 3.7944e+00 | 3.9695e+00 | 9.5298e+05 | 3.7321e+03 |
| discretisation: volume, initial_density: none | order | 0.398 | 0.520 | 0.835 | 0.536 |
| conductivity_across_parts: false | 400 | 5.0113e+00 | 7.5594e+00 | 5.0265e+06 | 2.8680e+03 |
| conductivity_across_parts: false | 800 | 2.4292e+00 | 3.8547e+00 | 2.5453e+06 | 1.3299e+03 |
| conductivity_across_parts: false | 1600 | 1.1318e+00 | 1.8567e+00 | 1.2741e+06 | 6.0130e+02 |
| conductivity_across_parts: false | 3200 | 5.3196e-01 | 8.6587e-01 | 6.3640e+05 | 2.7438e+02 |
| conductivity_across_parts: false | order | 1.081 | 1.043 | 0.994 | 1.130 |
| initial_density: none | 400 | 9.2132e+00 | 1.1699e+01 | 5.2159e+06 | 1.1171e+04 |
| initial_density: none | 800 | 6.0114e+00 | 7.3470e+00 | 2.8000e+06 | 7.5180e+03 |
| initial_density: none | 1600 | 4.5028e+00 | 4.7820e+00 | 1.5482e+06 | 4.6047e+03 |
| initial_density: none | 3200 | 3.1252e+00 | 3.2788e+00 | 8.9068e+05 | 3.3522e+03 |
| initial_density: none | order | 0.510 | 0.612 | 0.850 | 0.592 |

## 04_explosive_air

| variant | N | ρ | v | p | eint |
|---|---|---|---|---|---|
| default | 400 | 7.8200e-03 | 4.2188e+04 | 1.1707e+08 | 6.9524e+10 |
| default | 800 | 4.9343e-03 | 2.0175e+04 | 6.1210e+07 | 3.0716e+10 |
| default | 1600 | 2.7904e-03 | 8.9315e+03 | 3.0650e+07 | 1.1629e+10 |
| default | 3200 | 1.4035e-03 | 3.6794e+03 | 1.5196e+07 | 3.8167e+09 |
| default | order | 0.826 | 1.173 | 0.983 | 1.396 |
| discretisation: mass | 400 | 1.8307e-02 | 5.8366e+04 | 4.8726e+08 | 3.6728e+10 |
| discretisation: mass | 800 | 1.4461e-02 | 6.4830e+04 | 2.7099e+08 | 2.6758e+10 |
| discretisation: mass | 1600 | 6.8411e-03 | 6.1646e+04 | 1.6651e+08 | 2.1237e+10 |
| discretisation: mass | 3200 | 3.7745e-03 | 4.5916e+04 | 7.2880e+07 | 1.4386e+10 |
| discretisation: mass | order | 0.791 | 0.111 | 0.893 | 0.439 |
| discretisation: volume | 400 | 2.7216e-02 | 4.6059e+04 | 8.7524e+08 | 2.4098e+10 |
| discretisation: volume | 800 | 1.5133e-02 | 2.6325e+04 | 4.3975e+08 | 1.1122e+10 |
| discretisation: volume | 1600 | 9.2995e-03 | 1.4720e+04 | 2.0445e+08 | 4.5841e+09 |
| discretisation: volume | 3200 | 5.3859e-03 | 9.3980e+03 | 1.0254e+08 | 2.6281e+09 |
| discretisation: volume | order | 0.771 | 0.772 | 1.039 | 1.087 |

## 05_explosive_water_tait

| variant | N | ρ | v | p | eint |
|---|---|---|---|---|---|
| default | 400 | 4.2083e-03 | 7.2361e+02 | 2.9289e+08 | 4.9715e+08 |
| default | 800 | 2.5531e-03 | 4.1108e+02 | 1.6880e+08 | 3.6563e+08 |
| default | 1600 | 1.7687e-03 | 2.5313e+02 | 1.0597e+08 | 2.6934e+08 |
| default | 3200 | 1.0966e-03 | 1.4832e+02 | 5.7196e+07 | 1.9285e+08 |
| default | order | 0.635 | 0.756 | 0.774 | 0.454 |
| discretisation: mass | 400 | 3.9736e-03 | 8.1053e+02 | 3.0710e+08 | 6.6473e+08 |
| discretisation: mass | 800 | 2.4749e-03 | 4.5172e+02 | 1.7890e+08 | 4.5773e+08 |
| discretisation: mass | 1600 | 1.7195e-03 | 2.6926e+02 | 1.1033e+08 | 3.1119e+08 |
| discretisation: mass | 3200 | 1.0567e-03 | 1.5358e+02 | 5.7873e+07 | 2.0913e+08 |
| discretisation: mass | order | 0.626 | 0.795 | 0.792 | 0.556 |
| discretisation: volume | 400 | 3.9489e-03 | 8.0117e+02 | 3.1283e+08 | 6.0453e+08 |
| discretisation: volume | 800 | 2.5297e-03 | 4.5093e+02 | 1.9274e+08 | 4.3274e+08 |
| discretisation: volume | 1600 | 1.7938e-03 | 2.8497e+02 | 1.3245e+08 | 3.1630e+08 |
| discretisation: volume | 3200 | 1.2120e-03 | 1.6453e+02 | 7.8539e+07 | 2.1286e+08 |
| discretisation: volume | order | 0.561 | 0.751 | 0.652 | 0.497 |

## 06_explosive_water_gruneisen

| variant | N | ρ | v | p | eint |
|---|---|---|---|---|---|
| default | 400 | 5.7975e-03 | 6.7208e-04 | 3.2482e-04 | 5.0850e-04 |
| default | 800 | 3.4809e-03 | 3.3938e-04 | 1.6032e-04 | 3.4752e-04 |
| default | 1600 | 2.1779e-03 | 1.7621e-04 | 8.1079e-05 | 2.3970e-04 |
| default | 3200 | 1.4264e-03 | 9.8232e-05 | 4.3775e-05 | 1.6735e-04 |
| default | order | 0.675 | 0.927 | 0.966 | 0.535 |
| discretisation: mass | 400 | 5.5942e-03 | 7.1908e-04 | 2.8220e-04 | 4.9673e-04 |
| discretisation: mass | 800 | 3.4635e-03 | 3.6891e-04 | 1.4304e-04 | 3.4458e-04 |
| discretisation: mass | 1600 | 2.2028e-03 | 1.9554e-04 | 7.5747e-05 | 2.3855e-04 |
| discretisation: mass | 3200 | 1.4496e-03 | 1.1016e-04 | 4.2436e-05 | 1.6578e-04 |
| discretisation: mass | order | 0.650 | 0.904 | 0.912 | 0.528 |
| discretisation: volume | 400 | 5.6335e-03 | 7.1713e-04 | 2.8954e-04 | 4.9573e-04 |
| discretisation: volume | 800 | 3.4817e-03 | 3.6176e-04 | 1.4989e-04 | 3.4845e-04 |
| discretisation: volume | 1600 | 2.1972e-03 | 1.8663e-04 | 8.1447e-05 | 2.4034e-04 |
| discretisation: volume | 3200 | 1.4434e-03 | 1.0088e-04 | 4.8446e-05 | 1.6783e-04 |
| discretisation: volume | order | 0.656 | 0.944 | 0.862 | 0.522 |

## sod

| variant | N | ρ | v | p | eint |
|---|---|---|---|---|---|
| default | 450 | 7.2900e-03 | 1.8940e-02 | 6.7522e-03 | 3.2414e-02 |
| default | 900 | 4.0502e-03 | 9.6311e-03 | 3.4003e-03 | 1.9784e-02 |
| default | 1800 | 2.3832e-03 | 4.8350e-03 | 1.7092e-03 | 1.2508e-02 |
| default | 3600 | 1.4638e-03 | 2.2621e-03 | 8.8237e-04 | 7.9610e-03 |
| default | order | 0.771 | 1.019 | 0.980 | 0.674 |
| discretisation: mass | 450 | 7.2900e-03 | 1.8940e-02 | 6.7522e-03 | 3.2414e-02 |
| discretisation: mass | 900 | 4.0502e-03 | 9.6311e-03 | 3.4003e-03 | 1.9784e-02 |
| discretisation: mass | 1800 | 2.3832e-03 | 4.8350e-03 | 1.7092e-03 | 1.2508e-02 |
| discretisation: mass | 3600 | 1.4638e-03 | 2.2621e-03 | 8.8237e-04 | 7.9610e-03 |
| discretisation: mass | order | 0.771 | 1.019 | 0.980 | 0.674 |
| discretisation: volume | 450 | 6.8022e-03 | 1.8386e-02 | 6.8924e-03 | 3.1474e-02 |
| discretisation: volume | 900 | 3.8991e-03 | 9.4508e-03 | 3.5795e-03 | 1.9414e-02 |
| discretisation: volume | 1800 | 2.4099e-03 | 4.8497e-03 | 1.8981e-03 | 1.2475e-02 |
| discretisation: volume | 3600 | 1.5653e-03 | 2.5829e-03 | 1.0734e-03 | 8.2750e-03 |
| discretisation: volume | order | 0.705 | 0.946 | 0.896 | 0.642 |
| discretisation: volume, initial_density: none | 450 | 6.3924e-03 | 2.0385e-02 | 6.8957e-03 | 3.2690e-02 |
| discretisation: volume, initial_density: none | 900 | 3.8618e-03 | 1.0361e-02 | 3.5613e-03 | 2.0066e-02 |
| discretisation: volume, initial_density: none | 1800 | 2.4291e-03 | 5.3051e-03 | 1.8861e-03 | 1.2857e-02 |
| discretisation: volume, initial_density: none | 3600 | 1.5907e-03 | 2.8197e-03 | 1.0712e-03 | 8.4859e-03 |
| discretisation: volume, initial_density: none | order | 0.669 | 0.953 | 0.898 | 0.648 |
| initial_density: none | 450 | 6.9423e-03 | 2.2551e-02 | 6.8182e-03 | 3.6258e-02 |
| initial_density: none | 900 | 4.0724e-03 | 1.1009e-02 | 3.2664e-03 | 2.1791e-02 |
| initial_density: none | 1800 | 2.4432e-03 | 5.5262e-03 | 1.6173e-03 | 1.3574e-02 |
| initial_density: none | 3600 | 1.5054e-03 | 2.8161e-03 | 8.2403e-04 | 8.6350e-03 |
| initial_density: none | order | 0.735 | 1.000 | 1.016 | 0.689 |
