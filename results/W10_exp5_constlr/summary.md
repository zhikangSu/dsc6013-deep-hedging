# Experiment 5 under the paper's stated training setup (batch 256, constant learning rate 0.005)

## Black-Scholes world (3 seeds; re-estimated: mean over seeds, running averages: median over seeds)

| | cost 0.10% | cost 0.20% | cost 0.39% | cost 0.78% | cost 1.56% | slope (q subtracted) | rms distance to the paper in log(p - q) | largest price difference |
|---|---|---|---|---|---|---|---|---|
| paper (digitised) | 2.551 | 2.691 | 2.920 | 3.336 | 4.089 | 0.692 | | |
| ours, converged (decaying learning rate) | 2.539 | 2.689 | 2.916 | 3.317 | 4.049 | 0.697 | 0.026 | 0.041 |
| constant rate, statistics re-estimated: steps 8500 to 12500 (median) | 2.549 | 2.691 | 2.935 | 3.357 | 4.109 | 0.700 | 0.015 | 0.020 |
| constant rate, statistics re-estimated: closest checkpoint, step 11000 | 2.550 | 2.691 | 2.934 | 3.351 | 4.097 | 0.697 | 0.012 | 0.015 |
| constant rate, running average, momentum 0.1: steps 8500 to 12500 (median) | 2.773 | 3.029 | 3.542 | 4.366 | 5.441 | 0.688 | 0.631 | 1.351 |
| constant rate, running average, momentum 0.1: closest checkpoint, step 11000 | 2.655 | 2.987 | 3.478 | 4.011 | 5.429 | 0.749 | 0.523 | 1.339 |
| constant rate, running average, momentum 0.01: steps 8500 to 12500 (median) | 5.150 | 5.240 | 6.530 | 7.785 | 10.234 | 0.384 | 1.908 | 6.145 |
| constant rate, running average, momentum 0.01: closest checkpoint, step 11000 | 4.245 | 4.465 | 5.050 | 6.515 | 9.142 | 0.457 | 1.597 | 5.053 |

Weights only (statistics re-estimated), by training step:

| step | cost 0.10% | cost 0.20% | cost 0.39% | cost 0.78% | cost 1.56% | slope | rms distance | largest price difference |
|---|---|---|---|---|---|---|---|---|
| 500 | 14.342 | 21.461 | 9.519 | 17.590 | 16.276 | 0.010 | 3.060 | 18.770 |
| 1000 | 3.038 | 5.864 | 3.123 | 3.774 | 4.312 | 0.160 | 1.101 | 3.173 |
| 1500 | 2.583 | 2.758 | 2.982 | 3.424 | 4.198 | 0.665 | 0.105 | 0.109 |
| 2000 | 2.574 | 2.714 | 2.975 | 3.416 | 4.207 | 0.689 | 0.072 | 0.118 |
| 2500 | 2.567 | 2.711 | 2.968 | 3.411 | 4.159 | 0.689 | 0.058 | 0.075 |
| 3000 | 2.564 | 2.711 | 2.964 | 3.402 | 4.149 | 0.689 | 0.052 | 0.065 |
| 4000 | 2.560 | 2.704 | 2.963 | 3.389 | 4.148 | 0.695 | 0.044 | 0.058 |
| 5000 | 2.556 | 2.700 | 2.950 | 3.377 | 4.134 | 0.696 | 0.031 | 0.044 |
| 6000 | 2.554 | 2.697 | 2.946 | 3.372 | 4.124 | 0.697 | 0.026 | 0.036 |
| 7000 | 2.554 | 2.695 | 2.943 | 3.364 | 4.113 | 0.695 | 0.021 | 0.028 |
| 8000 | 2.551 | 2.696 | 2.940 | 3.361 | 4.120 | 0.698 | 0.020 | 0.030 |
| 9000 | 2.551 | 2.694 | 2.941 | 3.370 | 4.115 | 0.700 | 0.021 | 0.034 |
| 10000 | 2.549 | 2.693 | 2.935 | 3.353 | 4.104 | 0.699 | 0.014 | 0.017 |
| 11000 | 2.550 | 2.691 | 2.934 | 3.351 | 4.097 | 0.697 | 0.012 | 0.015 |
| 12000 | 2.549 | 2.690 | 2.935 | 3.350 | 4.096 | 0.698 | 0.013 | 0.014 |

## Heston world (3 seeds; re-estimated: mean over seeds, running averages: median over seeds)

| | cost 0.10% | cost 0.20% | cost 0.39% | cost 0.78% | cost 1.56% | slope (q subtracted) | rms distance to the paper in log(p - q) | largest price difference |
|---|---|---|---|---|---|---|---|---|
| paper (digitised) | 1.944 | 2.091 | 2.314 | 2.750 | 3.474 | 0.705 | | |
| ours, converged (decaying learning rate) | 1.939 | 2.052 | 2.249 | 2.572 | 3.108 | 0.633 | 0.148 | 0.366 |
| constant rate, statistics re-estimated: steps 8500 to 12500 (median) | 1.982 | 2.097 | 2.310 | 2.662 | 3.239 | 0.609 | 0.098 | 0.235 |
| constant rate, statistics re-estimated: closest checkpoint, step 11500 | 1.973 | 2.097 | 2.296 | 2.662 | 3.248 | 0.620 | 0.089 | 0.226 |
| constant rate, running average, momentum 0.1: steps 8500 to 12500 (median) | 2.215 | 2.504 | 2.861 | 3.731 | 4.103 | 0.574 | 0.626 | 0.980 |
| constant rate, running average, momentum 0.1: closest checkpoint, step 10500 | 2.123 | 2.422 | 2.666 | 3.339 | 4.003 | 0.602 | 0.473 | 0.589 |
| constant rate, running average, momentum 0.01: steps 8500 to 12500 (median) | 3.718 | 6.687 | 7.041 | 43.934 | 8.473 | 0.657 | 2.479 | 41.184 |
| constant rate, running average, momentum 0.01: closest checkpoint, step 6000 | 3.451 | 7.021 | 4.904 | 8.683 | 6.774 | 0.345 | 1.889 | 5.932 |

Weights only (statistics re-estimated), by training step:

| step | cost 0.10% | cost 0.20% | cost 0.39% | cost 0.78% | cost 1.56% | slope | rms distance | largest price difference |
|---|---|---|---|---|---|---|---|---|
| 500 | 20.089 | 19.827 | 15.846 | 21.698 | 24.088 | 0.071 | 3.400 | 20.613 |
| 1000 | 4.425 | 13.976 | 8.969 | 7.737 | 17.759 | 0.409 | 2.504 | 14.284 |
| 1500 | 4.748 | 4.122 | 4.005 | 3.679 | 6.250 | 0.086 | 1.581 | 2.804 |
| 2000 | 3.194 | 2.562 | 2.771 | 3.030 | 4.710 | 0.263 | 0.941 | 1.250 |
| 2500 | 2.147 | 2.313 | 2.518 | 2.785 | 3.684 | 0.507 | 0.358 | 0.223 |
| 3000 | 3.106 | 2.194 | 2.449 | 2.764 | 3.665 | 0.205 | 0.785 | 1.163 |
| 4000 | 2.044 | 2.134 | 2.390 | 2.686 | 3.384 | 0.570 | 0.169 | 0.100 |
| 5000 | 2.023 | 2.138 | 2.356 | 2.706 | 3.399 | 0.591 | 0.139 | 0.080 |
| 6000 | 1.998 | 2.126 | 2.428 | 2.687 | 4.763 | 0.785 | 0.273 | 1.289 |
| 7000 | 1.995 | 2.117 | 2.365 | 2.719 | 3.277 | 0.604 | 0.109 | 0.198 |
| 8000 | 1.977 | 2.094 | 2.314 | 2.663 | 3.250 | 0.617 | 0.091 | 0.225 |
| 9000 | 1.975 | 2.092 | 2.310 | 2.663 | 3.239 | 0.617 | 0.091 | 0.235 |
| 10000 | 1.983 | 2.092 | 2.321 | 2.653 | 3.226 | 0.606 | 0.103 | 0.248 |
| 11000 | 2.013 | 2.118 | 2.321 | 2.676 | 3.238 | 0.575 | 0.133 | 0.236 |
| 12000 | 1.974 | 2.095 | 2.300 | 2.648 | 3.249 | 0.617 | 0.092 | 0.225 |

## One training budget for both worlds (weights only)

The step that minimises the summed squared distance to the paper's ten points is 11500: Black-Scholes slope 0.702, largest price difference 0.020; Heston slope 0.620, largest price difference 0.226.
